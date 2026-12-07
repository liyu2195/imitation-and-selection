# GRPO with chain of thought on a label file (Claude for Liang, 4 Dec 2026).
# Same update as the answer-only trainer (st_grpo_c2.py): LoRA r 16 / alpha 32 on all linear layers; one on-policy update per batch;
# group-standardised advantage (r - mean) / (std + 1e-4), zero when the group's std < 1e-6; policy loss -sum(adv * logp) / tokens;
# KL to the untrained model with the k3 estimator exp(d) - d - 1, d = logp_ref - logp, weight --kl_beta; gradient norm clipped at 1.
# Reward: 1 when the reply ends (end-of-turn within --max_new) and its final answer equals the row's "label", else 0.
# --tis_cap C > 0: each token's policy-gradient term is weighted by min(p_train / p_rollout, C), p_rollout from vLLM's own log-probabilities
# (truncated importance sampling for the gap between the rollout engine and the trainer); lp_gap and over_cap are logged per step.
# Logs: train_log.jsonl per step; samples.jsonl per step (every row's 8 parsed answers and rewards); adapters at --ck_steps.
import contextlib
import argparse, json, math, os, random, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def register_gqa_nocopy():
    """Registers the sampler attention "gqa_nocopy" for grouped-query models (full mode; checked in check_gqa_nocopy.py and
    diag_sampling.py). The library's attention copies every cached key and value once per query head when a padding mask is present
    (12 heads on 2 key heads for Qwen2.5-1.5B: about 20 GB of copies per generated token at batch 256), which made a step take 171 s.
    Here each key group is one head of the same kernel and its query heads are extra query rows, so nothing is copied and the kernel's
    own precision is kept (a first version with separate matmul and softmax steps lost accuracy in bfloat16: 6 Dec 2026, 34% against
    70% right rollouts). Used for sampling only; the update keeps the library's attention."""
    import torch
    from transformers import AttentionInterface, AttentionMaskInterface
    from transformers.masking_utils import eager_mask
    def gqa_nocopy(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
        B, H, q, d = query.shape; G = key.shape[1]; R = H // G                 # query row r * q + i: head r of the group, position i
        assert attention_mask is not None or q == 1, "gqa_nocopy needs the mask for more than one query position"
        m = None if attention_mask is None else attention_mask[:, :, :, :key.shape[2]].repeat(1, 1, R, 1)
        out = torch.nn.functional.scaled_dot_product_attention(query.reshape(B, G, R * q, d), key, value, attn_mask=m, dropout_p=0.0, scale=scaling, is_causal=False)
        return out.reshape(B, H, q, d).transpose(1, 2).contiguous(), None
    AttentionInterface.register("gqa_nocopy", gqa_nocopy); AttentionMaskInterface.register("gqa_nocopy", eager_mask)

def token_logprobs(logits, targets):
    """log p(target) per position, one row at a time in float32 (avoids a full-batch float32 copy of the vocabulary logits)"""
    import torch
    out = []
    for i in range(logits.shape[0]):
        lg = logits[i].float()
        out.append(lg.gather(-1, targets[i].unsqueeze(-1)).squeeze(-1) - torch.logsumexp(lg, -1))
    return torch.stack(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=150); ap.add_argument("--batch", type=int, default=64); ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5); ap.add_argument("--micro", type=int, default=8); ap.add_argument("--gen_chunk", type=int, default=256)
    ap.add_argument("--max_new", type=int, default=512); ap.add_argument("--temperature", type=float, default=0.8); ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--kl_beta", type=float, default=0.04); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--adv_norm", default="std", choices=["std", "none"], help="none: advantage r - group mean, no division by the group std (Dr. GRPO / RLOO-style; 5 Dec 2026)")
    ap.add_argument("--ck_steps", default="50,100,150")
    ap.add_argument("--gen", default="vllm", choices=["vllm", "hf"]); ap.add_argument("--time_limit", type=float, default=0, help="seconds; when exceeded after a step the run saves a checkpoint of that step, writes stopped_early.json and ends (0 = no limit)"); ap.add_argument("--gen_cache", default="dynamic", choices=["dynamic", "static"], help="--gen hf: key-value cache of the sampler; static = preallocated, no per-token concatenation"); ap.add_argument("--vllm_mem", type=float, default=0.25)
    ap.add_argument("--full", type=int, default=0, help="1: full fine-tuning (every parameter; fp32 master weights, bf16 autocast) instead of LoRA; rollouts come from the training model itself, so it needs --gen hf and no --tis_cap; checkpoints are whole models (6 Dec 2026)")
    ap.add_argument("--tis_cap", type=float, default=0.0, help="truncated importance weight min(p_train / p_rollout, cap) per token (vLLM rollouts); 0 = off")
    ap.add_argument("--subset", default="", help="json list of row idx: train only on these rows")
    ap.add_argument("--reward", default="exact", choices=["exact", "frac"], help="code task only. exact: 1 when the rollout's whole signature equals the label's; frac: the share of the row's probes on which the rollout's output equals the label's output (partial credit; 5 Dec 2026)")
    ap.add_argument("--label_sigs", default="", help="jsonl {idx, label_sig}: each row's label as per-probe outputs (needed for --reward frac)")
    ap.add_argument("--init_adapter", default="", help="continue from a saved adapter (LoRA weights only; AdamW restarts from zero moments)")
    ap.add_argument("--max_model_len", type=int, default=0, help="context of the rollout engine; 0 = 1024 + max_new (the GSM8K and MATH runs). "
                    "The code benchmark has one training prompt of 2,071 tokens, so its plans pass 3200.")
    ap.add_argument("--start_step", type=int, default=1, help="first step to train; the skipped steps only advance the data order, so the "
                    "problems and rollout seeds of steps start_step..steps match an uninterrupted run")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model
    random.seed(a.seed); torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
    probs = C.load_jsonl(a.data)
    LSIG = {}
    if a.reward == "frac":
        assert C.TASK == "code" and a.label_sigs, "--reward frac needs COT_TASK=code and --label_sigs"
        LSIG = {r["idx"]: r["label_sig"] for r in C.load_jsonl(a.label_sigs)}
        miss = [p["idx"] for p in probs if p["idx"] not in LSIG]; assert not miss, f"{len(miss)} rows without label_sig"
        bad = [p["idx"] for p in probs if C.sig_hash(LSIG[p["idx"]]) != p["label"]]; assert not bad, f"{len(bad)} label_sig rows do not hash to the row label"
    if a.subset: keep_ids = set(json.load(open(a.subset))); probs = [p for p in probs if p["idx"] in keep_ids]; print("subset rows", len(probs), flush=True)
    llm = None
    if a.gen == "vllm":     # rollouts through vLLM with the current adapter (saved each step); the update is unchanged
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        llm = LLM(model=a.student, dtype="bfloat16", max_model_len=a.max_model_len or (1024 + a.max_new), gpu_memory_utilization=a.vllm_mem, seed=a.seed,
                  enable_lora=True, max_lora_rank=16, max_loras=1, enforce_eager=False)
    tok = AutoTokenizer.from_pretrained(a.student); tok.padding_side = "left"
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    if a.full:   # full fine-tuning: the training model is also the sampler
        assert a.gen == "hf" and not a.init_adapter and a.tis_cap == 0 and a.kl_beta == 0, "--full needs --gen hf, no --init_adapter, no --tis_cap and --kl_beta 0"
        model = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.float32).cuda(); model.config.use_cache = True; core = model
        amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
        register_gqa_nocopy()
    else:
        model = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.bfloat16).cuda(); model.config.use_cache = True
        if a.init_adapter:   # continuation of an earlier run from one of its checkpoints
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        else:
            model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"))
        core = model.base_model.model; core.enable_input_require_grads()
        amp = contextlib.nullcontext
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    ge = model.generation_config.eos_token_id
    eos = set([tok.eos_token_id] + ([ge] if isinstance(ge, int) else list(ge or [])))
    chat = lambda q: tok.apply_chat_template([{"role": "user", "content": C.PROMPT.format(q=q)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    cks = {int(s) for s in a.ck_steps.split(",") if s}
    order = list(range(len(probs))); random.shuffle(order); ptr = 0
    for _ in range((a.start_step - 1) * a.batch):   # replay the data order of skipped steps (only these shuffles use this RNG)
        if ptr == len(order): random.shuffle(order); ptr = 0
        ptr += 1
    log = open(os.path.join(a.out, "train_log.jsonl"), "a"); slog = open(os.path.join(a.out, "samples.jsonl"), "a"); t0 = time.time()
    for step in range(a.start_step, a.steps + 1):
        batch = []
        for _ in range(a.batch):
            if ptr == len(order): random.shuffle(order); ptr = 0
            batch.append(probs[order[ptr]]); ptr += 1
        prompts = [chat(p["question"]) for p in batch for _ in range(a.k)]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        model.eval(); tg = time.time()
        if a.gen == "vllm":
            ad = os.path.join(a.out, "_cur"); model.save_pretrained(ad)
            sp = SamplingParams(n=a.k, temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_new, seed=a.seed * 100003 + step,
                                logprobs=0 if a.tis_cap > 0 else None)
            vo = llm.generate([{"prompt_token_ids": tok(chat(p["question"]), add_special_tokens=False)["input_ids"]} for p in batch], sp, lora_request=LoRARequest(f"s{step}", step, ad), use_tqdm=False)
            seqs, ended, blp = [], [], []
            for o in vo:
                for c in o.outputs:
                    ids = list(c.token_ids); fin = c.finish_reason == "stop"
                    bl = [c.logprobs[t][ids[t]].logprob for t in range(len(ids))] if (a.tis_cap > 0 and c.logprobs) else [float("nan")] * len(ids)
                    if fin and (not ids or ids[-1] not in eos): ids = ids + [tok.convert_tokens_to_ids(tok.eos_token) if tok.eos_token else sorted(eos)[0]]; bl = bl + [float("nan")]
                    seqs.append(ids if ids else [tok.pad_token_id]); ended.append(fin); blp.append(bl if ids else [float("nan")])
            T = max(len(x) for x in seqs)
            resp = torch.full((len(seqs), T), tok.pad_token_id, dtype=torch.long); rmask = torch.zeros((len(seqs), T), dtype=torch.long)
            for i, x in enumerate(seqs): resp[i, :len(x)] = torch.tensor(x); rmask[i, :len(x)] = 1
            roll_lp = torch.full((len(seqs), T), float("nan"))
            for i, x in enumerate(blp): roll_lp[i, :len(x)] = torch.tensor(x, dtype=torch.float32)
            resp = resp.cuda(); rmask = rmask.cuda(); roll_lp = roll_lp.cuda()
        else:
            with torch.no_grad(), amp():
                # top_k 0 and repetition_penalty 1 switch off the model's own generation defaults (Qwen2.5: top-k 20, penalty 1.1),
                # so that the rollouts are plain temperature / top-p samples, as vLLM's are (6 Dec 2026; no earlier run used --gen hf)
                gkw = dict(do_sample=True, temperature=a.temperature, top_p=a.top_p, top_k=0, repetition_penalty=1.0, max_new_tokens=a.max_new,
                           pad_token_id=tok.pad_token_id, use_cache=True)
                if a.gen_cache == "static": gkw.update(cache_implementation="static", disable_compile=True)
                attn_impl = model.config._attn_implementation
                if a.full: model.config._attn_implementation = "gqa_nocopy"
                try:
                    outs = [model.generate(input_ids=enc["input_ids"][g:g + a.gen_chunk], attention_mask=enc["attention_mask"][g:g + a.gen_chunk], **gkw)
                            for g in range(0, enc["input_ids"].shape[0], a.gen_chunk)]
                finally:
                    if a.full: model.config._attn_implementation = attn_impl
                Tm = max(o.shape[1] for o in outs)
                gen = torch.cat([torch.nn.functional.pad(o, (0, Tm - o.shape[1]), value=tok.pad_token_id) for o in outs], 0)
            resp = gen[:, enc["input_ids"].shape[1]:]; T = resp.shape[1]
            rmask = torch.ones_like(resp); ended = [False] * resp.shape[0]
            for i in range(resp.shape[0]):
                row = resp[i].tolist(); cut = next((j for j, t in enumerate(row) if t in eos), None)
                if cut is not None: rmask[i, cut + 1:] = 0; ended[i] = True
        tg = time.time() - tg
        if a.full: torch.cuda.empty_cache()
        texts = tok.batch_decode([r[m.bool()] for r, m in zip(resp, rmask)], skip_special_tokens=True)
        if a.reward == "frac":   # partial credit: per-probe agreement with the label's outputs (an unfinished reply scores 0)
            raw = C.code_answers_raw(texts, [batch[i // a.k] for i in range(len(texts))]); answers = [x[0] for x in raw]
            def _frac(sig, lab): return sum(1 for x, y in zip(sig, lab) if x == y) / len(lab) if len(sig) == len(lab) and lab else 0.0
            rew = [(_frac(raw[i][1], LSIG[batch[i // a.k]["idx"]]) if ended[i] else 0.0) for i in range(len(texts))]
        else:
            answers = C.code_answers(texts, [batch[i // a.k] for i in range(len(texts))]) if C.TASK == "code" else [C.parse_final(t) for t in texts]
            rew = [1.0 if (ended[i] and C.same(answers[i], batch[i // a.k]["label"])) else 0.0 for i in range(len(texts))]
        gold_ok = [1.0 if C.same(answers[i], batch[i // a.k].get("gold")) else 0.0 for i in range(len(texts))]
        for g in range(a.batch):
            slog.write(json.dumps(dict(step=step, idx=batch[g]["idx"], a=answers[g * a.k:(g + 1) * a.k], r=rew[g * a.k:(g + 1) * a.k])) + "\n")
        slog.flush()
        r = torch.tensor(rew, dtype=torch.float32).view(a.batch, a.k)
        adv = ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + 1e-4)) if a.adv_norm == "std" else (r - r.mean(1, keepdim=True)); adv[r.std(1) < 1e-6] = 0.0
        adv = adv.view(-1).cuda()
        full = torch.cat([enc["input_ids"], resp], 1); attn = torch.cat([enc["attention_mask"], rmask], 1)
        pos = (attn.cumsum(-1) - 1).clamp(min=0); ntok = rmask.sum().clamp(min=1); W = adv.unsqueeze(1) * rmask
        model.train(); core.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        opt.zero_grad(set_to_none=True); tot = 0.0; klt = 0.0; mm = [0.0, 0, 0]
        if a.full:   # the same sum as below over the rows with a non-zero weight, shortest replies first, each micro-batch cut to its
            P = enc["input_ids"].shape[1]; live = torch.nonzero(W.abs().sum(1) > 0).squeeze(1)   # longest reply (padding adds nothing)
            live = live[torch.argsort(rmask[live].sum(1), stable=True)]
            for i in range(0, live.shape[0], a.micro):
                sl = live[i:i + a.micro]; Tm = int(rmask[sl].sum(1).max())
                with amp():
                    out = model(input_ids=full[sl, :P + Tm], attention_mask=attn[sl, :P + Tm], position_ids=pos[sl, :P + Tm], logits_to_keep=Tm + 1, use_cache=False)
                lp = token_logprobs(out.logits[:, :-1, :], resp[sl, :Tm])
                loss = -(W[sl, :Tm] * lp).sum() / ntok
                loss.backward(); tot += loss.item(); mm[0] += (lp.detach() * rmask[sl, :Tm]).sum().item(); mm[1] += int(rmask[sl, :Tm].sum())
        for i in ([] if a.full else range(0, full.shape[0], a.micro)):
            sl = slice(i, i + a.micro)
            if W[sl].abs().sum() == 0 and a.kl_beta <= 0: continue
            with amp():
                out = model(input_ids=full[sl], attention_mask=attn[sl], position_ids=pos[sl], logits_to_keep=T + 1, use_cache=False)
            lp = token_logprobs(out.logits[:, :-1, :], resp[sl])
            if a.tis_cap > 0 and a.gen == "vllm":
                rl = roll_lp[sl]; have = (~torch.isnan(rl)) & rmask[sl].bool()
                dlt = torch.where(have, lp.detach() - torch.nan_to_num(rl), torch.zeros_like(lp))
                rho = torch.exp(dlt).clamp(max=a.tis_cap)
                loss = -(W[sl] * rho * lp).sum() / ntok
                mm[0] += dlt.abs()[have].sum().item(); mm[1] += have.sum().item(); mm[2] += (torch.exp(dlt) > a.tis_cap)[have].sum().item()
            else:
                loss = -(W[sl] * lp).sum() / ntok
            if a.kl_beta > 0:
                with torch.no_grad(), model.disable_adapter():
                    ob = model(input_ids=full[sl], attention_mask=attn[sl], position_ids=pos[sl], logits_to_keep=T + 1, use_cache=False)
                    lpb = token_logprobs(ob.logits[:, :-1, :], resp[sl])
                d = (lpb - lp).clamp(max=10.0)
                kl = ((torch.exp(d) - d - 1.0) * rmask[sl]).sum() / ntok
                loss = loss + a.kl_beta * kl; klt += kl.item()
            loss.backward(); tot += loss.item()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0); opt.step()
        core.gradient_checkpointing_disable()
        if a.full: opt.zero_grad(set_to_none=True)   # free the gradients before the next step's rollouts
        rec = dict(step=step, reward=float(r.mean()), gold=sum(gold_ok) / len(gold_ok), ended=sum(ended) / len(ended),
                   resp_tokens=float(rmask.sum(1).float().mean()), mixed_groups=int((r.std(1) >= 1e-6).sum()), kl=klt, loss=tot,
                   gen_sec=round(tg, 1), sec=round(time.time() - t0))
        if mm[1] and not a.full: rec.update(lp_gap=round(mm[0] / mm[1], 5), over_cap=round(mm[2] / mm[1], 6))
        if a.full:   # tok_lp: mean log-probability of the sampled reply tokens under the update's forward pass (rows with a non-zero weight)
            rec.update(tok_lp=round(mm[0] / max(mm[1], 1), 4), gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
        log.write(json.dumps(rec) + "\n"); log.flush()
        if step % 5 == 0 or step == 1: print(json.dumps(rec), flush=True)
        late = a.time_limit > 0 and time.time() - t0 > a.time_limit and step < a.steps
        if step in cks or late:
            model.save_pretrained(os.path.join(a.out, f"ck{step}"))
            if a.full: tok.save_pretrained(os.path.join(a.out, f"ck{step}"))   # a whole model: cot_sample.py --lora <dir> samples from it directly
        if late:
            json.dump(dict(stopped_at=step, planned=a.steps, sec=round(time.time() - t0)), open(os.path.join(a.out, "stopped_early.json"), "w"))
            print(f"time limit: stopped after step {step} of {a.steps}", flush=True); break
    print("done", flush=True)

if __name__ == "__main__":
    main()
