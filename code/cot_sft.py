# LoRA supervised fine-tuning on (question, target solution) pairs with the chain-of-thought prompt (Claude for Liang, 4 Dec 2026).
# Same LoRA shape as the RL trainer (r 16, alpha 32, all linear layers); loss on the reply tokens only (target + end-of-turn).
# Rows: {idx, question, target}. Writes <out>/adapter and <out>/train_log.jsonl.
import math
import argparse, contextlib, json, os, random, sys, time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True); ap.add_argument("--train", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=2); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--micro", type=int, default=8); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--cosine", type=int, default=0, help="1: cosine decay of the learning rate to zero over all optimizer steps (6 Dec 2026; default 0 = constant rate, as in every earlier run)")
    ap.add_argument("--full", type=int, default=0, help="1: full fine-tuning (fp32 master weights, bf16 autocast) instead of LoRA; the whole model is saved to <out>/adapter (5 Dec 2026)")
    a = ap.parse_args()
    random.seed(a.seed); torch.manual_seed(a.seed); os.makedirs(a.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.student)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    if a.full:
        if torch.cuda.device_count() > 1:   # 13 Dec 2026: the layers are spread over the job's GPUs (see cot_grpo.py); inputs go to the first GPU
            model = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.float32, device_map=C.split_map(a.student))
        else:
            model = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.float32).cuda()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.config.use_cache = False
    else:
        model = AutoModelForCausalLM.from_pretrained(a.student, dtype=torch.bfloat16).cuda()
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules="all-linear", task_type="CAUSAL_LM"))
        model.base_model.model.enable_input_require_grads()
        model.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.base_model.model.config.use_cache = False
    rows = C.load_jsonl(a.train); ex = []; cut = 0
    for r in rows:
        user = [{"role": "user", "content": C.PROMPT.format(q=r["question"])}]
        p = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        full = tok.apply_chat_template(user + [{"role": "assistant", "content": r["target"]}], tokenize=False, enable_thinking=False)
        assert full.startswith(p), (p[-80:], full[-120:])
        pi = tok(p, add_special_tokens=False)["input_ids"]; ti = tok(full[len(p):], add_special_tokens=False)["input_ids"]
        if len(pi) + len(ti) > a.max_len: ti = ti[:max(1, a.max_len - len(pi))]; cut += 1
        ex.append((pi, ti))
    print(f"{len(ex)} examples ({cut} cut at {a.max_len} tokens); first target: {tok.decode(ex[0][1])[:200]!r}", flush=True)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.0)
    log = open(os.path.join(a.out, "train_log.jsonl"), "w"); step = 0; t0 = time.time(); model.train()
    total = a.epochs * ((len(ex) + a.batch - 1) // a.batch)
    for ep in range(a.epochs):
        order = list(range(len(ex))); random.Random(a.seed + ep).shuffle(order)
        for b in range(0, len(order), a.batch):
            batch = [ex[i] for i in order[b:b + a.batch]]; ntok = sum(len(ti) for pi, ti in batch); tot = 0.0
            for m0 in range(0, len(batch), a.micro):
                sub = batch[m0:m0 + a.micro]; L = max(len(pi) + len(ti) for pi, ti in sub)
                ids = torch.full((len(sub), L), tok.pad_token_id, dtype=torch.long); lab = torch.full((len(sub), L), -100, dtype=torch.long)
                att = torch.zeros((len(sub), L), dtype=torch.long)
                for j, (pi, ti) in enumerate(sub):
                    s = pi + ti; ids[j, :len(s)] = torch.tensor(s); att[j, :len(s)] = 1; lab[j, len(pi):len(s)] = torch.tensor(ti)
                with (torch.autocast("cuda", dtype=torch.bfloat16) if a.full else contextlib.nullcontext()):
                    out = model(input_ids=ids.cuda(), attention_mask=att.cuda(), labels=lab.cuda())
                w = sum(len(ti) for pi, ti in sub) / ntok; (out.loss * w).backward(); tot += out.loss.item() * w
            torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
            if a.cosine:
                for g in opt.param_groups: g["lr"] = a.lr * 0.5 * (1 + math.cos(math.pi * step / total))
            opt.step(); opt.zero_grad(set_to_none=True); step += 1
            log.write(json.dumps(dict(epoch=ep, step=step, loss=round(tot, 5), t=round(time.time() - t0, 1))) + "\n"); log.flush()
        print(f"epoch {ep} done, step {step}, last loss {tot:.4f}, {time.time() - t0:.0f}s", flush=True)
    if a.full:
        model.config.use_cache = True; model.to(torch.bfloat16).save_pretrained(os.path.join(a.out, "adapter"), safe_serialization=True)
        tok.save_pretrained(os.path.join(a.out, "adapter")); print("saved full model", flush=True)
    else:
        model.save_pretrained(os.path.join(a.out, "adapter")); print("saved adapter", flush=True)

if __name__ == "__main__":
    main()
