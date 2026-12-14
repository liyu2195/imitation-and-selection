# Sample chain-of-thought replies with vLLM, optionally through a LoRA adapter (Claude for Liang, 4 Dec 2026).
# --mode solve: the math prompt; --mode rationalize: write a solution that ends at the row's "label".
# Output: one row per item {idx, texts, answers, fins, ntok}; answers are parsed final answers (cot_common.parse_final).
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--lora", default=""); ap.add_argument("--mode", default="solve", choices=["solve", "rationalize"])
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95); ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--gpu_mem", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=2048); ap.add_argument("--keep_text", type=int, default=1)
    ap.add_argument("--tp", type=int, default=1)
    a = ap.parse_args()
    if a.lora and not os.path.exists(os.path.join(a.lora, "adapter_config.json")) and os.path.exists(os.path.join(a.lora, "config.json")):
        print(f"--lora {a.lora} holds a full model (full fine-tuning): sampling from it directly", flush=True); a.model, a.lora = a.lora, ""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    rows = C.load_jsonl(a.data)
    kw = dict(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, seed=a.seed,
              tensor_parallel_size=a.tp)
    if a.lora:   # 10 Dec 2026: the slot follows the adapter's own rank (16 unless the adapter is larger)
        _r = int(json.load(open(os.path.join(a.lora, "adapter_config.json"))).get("r", 16))
        kw.update(enable_lora=True, max_lora_rank=max(16, _r), max_loras=1)
    llm = None
    for attempt in range(2):
        try:
            llm = LLM(**kw); break
        except Exception as e:
            print("LLM init failed:", str(e)[:300], flush=True); kw["enforce_eager"] = True
    if llm is None: raise SystemExit("vLLM did not start")
    if a.mode == "solve":
        msgs = [[{"role": "user", "content": C.PROMPT.format(q=r["question"])}] for r in rows]
    else:
        msgs = [[{"role": "user", "content": C.RATIONALIZE.format(q=r["question"], a=r["label"])}] for r in rows]
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p if a.temperature > 0 else 1.0, max_tokens=a.max_tokens, seed=a.seed)
    lr = LoRARequest("ad", 1, a.lora) if a.lora else None
    t0 = time.time()
    outs = llm.chat(msgs, sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False}, lora_request=lr)
    with open(a.out + ".tmp", "w") as f:
        for r, o in zip(rows, outs):
            texts = [c.text for c in o.outputs]
            sigs = None
            if C.TASK == "code" and a.n == 1:   # evaluations (one greedy reply) keep the per-probe outputs beside the signature hash
                hs = C.code_answers_raw(texts, [r] * len(texts)); ans = [x[0] for x in hs]; sigs = [x[1] for x in hs]
            else:
                ans = C.code_answers(texts, [r] * len(texts)) if C.TASK == "code" else [C.parse_final(t) for t in texts]
            rec = dict(idx=r["idx"], answers=ans, fins=[c.finish_reason for c in o.outputs],
                       ntok=[len(c.token_ids) for c in o.outputs])
            if sigs is not None: rec["sigs"] = sigs
            if a.keep_text: rec["texts"] = texts
            f.write(json.dumps(rec) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"wrote {len(rows)} items x {a.n} to {a.out} in {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
