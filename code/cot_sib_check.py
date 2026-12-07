# Independent check of sibling candidates by a second outside model (Claude for Liang, 4 Dec 2026). The checker (by default
# DeepSeek-R1-Distill-Llama-8B, outside every tested student and teacher family) solves each new problem from scratch, n times, with the
# same prompt the students get; a candidate is kept ("checked") when the majority of the checker's finished answers equals the program's
# answer. Text before a closing </think> tag is ignored when the answer is read.
import argparse, collections, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B"); ap.add_argument("--cands", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=1); ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--max_tokens", type=int, default=4096); ap.add_argument("--max_model_len", type=int, default=6144)
    ap.add_argument("--gpu_mem", type=float, default=0.9)
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    cands = C.load_jsonl(a.cands)
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, seed=0)
    t0 = time.time()
    msgs = [[{"role": "user", "content": C.PROMPT.format(q=c["question"])}] for c in cands]
    outs = llm.chat(msgs, SamplingParams(n=a.n, temperature=a.temp, top_p=0.95, max_tokens=a.max_tokens, seed=0), use_tqdm=False)
    kept = 0
    with open(a.out + ".tmp", "w") as f:
        for c, o in zip(cands, outs):
            ans = [C.parse_final(x.text.split("</think>")[-1]) if x.finish_reason == "stop" else None for x in o.outputs]
            votes = collections.Counter(C.norm_num(x) for x in ans if x is not None)
            top = votes.most_common(1)[0][0] if votes else None
            c.update(check_model=a.model, check_answers=ans, check=top, checked=bool(top is not None and C.same(top, c["gold"])))
            kept += c["checked"]; f.write(json.dumps(c) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"checked by {a.model}: {kept} of {len(cands)} kept; {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
