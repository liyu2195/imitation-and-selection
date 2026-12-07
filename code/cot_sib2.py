# Held-out siblings for the second benchmark (MATH v2; Claude for Liang, 4 Dec 2026). Same recipe as cot_sib.py, but the writer is a
# model outside every tested student and teacher family (Llama-3.1-8B-Instruct), it writes more versions per problem (k), and checking is
# a separate step by a second outside model (cot_sib_check.py). A version is a candidate when its Python program runs (5 s limit) and
# returns an integer below 1e9 in size; candidates that repeat their parent or another version of it are dropped.
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
import cot_sib as S

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=8); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--gpu_mem", type=float, default=0.9); ap.add_argument("--max_model_len", type=int, default=6144)
    ap.add_argument("--gen_tokens", type=int, default=3600); ap.add_argument("--temp", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--tag", default="")   # tag: added to sibling ids of a later pass
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    si, sn = map(int, a.shard.split("/"))
    rows = [r for j, r in enumerate(C.load_jsonl(a.data)) if j % sn == si]
    sol = {int(json.loads(l)["idx"]): json.loads(l).get("solution", "") for l in open(a.raw)}
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, seed=a.seed)
    t0 = time.time()
    msgs = [[{"role": "user", "content": S.GEN_MATH.format(q=r["question"], s=sol.get(r["idx"], "(not given)"), k=a.k)}] for r in rows]
    outs = llm.chat(msgs, SamplingParams(n=1, temperature=a.temp, top_p=0.95, max_tokens=a.gen_tokens, seed=a.seed), use_tqdm=False)
    n_ran = 0
    with open(a.out + ".tmp", "w") as f:
        for r, o in zip(rows, outs):
            seen = {" ".join(r["question"].split()).lower()}
            for j, v in enumerate(S.parse_list(o.outputs[0].text.split("</think>")[-1])[:a.k]):   # reasoning models: read the reply after their thinking
                q = v["problem"].strip(); key = " ".join(q.split()).lower()
                if not q or key in seen: continue
                seen.add(key)
                g = S.run_prog(v["program"])
                if g is None: continue
                try:
                    if abs(float(g)) >= 1e9 or float(g) != int(float(g)): continue
                except Exception:
                    continue
                n_ran += 1
                f.write(json.dumps(dict(sid=f"{r['idx']}_{a.tag}{j}", parent=r["idx"], question=q, gold=str(int(float(g))), program=v["program"],
                                        gen_model=a.model)) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"{len(rows)} parents -> {n_ran} candidates whose program ran; {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
