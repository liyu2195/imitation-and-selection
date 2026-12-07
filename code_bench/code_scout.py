# Code benchmark scout (Claude for Liang Yue, 5 Dec 2026). Runs on a VM. Steps:
#  ref   : reference signatures, run twice; keep problems whose reference runs every probe without error or timeout and gives the same
#          signature both times -> pool.jsonl (the benchmark pool) with ref_sig.
#  sample: one model answers the first N pool problems (n samples, temperature T) -> per problem the signatures of its programs.
# Signatures come from sigrun.py (one sandboxed subprocess per program); replies go through sigrun.prepare (block that defines the
# function, sanitized, import header) from scout 2 on. Usage:
#  python code_scout.py ref --cand pool_candidates.jsonl --out pool.jsonl
#  python code_scout.py sample --pool pool.jsonl --model M --n 8 --temperature 0.8 --limit 1000 --out samples_M.jsonl
import argparse, json, os, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sigrun

PROMPT = "{q}\n\nReturn the complete function, with any imports it needs, in a single ```python code block."

def _ref(rec):
    s1 = sigrun.signature(rec["solution"], rec["fn"], rec["probes"]); s2 = sigrun.signature(rec["solution"], rec["fn"], rec["probes"])
    return rec, s1, s2

def _sig(args):
    code, fn, probes = args
    return sigrun.signature(code, fn, probes)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step"); ap.add_argument("--cand"); ap.add_argument("--pool"); ap.add_argument("--out", required=True)
    ap.add_argument("--model"); ap.add_argument("--n", type=int, default=1); ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--max_tokens", type=int, default=1024); ap.add_argument("--gpu_mem", type=float, default=0.85); ap.add_argument("--keep_code", type=int, default=0); ap.add_argument("--keep_text", type=int, default=0); ap.add_argument("--chunk", type=int, default=1000)
    a = ap.parse_args()
    if a.step == "ref":
        C = [json.loads(l) for l in open(a.cand)]; kept = 0
        with ProcessPoolExecutor(a.workers) as ex, open(a.out, "w") as f:
            for rec, s1, s2 in ex.map(_ref, C, chunksize=8):
                if s1 == s2 and not sigrun.is_crash(s1):
                    rec["ref_sig"] = s1; f.write(json.dumps(rec) + "\n"); kept += 1
        print(f"pool: {kept} of {len(C)} problems with deterministic, error-free references", flush=True); return
    P = [json.loads(l) for l in open(a.pool)]
    if a.limit: P = P[:a.limit]
    from vllm import LLM, SamplingParams
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=3072, gpu_memory_utilization=a.gpu_mem, seed=0)
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=0.95 if a.temperature > 0 else 1.0, max_tokens=a.max_tokens, seed=0)
    with open(a.out + ".tmp", "w") as f, ProcessPoolExecutor(a.workers) as ex:
        for c0 in range(0, len(P), a.chunk):   # chunks keep the engine's queue and the host memory small on the whole pool
            PC = P[c0:c0 + a.chunk]
            msgs = [[{"role": "user", "content": PROMPT.format(q=r["question"])}] for r in PC]
            outs = llm.chat(msgs, sp, use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
            jobs = []
            for r, o in zip(PC, outs):
                for c in o.outputs: jobs.append((sigrun.prepare(c.text, r["fn"]), r["fn"], r["probes"]))
            sigs = list(ex.map(_sig, jobs, chunksize=16))
            k = 0
            for r, o in zip(PC, outs):
                S = sigs[k:k + len(o.outputs)]; codes = [j[0] for j in jobs[k:k + len(o.outputs)]]; k += len(o.outputs)
                rec = dict(idx=r["idx"], sigs=S, correct=[s == r["ref_sig"] for s in S], crash=[sigrun.is_crash(s) for s in S])
                if a.keep_code: rec["codes"] = codes
                if a.keep_text: rec["texts"] = [c.text for c in o.outputs]
                f.write(json.dumps(rec) + "\n")
            f.flush(); print(f"{a.model}: {c0 + len(PC)} of {len(P)} problems", flush=True)
    os.replace(a.out + ".tmp", a.out)
    n = sum(len(json.loads(l)["sigs"]) for l in open(a.out))
    acc = sum(sum(json.loads(l)["correct"]) for l in open(a.out)) / n
    print(f"{a.model}: {len(P)} problems x {a.n}: share correct {acc:.3f}", flush=True)

if __name__ == "__main__":
    main()
