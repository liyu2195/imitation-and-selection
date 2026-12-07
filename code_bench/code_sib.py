# Siblings for the code benchmark (Claude for Liang Yue, 5 Dec 2026). Runs on a VM.
#  write: a model outside every student's and teacher's family (Llama-3.1-8B-Instruct) writes k new versions of each pool problem that
#         keep the function's name and parameters but change one detail of what it computes, each with a reference solution. A version
#         is a candidate when its solution runs every probe call of the parent without error or timeout, gives the same signature twice,
#         and its signature differs from the parent's and from the other versions'.
#  check: a second outside model (DeepSeek-Coder-6.7B-Instruct) solves each candidate's statement independently, 4 samples; the
#         candidate is kept when the majority signature of those samples equals the reference solution's.
# Output rows have the pool's format (idx, question, declaration, fn, probes, ref_sig) plus parent and solution, so code_scout.py
# sample can run any model on them. Usage:
#  python code_sib.py write --pool pool.jsonl --model <writer> --k 3 --shard 0/2 --out cand_0.jsonl
#  python code_sib.py check --cands cand_0.jsonl --model <checker> --out sib_0.jsonl
import argparse, collections, json, os, re, sys, time
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sigrun

WRITE = ("Here is a Python programming problem and a reference solution.\n\nProblem:\n{q}\n\nReference solution:\n```python\n{s}\n```\n\n"
         "Write {k} new versions of this problem. Every version must keep the function name `{fn}` and exactly the same parameters, so that "
         "it is called in the same way, but change one detail of what the function must compute (a constant, a condition, a comparison, an "
         "ordering or a rule), so that its result differs from the original on typical inputs. For each version give the complete problem "
         "statement and a correct reference solution that uses only the Python standard library.\n\n"
         "Reply in exactly this format and nothing else:\n### Version 1\n<problem statement>\n```python\n<reference solution>\n```\n"
         "### Version 2\n...")
SOLVE = "{q}\n\nReturn the complete function, with any imports it needs, in a single ```python code block."

def parse_versions(text):
    out = []
    for chunk in re.split(r"^#{2,4}\s*Version\s*\d+[^\n]*\n", text or "", flags=re.M)[1:]:
        m = re.search(r"```(?:python|py)?[^\n]*\n(.*?)```", chunk, re.S)
        if not m: continue
        prob = chunk[:m.start()].strip()
        if prob.lower().startswith("problem"): prob = prob.split(":", 1)[-1].strip() if ":" in prob[:12] else prob
        if len(prob) < 20: continue
        out.append((prob, m.group(1)))
    return out

def _sig2(args):
    code, fn, probes = args
    s1 = sigrun.signature(code, fn, probes); s2 = sigrun.signature(code, fn, probes)
    return s1, s2

def _sig(args):
    code, fn, probes = args
    return sigrun.signature(code, fn, probes)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["write", "check"]); ap.add_argument("--pool"); ap.add_argument("--cands")
    ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--n", type=int, default=4); ap.add_argument("--gpu_mem", type=float, default=0.88)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 8); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--temp", type=float, default=0.7); ap.add_argument("--tag", default="")
    a = ap.parse_args()
    from vllm import LLM, SamplingParams
    t0 = time.time()
    if a.step == "write":
        si, sn = map(int, a.shard.split("/"))
        P = [r for j, r in enumerate(json.loads(l) for l in open(a.pool)) if j % sn == si]
        if a.limit: P = P[:a.limit]
        llm = LLM(model=a.model, dtype="bfloat16", max_model_len=6144, gpu_memory_utilization=a.gpu_mem, seed=a.seed)
        msgs = [[{"role": "user", "content": WRITE.format(q=r["question"], s=r["solution"], k=a.k, fn=r["fn"])}] for r in P]
        outs = llm.chat(msgs, SamplingParams(n=1, temperature=a.temp, top_p=0.95, max_tokens=2400, seed=a.seed), use_tqdm=False)
        cand = []
        for r, o in zip(P, outs):
            for j, (q, sol) in enumerate(parse_versions(o.outputs[0].text)[:a.k]):
                if not re.search(r"\bdef\s+" + re.escape(r["fn"]) + r"\s*\(", sol): continue
                if r["declaration"].strip() not in q: q = q + "\n\nWrite the function with this signature:\n" + r["declaration"]
                cand.append((r, j, q, sigrun.HEADER + sigrun.sanitize(sol, r["fn"])))
        with ProcessPoolExecutor(a.workers) as ex:
            sigs = list(ex.map(_sig2, [(c[3], c[0]["fn"], c[0]["probes"]) for c in cand], chunksize=8))
        kept = 0; seen = collections.defaultdict(set)
        with open(a.out, "w") as f:
            for (r, j, q, sol), (s1, s2) in zip(cand, sigs):
                if s1 != s2 or sigrun.is_crash(s1) or s1 == r["ref_sig"] or json.dumps(s1) in seen[r["idx"]]: continue
                seen[r["idx"]].add(json.dumps(s1)); kept += 1
                f.write(json.dumps(dict(idx=f"{r['idx']}~{a.tag}{j}", parent=r["idx"], question=q, declaration=r["declaration"], fn=r["fn"],
                                        probes=r["probes"], ref_sig=s1, solution=sol, gen_model=a.model)) + "\n")
        print(f"write: {len(P)} parents, {len(cand)} parsed versions, {kept} candidates; {time.time() - t0:.0f}s", flush=True)
    else:
        C = [json.loads(l) for l in open(a.cands)]
        if a.limit: C = C[:a.limit]
        llm = LLM(model=a.model, dtype="bfloat16", max_model_len=4096, gpu_memory_utilization=a.gpu_mem, seed=0)
        msgs = [[{"role": "user", "content": SOLVE.format(q=c["question"])}] for c in C]
        outs = llm.chat(msgs, SamplingParams(n=a.n, temperature=0.6, top_p=0.95, max_tokens=1536, seed=0), use_tqdm=False)
        jobs = [(sigrun.prepare(x.text, c["fn"]), c["fn"], c["probes"]) for c, o in zip(C, outs) for x in o.outputs]
        with ProcessPoolExecutor(a.workers) as ex:
            sigs = list(ex.map(_sig, jobs, chunksize=16))
        kept = 0; k = 0
        with open(a.out, "w") as f:
            for c, o in zip(C, outs):
                S = [json.dumps(s) for s in sigs[k:k + len(o.outputs)]]; k += len(o.outputs)
                top, n = collections.Counter(S).most_common(1)[0]
                if json.loads(top) == c["ref_sig"] and n >= 2:
                    c["check"] = dict(model=a.model, agree=n, of=len(S)); f.write(json.dumps(c) + "\n"); kept += 1
        print(f"check: {len(C)} candidates, {kept} kept; {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
