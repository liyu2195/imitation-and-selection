# E4 counts (Claude for Liang Yue, 12 Dec 2026): for each problem, how many of the start
# model's samples give the file's key L (wild_gen.eq: math_verify plus exact string match), and how many have no answer.
# Usage: python e4_count.py --data dsr_sub.jsonl --samples s_e4w1_0.jsonl,s_e4w1_1.jsonl --out e4w1_counts.jsonl
import argparse, collections, json, multiprocessing, os, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wild_gen import eq


def one(job):
    idx, label, ans = job
    return {"idx": idx, "n": len(ans), "none": sum(x is None for x in ans), "L": sum(1 for x in ans if x is not None and eq(label, x))}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--samples", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 2))
    a = ap.parse_args()
    lab = {json.loads(l)["idx"]: json.loads(l)["answer"] for l in open(a.data)}
    M = collections.defaultdict(list)
    for fn in a.samples.split(","):
        if not os.path.exists(fn): print("missing", fn, flush=True); continue
        for l in open(fn):
            r = json.loads(l); M[r["idx"]].extend(r["ans"])
    jobs = [(i, lab[i], M[i]) for i in sorted(M)]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex, open(a.out, "w") as f:
        for rec in ex.map(one, jobs, chunksize=2): f.write(json.dumps(rec) + "\n")
    print(f"wrote {a.out}: {len(jobs)} problems", flush=True)


if __name__ == "__main__":
    main()
