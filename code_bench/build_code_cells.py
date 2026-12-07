# Code benchmark: per-test facts behind the reward-shape analysis (Claude for Liang Yue, 5 Dec 2026). Parsing and counting only: every
# signature was computed on a VM; nothing here executes model or dataset code.
# A behaviour signature is the list of a program's outputs on the problem's probes. For a wrong label, the BUG TESTS are the probes on
# which the label's output differs from the reference solution's.
# Writes into --out:
#   cells.json         for each student and teacher, every wrong label of halves A and B in one of three cells, from the untrained
#                      student's 16 tries on that training problem:
#                        1 = whole-program reachable: some try has exactly the label's signature;
#                        2 = partly reachable: no try has the signature, but some try gives the label's output on at least one bug test;
#                        3 = alien on every bug test.
#   wrongrow_sig.jsonl each wrong training row: reference signature, each teacher's wrong signature, each student's untrained greedy one
#   heldout_sig.jsonl  each held-out sibling: reference signature, each teacher's majority signature when it is an error (>= 2 votes),
#                      each student's untrained greedy signature
# Checks: cell 1 agrees with the hashed reachability used everywhere else (students/<st>_train16.jsonl); the teachers' sibling
# signatures hash to the answers in heldout_t.jsonl.
# Usage: python -I build_code_cells.py --raw <folder of VM outputs> --labels <labels folder> --out <labels folder>
import argparse, collections, hashlib, json, os

MODELS = dict(q15="Qwen2.5-1.5B-Instruct", q3="Qwen2.5-3B-Instruct", phi="Phi-4-mini-instruct", q7="Qwen2.5-7B-Instruct")
TEACH = dict(tQ="Qwen2.5-0.5B-Instruct", tS="SmolLM2-1.7B-Instruct")
def h(sig): return "sig:" + hashlib.sha1(json.dumps(sig).encode()).hexdigest()[:16]
def load(p): return [json.loads(l) for l in open(p)]
def majority(sigs):
    s = [json.dumps(x) for x in sigs]; top, n = collections.Counter(s).most_common(1)[0]; return json.loads(top), n
def bug_tests(label, ref): return [j for j in range(min(len(label), len(ref))) if label[j] != ref[j]] if len(label) == len(ref) else []

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--raw", required=True); ap.add_argument("--labels", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); L = a.labels
    ref = {r["idx"]: r["label_sig"] for r in load(os.path.join(L, "labsig_gold.jsonl"))}
    wrong = collections.defaultdict(dict)   # training idx -> teacher -> wrong signature
    half = collections.defaultdict(dict)
    for tn in TEACH:
        for f, hf in (("a", "A"), ("b", "B")):
            kind = {r["idx"]: r["kind"] for r in load(os.path.join(L, f"lab_{tn}{f}.jsonl"))}
            for r in load(os.path.join(L, f"labsig_{tn}{f}.jsonl")):
                if kind[r["idx"]] == "wrong": wrong[r["idx"]][tn] = r["label_sig"]; half[r["idx"]][tn] = hf
    cells = {st: {tn: {} for tn in TEACH} for st in MODELS}; counts = {}; mism = 0; urow = collections.defaultdict(dict)
    for st, m in MODELS.items():
        S16 = {r["idx"]: r["sigs"] for r in load(os.path.join(a.raw, f"s16_pool_em_{m}.jsonl"))}
        H16 = {r["idx"]: r["answers"] for r in load(os.path.join(L, "students", f"{st}_train16.jsonl"))}
        for r in load(os.path.join(a.raw, f"g1_pool_em_{m}.jsonl")):
            if r["idx"] in wrong: urow[r["idx"]][st] = r["sigs"][0]
        for tn in TEACH:
            c = collections.Counter()
            for i, w in wrong.items():
                if tn not in w or i not in S16: continue
                lab = w[tn]; bt = bug_tests(lab, ref[i]); tries = S16[i]
                if any(t == lab for t in tries): cell = 1
                elif any(len(t) == len(lab) and any(t[j] == lab[j] for j in bt) for t in tries): cell = 2
                else: cell = 3
                mism += (cell == 1) != (h(lab) in H16.get(i, []))
                cells[st][tn][i] = cell; c[cell] += 1
            n = sum(c.values()); counts[f"{st}:{tn}"] = dict(n=n, **{f"cell{k}": c[k] for k in (1, 2, 3)}, **{f"share{k}": round(c[k] / n, 4) for k in (1, 2, 3)})
    json.dump(dict(cells=cells, counts=counts, half={i: v for i, v in half.items()}, mismatch_with_hashed_reachability=mism), open(os.path.join(a.out, "cells.json"), "w"))
    with open(os.path.join(a.out, "wrongrow_sig.jsonl"), "w") as f:
        for i in sorted(wrong): f.write(json.dumps(dict(idx=i, ref_sig=ref[i], label=wrong[i], half=half[i], u=urow.get(i, {}))) + "\n")
    # held-out siblings
    HT = {r["idx"]: r for r in load(os.path.join(L, "heldout_t.jsonl"))}; keep = {r["idx"] for r in load(os.path.join(L, "heldout.jsonl"))}
    sib = {}
    for p in ("sib_em.jsonl", "sib_p2.jsonl", "sib_p3.jsonl"):
        for r in load(os.path.join(a.raw, p)):
            if r["idx"] in keep and r["idx"] not in sib: sib[r["idx"]] = dict(idx=r["idx"], parent=r["parent"], ref_sig=r["ref_sig"], t={}, u={})
    bad = 0
    for tn, m in TEACH.items():
        for p in ("em", "p2", "p3"):
            for line in open(os.path.join(a.raw, f"t8_sib_{p}_{m}.jsonl")):
                i = line[9:line.index('"', 9)] if line.startswith('{"idx": "') else None   # skip parsing rows that are not kept (the files are large)
                if i is not None and i not in sib: continue
                r = json.loads(line)
                if r["idx"] not in sib or tn in sib[r["idx"]]["t"]: continue
                sig, n = majority(r["sigs"]); t = HT[r["idx"]]["t"].get(tn)
                if t and t.get("err") and t["n"] >= 2:
                    bad += h(sig) != t["ans"]; sib[r["idx"]]["t"][tn] = sig
    for st, m in MODELS.items():
        for p in ("g1_sib_all", "g1_sib_p3"):
            for r in load(os.path.join(a.raw, f"{p}_{m}.jsonl")):
                if r["idx"] in sib and st not in sib[r["idx"]]["u"]: sib[r["idx"]]["u"][st] = r["sigs"][0]
    with open(os.path.join(a.out, "heldout_sig.jsonl"), "w") as f:
        for i in sorted(sib): f.write(json.dumps(sib[i]) + "\n")
    print(json.dumps(dict(counts=counts, wrong_rows=len(wrong), mismatch_with_hashed_reachability=mism, siblings=len(sib),
                          sibling_teacher_sigs=sum(len(v["t"]) for v in sib.values()), teacher_hash_mismatches=bad,
                          siblings_with_untrained={st: sum(1 for v in sib.values() if st in v["u"]) for st in MODELS}), indent=1))

if __name__ == "__main__":
    main()
