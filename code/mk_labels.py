# Label files for the chain-of-thought program (Claude for Liang, 4 Dec 2026). Every rule uses only the true answers, the row ids, a fixed
# seed and the teachers' own samples. No student output enters any file.
#
# Revision 2 (4 Dec ~07:45Z, before any label file was built or any student trained): crossover halves instead of thinning. Reason: tQ is wrong
# on 28.4% of rows, so thinning to a 25% common rate would leave only ~250 "unexposed" teacher errors for the held-out contrast.
#   gold      the GSM8K keys.
#   Ta, Tb    for each teacher T (tQ, tS): T's wrong rows (majority of 8 samples wrong; ties: the answer seen first) are split at random
#             (seeded) into halves A and B; each half keeps k rows at random, k = the smallest half over both teachers (common error rate).
#             T_a carries T's wrong labels on its k A-rows, T_b on its k B-rows, true answers elsewhere. A student trained on T_a is exposed
#             to the A errors and not to the B errors, and the reverse for T_b: a crossover for the held-out test.
#   pB        blind placebo: the first k rows of a seeded permutation of all rows, each value = blind_value(true answer, row id).
#   pQ        row-matched blind placebo: exactly the wrong rows of tQa, each value = blind_value(true answer, row id).
#
# blind_value (unchanged): the true answer times (1 + s r), s = +1 or -1 and r uniform in [0.10, 0.50], rounded to a whole number for
# whole-number answers (2 decimals otherwise), redrawn until it differs from the true answer and is not negative for a non-negative
# answer; a true answer of 0 becomes a whole number from 1 to 10. Seeded by (SEED, row id).
import argparse, collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
SEED = 20261204

def blind_value(gold, idx, seed=SEED):
    rng = random.Random(f"{seed}:{idx}"); g = float(gold); whole = abs(g - round(g)) < 1e-9
    if whole and int(round(g)) == 0: return str(rng.randint(1, 10))
    for _ in range(200):
        s = rng.choice((-1, 1)); r = rng.uniform(0.10, 0.50); v = g * (1 + s * r)
        v = int(round(v)) if whole else round(v, 2)
        if abs(v - g) > 1e-9 and (v >= 0 or g < 0): return C.norm_num(v)
    return C.norm_num(g + 1)

def majority(answers):
    xs = [a for a in answers if a is not None]
    if not xs: return None
    cnt = collections.Counter(xs); top = max(cnt.values())
    return next(a for a in xs if cnt[a] == top)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True); ap.add_argument("--outdir", required=True)
    ap.add_argument("--tQ", default=""); ap.add_argument("--tS", default=""); ap.add_argument("--precompute", type=int, default=0)
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)
    rows = C.load_jsonl(a.train); N = len(rows)
    perm = [r["idx"] for r in rows]; random.Random(f"{SEED}:perm").shuffle(perm)
    blind = {r["idx"]: blind_value(r["gold"], r["idx"]) for r in rows}
    if a.precompute:
        json.dump(dict(seed=SEED, perm=perm), open(os.path.join(a.outdir, "placebo_perm.json"), "w"))
        with open(os.path.join(a.outdir, "placebo_values.jsonl"), "w") as f:
            for r in rows: f.write(json.dumps(dict(idx=r["idx"], gold=r["gold"], blind=blind[r["idx"]])) + "\n")
        print(f"precomputed blind values for {N} rows; first permuted rows {perm[:5]}"); return
    lab = {}
    for name, path in (("tQ", a.tQ), ("tS", a.tS)):
        T = {x["idx"]: x for x in C.load_jsonl(path)}
        lab[name] = {r["idx"]: majority(T[r["idx"]]["answers"]) if r["idx"] in T else None for r in rows}
    gold = {r["idx"]: C.norm_num(r["gold"]) for r in rows}
    wrong = {n: [i for i in perm if lab[n][i] is not None and not C.same(lab[n][i], gold[i])] for n in lab}
    rates = {n: len(w) / N for n, w in wrong.items()}
    halves = {}
    for n in lab:
        w = list(wrong[n]); random.Random(f"{SEED}:split:{n}").shuffle(w); h = len(w) // 2
        halves[n] = {"A": w[:h], "B": w[h:]}
    k = min(len(v) for hv in halves.values() for v in hv.values())
    files, meta = {}, dict(seed=SEED, N=N, natural_rates=rates, k=k, common_rate=k / N)
    files["gold"] = {i: (gold[i], "gold") for i in gold}
    for n in lab:
        for hn in ("A", "B"):
            keep = random.Random(f"{SEED}:keep:{n}:{hn}").sample(halves[n][hn], k)
            meta[f"{n}_{hn}"] = sorted(keep); meta[f"{n}_{hn}_dropped"] = sorted(set(halves[n][hn]) - set(keep))
            ks = set(keep); fname = f"{n}{hn.lower()}"
            files[fname] = {i: ((lab[n][i], "wrong") if i in ks else (gold[i], "gold")) for i in gold}
            meta[f"{fname}_exposed"] = sorted(keep)
    pb = set(perm[:k]); files["pB"] = {i: ((blind[i], "wrong") if i in pb else (gold[i], "gold")) for i in gold}
    pq = set(meta["tQa_exposed"]); files["pQ"] = {i: ((blind[i], "wrong") if i in pq else (gold[i], "gold")) for i in gold}
    meta["teacher_label"] = {n: {str(i): lab[n][i] for i in wrong[n]} for n in lab}
    for n, f in files.items():
        with open(os.path.join(a.outdir, f"lab_{n}.jsonl"), "w") as out:
            for r in rows:
                v, kind = f[r["idx"]]
                out.write(json.dumps(dict(idx=r["idx"], question=r["question"], label=v, gold=gold[r["idx"]], kind=kind)) + "\n")
        meta[f"{n}_wrong"] = sum(1 for v in f.values() if v[1] == "wrong")
    json.dump(meta, open(os.path.join(a.outdir, "labels_meta.json"), "w"))
    print(json.dumps({k: v for k, v in meta.items() if not isinstance(v, (list, dict))}))

if __name__ == "__main__":
    main()
