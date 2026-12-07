# SFT targets from the rationalizer (Claude for Liang, 4 Dec 2026): for each (row, label) the first rationale that ends with the label and
# does not argue with it. A row with no acceptable rationale gets the plain line "The answer is <label>." (counted and reported).
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
DOUBT = re.compile(r"\b(incorrect|not correct|mistake|error in|wrong|however, the (?:correct|actual)|actually,|discrepancy|does not match|doesn't match|seems off|re-?evaluat|re-?check|note:)", re.I)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--rats", required=True, help="comma-separated rationalizer outputs")
    ap.add_argument("--ratins", required=True, help="the matching rationalizer inputs, same order")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bare_wrong", type=float, default=-1, help="if >= 0: share of wrong-label rows given the bare line, matched across files (seeded)")
    a = ap.parse_args()
    rat = {}
    for f, fi in zip(a.rats.split(","), a.ratins.split(",")):
        for s, q in zip(C.load_jsonl(f), C.load_jsonl(fi)):
            assert s["idx"] == q["idx"]
            rat.setdefault((s["idx"], C.norm_num(q["label"])), []).extend(zip(s["texts"], s["answers"], s["fins"]))
    import random
    rows = C.load_jsonl(a.labels); tgt = {}
    for r in rows:
        t = None
        for text, ans, fin in rat.get((r["idx"], C.norm_num(r["label"])), []):
            if fin == "stop" and C.same(ans, r["label"]) and not DOUBT.search(text): t = text.strip(); break
        tgt[r["idx"]] = t
    if a.bare_wrong >= 0:      # match the share of bare targets among wrong-label rows across files
        W = [r["idx"] for r in rows if r["kind"] == "wrong"]; have = [i for i in W if tgt[i] is not None]
        need_bare = int(round(a.bare_wrong * len(W))) - (len(W) - len(have))
        if need_bare > 0:
            for i in random.Random(f"20261204:bare:{os.path.basename(a.labels)}").sample(have, min(need_bare, len(have))): tgt[i] = None
    n = ok = 0; byk = {}
    with open(a.out, "w") as out:
        for r in rows:
            n += 1; t = tgt[r["idx"]]
            k = byk.setdefault(r["kind"], [0, 0]); k[0] += 1
            if t is None: t = f"The answer is {r['label']}."
            else: ok += 1; k[1] += 1
            out.write(json.dumps(dict(idx=r["idx"], question=r["question"], target=t)) + "\n")
    print(json.dumps(dict(rows=n, with_rationale=ok, by_kind={k: f"{v[1]}/{v[0]}" for k, v in byk.items()})))

if __name__ == "__main__":
    main()
