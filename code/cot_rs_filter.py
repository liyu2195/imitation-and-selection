# Rejection-sampling filter (Claude for Liang, 4 Dec 2026): keep, for each row, the first sampled reply that ended normally and whose final
# answer equals the row's label; merge with earlier rounds (a row keeps its newest accepted reply). Writes an SFT file {idx, question, target}
# and prints how many rows the learner heard (accepted at least once), split by whether the row's label is wrong.
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True); ap.add_argument("--samples", required=True, help="comma-separated sample files, oldest first")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", default="newest", choices=["newest", "first"], help="first: a row keeps its first accepted reply (frozen traces)")
    ap.add_argument("--freeze_set", type=int, default=0, help="1: only rows accepted in the first sample file are kept (frozen admitted set)")
    a = ap.parse_args()
    lab = {r["idx"]: r for r in C.load_jsonl(a.labels)}; keep = {}
    allowed = None
    for k, sf in enumerate(a.samples.split(",")):
        for s in C.load_jsonl(sf):
            r = lab.get(s["idx"])
            if r is None or (allowed is not None and s["idx"] not in allowed): continue
            if a.keep == "first" and s["idx"] in keep: continue
            for t, ans, fin in zip(s["texts"], s["answers"], s["fins"]):
                if fin == "stop" and C.same(ans, r["label"]):
                    keep[s["idx"]] = t; break
        if k == 0 and a.freeze_set: allowed = set(keep)
    with open(a.out, "w") as f:
        for i, t in keep.items(): f.write(json.dumps(dict(idx=i, question=lab[i]["question"], target=t)) + "\n")
    w = [i for i, r in lab.items() if r.get("kind") == "wrong"]
    print(json.dumps(dict(rows=len(lab), heard=len(keep), wrong_rows=len(w), wrong_heard=sum(1 for i in w if i in keep))))

if __name__ == "__main__":
    main()
