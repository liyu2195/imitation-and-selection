# Label files for the four follow-up tests Liang approved on 4 Dec 11:59 MT (Claude for Liang, 4 Dec 2026).
#  trace dose (q7):   dsft_goldtQmaj   gold labels, the teacher's own reasoning, only rows where the teacher's majority answer is right
#                     sft_goldmixQ10 / sft_goldmixQ30   the third-party (Qwen2.5-7B) gold file with 10% / 30% of all rows' targets replaced
#                                      by the teacher's own correct reasoning for that row (nested: the 10% rows are inside the 30% rows)
#  RL replay (q15):   sub_tQ_rep3.json  row ids: every row exposed in tQa or tQb (2,124) plus 900 rows the teacher gets right
# Blind to every student: uses the teacher's stored samples, the label files and fixed seeds only.
import hashlib, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
from mk_labels import majority

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)}

def main(lab_dir="labels", teach="out/teachers/tQ_train.jsonl", seed=20261204):
    meta = json.load(open(os.path.join(lab_dir, "labels_meta.json")))
    gold = load(os.path.join(lab_dir, "lab_gold.jsonl")); T = load(teach)
    maj = {i: majority(T[i]["answers"]) if i in T else None for i in gold}
    right = sorted(i for i in gold if maj[i] is not None and C.same(maj[i], gold[i]["gold"]))
    wrong = sorted(i for i in gold if maj[i] is not None and not C.same(maj[i], gold[i]["gold"]))
    exposed = sorted(set(meta["tQ_A"]) | set(meta["tQ_B"]))
    assert set(exposed) <= set(wrong) and len(wrong) - len(exposed) == len(meta["tQ_B_dropped"]), "teacher majority does not match the label files"
    dg = load(os.path.join(lab_dir, "dsft_goldtQ.jsonl")); sg = load(os.path.join(lab_dir, "sft_gold.jsonl"))
    own = {i for i, r in dg.items() if r["src"].startswith("teacher")}
    out = {}
    # 1. teacher's own reasoning on the rows it gets right (majority vote), nothing else
    out["dsft_goldtQmaj"] = [dict(idx=i, question=dg[i]["question"], target=dg[i]["target"], src=dg[i]["src"]) for i in right if i in own]
    # 2. dose mixes: rows drawn among those with a teacher trace; 10% and 30% of all rows, nested
    pool = sorted(own); random.Random(f"{seed}:mix").shuffle(pool)
    for pct in (10, 30):
        m = set(pool[: round(len(gold) * pct / 100)])
        out[f"sft_goldmixQ{pct}"] = [dict(idx=i, question=sg[i]["question"], target=(dg[i]["target"] if i in m else sg[i]["target"]),
                                          src=("teacher" if i in m else "third_party")) for i in sorted(sg)]
    # 3. RL replay subset: every exposed row plus 900 rows the teacher gets right
    extra = sorted(random.Random(f"{seed}:rep3").sample(right, 900))
    sub = sorted(exposed + extra)
    info = dict(teacher_right=len(right), teacher_wrong=len(wrong), exposed=len(exposed), with_teacher_trace=len(own))
    for name, rows in out.items():
        p = os.path.join(lab_dir, name + ".jsonl")
        with open(p, "w") as f:
            for r in rows: f.write(json.dumps(r) + "\n")
        info[name] = dict(rows=len(rows), teacher_rows=sum(r["src"].startswith("teacher") for r in rows), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
    p = os.path.join(lab_dir, "sub_tQ_rep3.json"); json.dump(sub, open(p, "w"))
    info["sub_tQ_rep3"] = dict(rows=len(sub), exposed=len(exposed), teacher_right=len(extra), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
    json.dump(info, open(os.path.join(lab_dir, "extra_meta.json"), "w"), indent=1); print(json.dumps(info, indent=1))

if __name__ == "__main__":
    main(*sys.argv[1:3])
