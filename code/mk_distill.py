# True-distillation SFT files (Claude for Liang, 4 Dec 2026): each row's target is the teacher's OWN chain of thought for that row's label,
# chosen from the teacher's 8 stored samples (first sample whose parsed answer equals the label, that ended on its own, preferring one that
# states "the answer is"). Rows where no teacher sample reaches the label fall back to the third-party rationale already used for that row
# (labels/sft_<file>.jsonl for the file's wrong rows, labels/sft_gold.jsonl for gold rows); the source of every target is recorded.
# Files: dsft_<T>a, dsft_<T>b (same labels as lab_<T>a / lab_<T>b) and dsft_gold<T> (gold labels, the teacher's own correct reasoning where
# it has any). Blind to every student: uses teacher samples and the true answers only.
import collections, hashlib, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def load(p): return {x["idx"]: x for x in C.load_jsonl(p)}

def pick(s, label):
    ok = [k for k in range(len(s["answers"])) if C.same(s["answers"][k], label) and s["fins"][k] == "stop"]
    fmt = [k for k in ok if "answer is" in s["texts"][k].lower()]
    k = (fmt or ok or [None])[0]
    return (s["texts"][k].strip(), "teacher_fmt" if fmt else "teacher") if k is not None else (None, None)

def main(lab_dir, teach_dir, out_dir, sol_file="", teachers="tQ,tS"):
    """sol_file (MATH): reference solutions {idx, solution}; used as the fallback for gold rows instead of third-party rationales"""
    meta = {}
    sols = {x["idx"]: x["solution"] for x in C.load_jsonl(sol_file)} if sol_file else {}
    for T in teachers.split(","):
        tf = {"tS": os.path.join(teach_dir, "tP_train.jsonl")}.get(T) if sol_file else None
        S = load(tf or os.path.join(teach_dir, f"{T}_train.jsonl"))
        for f, out in ((T + "a", f"dsft_{T}a"), (T + "b", f"dsft_{T}b"), ("gold", f"dsft_gold{T}")):
            L = load(os.path.join(lab_dir, f"lab_{f}.jsonl"))
            if sols:
                third = {}; thirdg = {L[i]["question"]: sols[i].strip() + f"\n\nThe answer is {L[i]['gold']}." for i in L if i in sols}
            else:
                third = {r["question"]: r["target"] for r in C.load_jsonl(os.path.join(lab_dir, f"sft_{f}.jsonl"))}
                thirdg = {r["question"]: r["target"] for r in C.load_jsonl(os.path.join(lab_dir, "sft_gold.jsonl"))}
            rows, src = [], collections.Counter()
            for i in sorted(L):
                r = L[i]; t, how = pick(S[i], r["label"])
                if t is None and r["kind"] == "wrong" and sols:   # MATH: the label came from teacher samples; take one even if it ran long
                    k = next((k for k in range(len(S[i]["answers"])) if C.same(S[i]["answers"][k], r["label"])), None)
                    if k is not None: t, how = S[i]["texts"][k].strip(), "teacher_long"
                if t is None:
                    fb = third if r["kind"] == "wrong" else thirdg
                    if r["question"] not in fb: continue
                    t = fb[r["question"]]; how = "third_party" if not sols else "reference_solution"
                assert C.same(C.parse_final(t), r["label"]) or how.startswith("teacher") or how == "reference_solution", (out, i)
                rows.append(dict(idx=i, question=r["question"], target=t, src=how)); src[(r["kind"], how)] += 1
            p = os.path.join(out_dir, out + ".jsonl")
            with open(p, "w") as fh:
                for x in rows: fh.write(json.dumps(x) + "\n")
            meta[out] = dict(rows=len(rows), sources={f"{k[0]}:{k[1]}": v for k, v in sorted(src.items())},
                             sha256=hashlib.sha256(open(p, "rb").read()).hexdigest())
            print(out, meta[out]["sources"])
    json.dump(meta, open(os.path.join(out_dir, "dsft_meta.json"), "w"), indent=1)

if __name__ == "__main__":
    main(*sys.argv[1:6])
