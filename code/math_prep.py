# MATH (Hendrycks et al.) integer-answer subset for the chain-of-thought program (Claude for Liang, 4 Dec 2026).
# Keeps problems whose reference answer (the last \boxed{...} of the solution) is an integer, so the GSM8K parser and matcher apply
# unchanged. Writes <out>/math_train.jsonl and <out>/math_test.jsonl: {idx, question, gold, level, type}; idx 200000+ (train), 300000+ (test).
import json, os, re, sys
from datasets import load_dataset

SUBJ = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory", "prealgebra", "precalculus"]

def boxed(s):
    i = max(s.rfind("\\boxed"), s.rfind("\\fbox"))
    if i < 0: return None
    j = s.find("{", i)
    if j < 0: return None
    depth = 0
    for k in range(j, len(s)):
        if s[k] == "{": depth += 1
        elif s[k] == "}":
            depth -= 1
            if depth == 0: return s[j + 1:k]
    return None

def as_int(a):
    if a is None: return None
    t = a.replace("$", "").replace(",", "").replace("\\!", "").replace(" ", "").replace("{,}", "")
    t = re.sub(r"^\\text\{(.*)\}$", r"\1", t); t = re.sub(r"\^\\circ$|\^\{\\circ\}$|\\%$", "", t)
    return str(int(t)) if re.fullmatch(r"-?\d+", t) else None

def load():
    try:
        out = {}
        for sp in ("train", "test"):
            rows = []
            for s in SUBJ:
                rows += [dict(problem=x["problem"], solution=x["solution"], level=x["level"], type=x["type"]) for x in load_dataset("EleutherAI/hendrycks_math", s, split=sp)]
            out[sp] = rows
        return out, "EleutherAI/hendrycks_math"
    except Exception as e:
        print("fallback:", str(e)[:200])
        ds = load_dataset("DigitalLearningGmbH/MATH-lighteval")
        return {sp: [dict(problem=x["problem"], solution=x["solution"], level=x["level"], type=x["type"]) for x in ds[sp]] for sp in ("train", "test")}, "DigitalLearningGmbH/MATH-lighteval"

def main(out):
    data, src = load(); os.makedirs(out, exist_ok=True); meta = dict(source=src); sol = open(os.path.join(out, "math_train_sol.jsonl"), "w")
    for sp, base in (("train", 200000), ("test", 300000)):
        kept = 0
        with open(os.path.join(out, f"math_{sp}.jsonl"), "w") as fh:
            for i, x in enumerate(data[sp]):
                g = as_int(boxed(x["solution"]))
                if g is None: continue
                fh.write(json.dumps(dict(idx=base + i, question=x["problem"], gold=g, level=x["level"], type=x["type"])) + "\n"); kept += 1
                if sp == "train": sol.write(json.dumps(dict(idx=base + i, solution=x["solution"])) + "\n")
        meta[sp] = dict(total=len(data[sp]), integer=kept)
    json.dump(meta, open(os.path.join(out, "math_meta.json"), "w"), indent=1); print(json.dumps(meta))

if __name__ == "__main__":
    main(sys.argv[1])
