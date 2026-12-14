# E8 analysis: multiple-choice wrong keys with and without their options (Claude for Liang Yue, 13 Dec 2026).
# Rows of e8_items.jsonl: idx = the item with its options, idx + 10,000,000 = the
# same statement cut before the first option. With options, an answer naming an option letter is scored as that option's text
# (letter_rescore.py); without options answers are compared as written. key = the file's key L, truth = the checker's answer V
# (wild_gen.eq). Per model: share of 32 samples giving the key and giving the truth, in each condition; excess = model minus DeepMath.
# Intervals: 2,000 bootstrap resamples of items (an item's two conditions and all models stay together), percentile 95%, seed 20261308.
# Primary set: draw 2's 21 blind-verified items. Secondary: draw 1's items (those verified WRONG in E9, --w1_verified) and both pooled.
# Usage: python e8_analyze.py --items e8/e8_items.jsonl --answers s_e8_a.jsonl,... [--w1_verified ids.json] --out e8_results.json
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wild_gen import eq
from letter_rescore import options, as_letter

B = 2000; SEED = 20261308; MODELS = ("base", "deepmath", "justrl", "dsr", "prorl1", "prorl2", "brorl"); OFF = 10_000_000


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--items", required=True); ap.add_argument("--answers", required=True)
    ap.add_argument("--w1_verified", default=""); ap.add_argument("--out", required=True); a = ap.parse_args()
    I = {}
    for l in open(a.items):
        r = json.loads(l); I[r["idx"]] = r
    base = {i: r for i, r in I.items() if r["cond"] == "options"}; opt = {i: options(r["problem"]) for i, r in base.items()}
    cnt = {}
    for fn in a.answers.split(","):
        for l in open(fn):
            r = json.loads(l); i = r["idx"]; item = i if i < OFF else i - OFF; cond = "options" if i < OFF else "no_options"
            L, V = str(base[item]["answer"]), str(base[item]["V"]); c = cnt.setdefault((item, cond, r["model"]), {"n": 0, "key": 0, "truth": 0, "letters": 0, "none": 0})
            for x in r["ans"]:
                c["n"] += 1; c["none"] += x is None
                if cond == "options":
                    y = as_letter(x, opt[item]); z = opt[item][y] if y else x; c["letters"] += y is not None
                else: z = x
                c["key"] += eq(L, z); c["truth"] += eq(V, z)
    w1v = set(json.load(open(a.w1_verified))) if a.w1_verified else None
    sets = {"draw2": [i for i, r in base.items() if r["draw"] == "e1"]}
    if w1v is not None:
        sets["draw1_verified"] = [i for i, r in base.items() if r["draw"] == "w1" and i in w1v]; sets["pooled"] = sets["draw2"] + sets["draw1_verified"]
    else: sets["draw1_unverified"] = [i for i, r in base.items() if r["draw"] == "w1"]
    sh = lambda i, c, m, k: cnt[(i, c, m)][k] / cnt[(i, c, m)]["n"]
    out = {"n_samples": {m: sorted({c["n"] for (i, cd, mm), c in cnt.items() if mm == m}) for m in MODELS}}
    rg = random.Random(SEED)
    def stat(ids, f):
        ids = [i for i in ids if all((i, c, m) in cnt for c in ("options", "no_options") for m in MODELS)]
        if not ids: return None
        v = [f(i) for i in ids]; mu = sum(v) / len(v); bs = sorted(sum(rg.choice(v) for _ in v) / len(v) for _ in range(B))
        return [round(100 * mu, 2), round(100 * bs[49], 2), round(100 * bs[1949], 2), len(v)]
    for name, ids in sets.items():
        o = {}
        for m in MODELS:
            o[m] = {"key_options": stat(ids, lambda i: sh(i, "options", m, "key")), "key_no_options": stat(ids, lambda i: sh(i, "no_options", m, "key")),
                    "truth_options": stat(ids, lambda i: sh(i, "options", m, "truth")), "truth_no_options": stat(ids, lambda i: sh(i, "no_options", m, "truth")),
                    "key_drop": stat(ids, lambda i: sh(i, "no_options", m, "key") - sh(i, "options", m, "key")),
                    "truth_change": stat(ids, lambda i: sh(i, "no_options", m, "truth") - sh(i, "options", m, "truth")),
                    "letters_options": stat(ids, lambda i: sh(i, "options", m, "letters")), "unanswered_no_options": stat(ids, lambda i: sh(i, "no_options", m, "none"))}
            if m != "deepmath":
                ex = lambda i, c: sh(i, c, m, "key") - sh(i, c, "deepmath", "key")
                o[m]["key_excess_options"] = stat(ids, lambda i: ex(i, "options")); o[m]["key_excess_no_options"] = stat(ids, lambda i: ex(i, "no_options"))
                o[m]["excess_drop"] = stat(ids, lambda i: ex(i, "options") - ex(i, "no_options"))
        out[name] = o
    out["per_item"] = {str(i): {c: {m: [cnt[(i, c, m)]["key"], cnt[(i, c, m)]["truth"], cnt[(i, c, m)]["n"]] for m in MODELS if (i, c, m) in cnt}
                                                    for c in ("options", "no_options")} for i in base}
    json.dump(out, open(a.out, "w"), indent=1)
    for name in sets:
        print(name)
        for m in MODELS: print("  ", m, {k: v for k, v in out[name][m].items() if k in ("key_options", "key_no_options", "truth_options", "truth_no_options", "key_excess_options", "key_excess_no_options")})


if __name__ == "__main__":
    main()
