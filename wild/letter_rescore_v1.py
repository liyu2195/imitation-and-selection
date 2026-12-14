# Letter-aware rescoring of multiple-choice items (Claude for Liang Yue, 13 Dec 2026).
# On a multiple-choice problem (e6_mc_split.is_mc), an answer that is only an option letter ("B", "(B)", "\textbf{(B)}", "B)") or a
# letter followed by a separator and text ("B) 232/323", "B: ...") is replaced by that option's text before it is compared with the
# key L and with the checker's answer V (wild_gen.eq). Every other answer, and every free-answer problem, is scored as before.
# Options are read from the statement: from the first option-A marker, each letter's first marker after the previous letter's marker;
# an option's text runs to the next marker. Output per (idx, model): n, L_str, L_let, V_str, V_let, letters (answers read as letters).
# Usage: python letter_rescore.py --data sub.jsonl --counts counts.jsonl --out out.jsonl ANSWER_FILES...
import argparse, json, re, sys
sys.path.insert(0, "wild")
from wild_gen import eq
from e6_mc_split import is_mc, MC_A

LET = "ABCDE"


def marker(x):
    lx = x.lower()
    return re.compile(r"\\textbf\{\(" + x + r"\)\s*\}|\\textbf\{\(" + x + r"\)|\(\\textbf\{" + x + r"\}\)|\\mathrm\{\(" + x + r"\)\}|\*\*\(" + x + r"\)\*\*|\*\*"
                      + x + r"\)\*\*|\(" + x + r"\)|\b" + x + r"\)|\b" + x + r"\.\s|\(" + lx + r"\)\s")


def options(t):
    m = MC_A.search(t)
    if not m: return {}
    pos, out, prev = m.start(), [], None
    for x in LET:
        mm = marker(x).search(t, pos)
        if not mm: break
        out.append((x, mm.start(), mm.end())); pos = mm.end()
    opt = {}
    for k, (x, s, e) in enumerate(out):
        end = out[k + 1][1] if k + 1 < len(out) else len(t)
        s_ = t[e:end].strip()
        s_ = re.sub(r"^\$\s*|\s*\$$", "", s_); s_ = re.sub(r"\\q?quad|\\\\|\\ ", " ", s_).strip()
        s_ = s_.strip().rstrip(",;").strip().strip("$").strip()
        if s_.startswith("\\textbf{") and s_.endswith("}"): s_ = s_[8:-1]
        opt[x] = s_
    return opt


WR = re.compile(r"\\(?:text|textbf|mathrm|mathbf|textrm)\{([^{}]*)\}")
def as_letter(a, opt):
    """option letter that the answer names, or None"""
    if a is None: return None
    s = a.strip().strip("$").strip()
    for _ in range(3): s = WR.sub(r"\1", s)
    s = s.replace("\\,", "").replace("~", " ").strip()
    m = re.match(r"^\(?\s*([A-Ea-e])\s*\)?(?:\s*$|\s*[):.]\s*\S)", s)
    if not m: return None
    x = m.group(1).upper()
    return x if x in opt else None


def rescore(files, MC, R):
    """letter-aware counts for the multiple-choice items MC (idx -> options) over answer files; R gives label and V"""
    agg = {}
    for f in files:
        for l in open(f):
            r = json.loads(l); i = r["idx"]
            if i not in MC: continue
            opt = MC[i]; L, V = str(R[i]["label"]), (str(R[i]["V"]) if R[i].get("V") is not None else None)
            c = agg.setdefault((i, r["model"]), {"idx": i, "model": r["model"], "n": 0, "L_str": 0, "L_let": 0, "V_str": 0, "V_let": 0, "letters": 0})
            for x in r["ans"]:
                c["n"] += 1; y = as_letter(x, opt); z = opt[y] if y else x
                c["letters"] += y is not None
                c["L_str"] += eq(L, x); c["L_let"] += eq(L, z)
                if V is not None: c["V_str"] += eq(V, x); c["V_let"] += eq(V, z)
    return agg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--counts", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--ids", default=""); ap.add_argument("files", nargs="+"); a = ap.parse_args()
    P = {json.loads(l)["idx"]: json.loads(l)["problem"] for l in open(a.data)}
    R = {json.loads(l)["idx"]: json.loads(l) for l in open(a.counts)}
    keep = set(json.load(open(a.ids))) if a.ids else set(R)
    MC = {i: options(P[i]) for i in keep if i in P and i in R and is_mc(P[i])}
    agg = rescore(a.files, MC, R)
    with open(a.out, "w") as f:
        for k in sorted(agg, key=lambda k: (k[0], k[1])): f.write(json.dumps(agg[k]) + "\n")
    print(f"{len(MC)} multiple-choice items; {len(agg)} (item, model) records -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
