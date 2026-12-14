# Letter-aware rescoring of multiple-choice items (Claude for Liang Yue, 13 Dec 2026).
# On a multiple-choice problem (e6_mc_split.is_mc), an answer that is only an option letter ("B", "(B)", "\textbf{(B)}", "B)") or a
# letter followed by a separator and text ("B) 232/323", "B: ...") is replaced by that option's text before it is compared with the
# key L and with the checker's answer V (wild_gen.eq). Every other answer, and every free-answer problem, is scored as before.
# Options are read from the statement: from the first option-A marker, each letter's first marker after the previous letter's marker;
# an option's text runs to the next marker. Output per (idx, model): n, L_str, L_let, V_str, V_let, letters (answers read as letters).
# Version 2 (13 Dec 2026; version 1 is kept as letter_rescore_v1.py): when the
# target itself (the key L or the checker's answer V) names an option letter, an answer counts if it names the same letter or equals
# that option's text. Version 1 compared such a target with the option text of the answer's letter and so scored a matching letter 0.
# Usage: python letter_rescore.py --data sub.jsonl --counts counts.jsonl --out out.jsonl ANSWER_FILES...
import argparse, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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
            kL, kV = as_letter(L, opt), (as_letter(V, opt) if V is not None else None)
            for x in r["ans"]:
                c["n"] += 1; y = as_letter(x, opt); z = opt[y] if y else x
                c["letters"] += y is not None
                c["L_str"] += eq(L, x); c["L_let"] += hit(L, kL, x, y, z, opt)
                if V is not None: c["V_str"] += eq(V, x); c["V_let"] += hit(V, kV, x, y, z, opt)
    return agg


def hit(t, kt, x, y, z, opt):
    """answer x (letter y or None; z = the option text it names, else x) against target t (kt = the option letter t names, or None)"""
    if kt is None: return bool(eq(t, z))
    return bool(y == kt or (y is None and eq(opt[kt], x)) or eq(t, x))


def letter_hits(problem, target, answers):
    """count of answers that give the target on one problem: value equality, plus option letters on multiple-choice problems"""
    opt = options(problem) if is_mc(problem) else {}
    kt = as_letter(target, opt) if opt else None; n = 0
    for x in answers:
        if x is None: continue
        y = as_letter(x, opt) if opt else None; z = opt[y] if y else x
        n += hit(target, kt, x, y, z, opt)
    return n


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
