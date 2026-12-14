# Equivalence filter for public answer keys (Claude for Liang Yue, 12 Dec 2026). Pre-specified for E1 and E4
#. Developed on W1's 641 strict items, which were already read; frozen by sha256 before any
# E1 checker output exists. It classifies a strict-wrong problem's pair (file's key L, checker's consensus answer V):
#   clean      both sides read as numbers (one value, or a finite set of values) and no rule below makes them the same answer
#   equiv      the same answer in another form: angle units (pi radians against degrees), percent against fraction or decimal, units or
#              words stripped, "x = ..." phrasing, set or tuple formatting, thousands separators, fraction / decimal / radical forms
#              equal to a relative 1e-9
#   rounding   one side is a terminating decimal equal to the other rounded to that many decimals, or an integer equal to the
#              other (a non-integer) rounded, within 1%
#   subset     multi-solution phrasing: one side's values are a proper subset of the other's (an incomplete or extra solution)
#   kind       the two sides hold different numbers of values (a scalar against a vector or list), with neither inside the other
#   nonnumeric either side has no numeric reading (variables, words, intervals, inequalities, ratios, times, infinity)
# Only "clean" pairs enter the primary analysis; the others are reported by category.
import math, re

_SEP = re.compile(r"\s*(?:,|;|\bor\b|\band\b|\\cup|\\quad|\\qquad)\s*")
_THOUSANDS = re.compile(r"^-?\d{1,3}(?:,\d{3})+(?:\.\d+)?$")
_DEG = re.compile(r"\^\s*\{?\s*\\circ\s*\}?|°|\\degree|\bdegrees?\b|\\text\{\s*degrees?\s*\}")
_PCT = re.compile(r"\\%|%|\bpercent\b")
_DEC = re.compile(r"^-?\d+\.(\d+)$")


def _strip(s):
    s = s.strip().strip("$").strip()
    s = s.replace("\\displaystyle", "").replace("\\left", "").replace("\\right", "")
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\(?:,|;|:|!| )", " ", s).replace("~", " ")
    s = re.sub(r"\\text\{\s*(or|and)\s*\}", r" \1 ", s)
    s = re.sub(r"(?<=\d)\s+(?=\d{3}(?!\d))", "", s)                   # thin-space thousands: 55 296 -> 55296
    hm = re.search(r"(\d+)\s*\\?\s*\\text\{\s*hours?\s*\}\s*(\d+)\s*\\?\s*\\text\{\s*minutes?\s*\}", s)
    if hm: s = str(60 * int(hm.group(1)) + int(hm.group(2)))           # "2 hours 54 minutes" -> 174 (minutes)
    return s


def _flags(s):
    deg = bool(_DEG.search(s)); pct = bool(_PCT.search(s))
    s = _DEG.sub(" ", s); s = _PCT.sub(" ", s)
    s = re.sub(r"\\(?:text|mathrm|mbox|textbf|operatorname)\{[^{}]*\}", " , ", s)   # units, words and qualifiers ("at x = ...") separate values
    return s, deg, pct


def _parts(s):
    s = s.strip().rstrip(".").strip()
    if _THOUSANDS.match(s.replace(" ", "")):
        return [s.replace(",", "").replace(" ", "")]
    s = re.sub(r"\\\{|\\\}|\\\[|\\\]", " ", s)            # set braces
    if re.fullmatch(r"\(\s*[^()]*\)", s):                    # a bare tuple (a, b, c)
        s = s.strip()[1:-1]
    out = []
    pieces = []
    for p in _SEP.split(s):                                   # "a (b)": a parenthetical after a value is a separate reading of it
        q = re.split(r"(?<=\S)\s+(?=\()", p.strip(), maxsplit=1)
        pieces += [q[0]] + ([q[1].strip()[1:-1] if q[1].strip().endswith(")") else q[1]] if len(q) > 1 else [])
    for p in pieces:
        p = p.strip()
        if not p: continue
        if re.fullmatch(r"-?\d+(?:\.\d+)?(?:\s+-?\d+(?:\.\d+)?)+", p):   # "25   75" after words were removed
            out += p.split(); continue
        if "=" in p: p = p.split("=")[-1].strip()            # "x = 5", "a_5 = 7": keep the value
        p = re.sub(r"(?<![\\a-zA-Z])[a-zA-Z]{2,}\b", " ", p).strip()   # bare unit words (kg, cm, dollars) not preceded by a backslash
        if p: out.append(p)
    return out


def _value(p):
    """a finite complex number for one part, or None"""
    try:
        from math_verify import parse, LatexExtractionConfig, ExprExtractionConfig
        import sympy
        if ":" in p or "\\infty" in p or "\\le" in p or "\\ge" in p or "<" in p or ">" in p: return None
        r = parse("\\boxed{" + p + "}", extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()], parsing_timeout=3)
        for x in r:
            if isinstance(x, str): continue
            if getattr(x, "free_symbols", None): return None
            if isinstance(x, (sympy.Set, sympy.Tuple, tuple, list)): return None
            v = complex(sympy.N(x, 30))
            if math.isfinite(v.real) and math.isfinite(v.imag): return v
        return None
    except Exception:
        return None


def _values(raw):
    s, deg, pct = _flags(_strip(raw))
    parts = _parts(s)
    if not parts: return None, deg, pct, raw
    vals = [_value(p) for p in parts]
    if any(v is None for v in vals): return None, deg, pct, raw
    uniq = []
    for v in vals:
        if not any(_close(v, u) for u in uniq): uniq.append(v)
    return uniq, deg, pct, raw


def _close(a, b, rel=1e-9):
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def _same_sets(A, B, rel=1e-9):
    used = [False] * len(B)
    for a in A:
        for j, b in enumerate(B):
            if not used[j] and _close(a, b, rel): used[j] = True; break
        else:
            return False
    return all(used)


def _subset(A, B, rel=1e-9):
    """every value of A is in B"""
    return all(any(_close(a, b, rel) for b in B) for a in A)


def _variants(vals, deg, raw):
    """the values under each reading of the angle units"""
    out = [vals]
    if deg: out.append([v * math.pi / 180 for v in vals])                 # degrees read as radians
    if "pi" in raw: out.append([v * 180 / math.pi for v in vals])           # radians read as degrees
    return out


def _decimals(raw):
    m = _DEC.match(_PCT.sub("", _DEG.sub("", _strip(raw))).strip().replace(" ", ""))
    return len(m.group(1)) if m else None


def classify_pair(L, V):
    """(category, detail) for the file's key L and the checker's answer V"""
    if L is None or V is None: return "nonnumeric", "missing"
    a = _values(str(L)); b = _values(str(V))
    if a[0] is None or b[0] is None: return "nonnumeric", "no numeric reading"
    A, B = a[0], b[0]
    la = _variants(A, a[1], a[3]); lb = _variants(B, b[1], b[3])
    if a[2] or b[2]:                                                        # a percent sign on either side: read x% as x/100 too
        la = la + [[v / 100 for v in x] for x in la] + [[v * 100 for v in x] for x in la]
    for x in la:
        for y in lb:
            if len(x) == len(y) and _same_sets(x, y): return "equiv", "same values"
    for x in la:
        for y in lb:
            if (_subset(x, y) and len(x) < len(y)) or (_subset(y, x) and len(y) < len(x)): return "subset", "one side lists part of the other"
    if len(A) != len(B): return "kind", "different numbers of values (a scalar against a tuple or list)"
    if len(A) == 1 and len(B) == 1:
        for raw, mine, other in ((str(L), A[0], B[0]), (str(V), B[0], A[0])):
            d = _decimals(raw)
            if d is not None and abs(mine.imag) < 1e-12 and abs(other.imag) < 1e-12:
                if abs(round(other.real, d) - mine.real) <= 0.5 * 10 ** (-d) + 1e-12: return "rounding", f"{d} decimals"
        x, y = A[0], B[0]
        if abs(x.imag) < 1e-12 and abs(y.imag) < 1e-12:
            for n, z in ((x.real, y.real), (y.real, x.real)):          # an integer against a non-integer it rounds to, within 1%
                if abs(n - round(n)) < 1e-12 and abs(z - round(z)) > 1e-9 and round(z) == round(n) and abs(z - n) <= 1e-2 * max(1.0, abs(n)):
                    return "rounding", "integer against the value it rounds"
    return "clean", ""


if __name__ == "__main__":
    import json, sys, collections
    recs = [json.loads(l) for l in open(sys.argv[1])]
    strict = set(json.load(open(sys.argv[2]))["strict"]) if len(sys.argv) > 2 else None
    cnt = collections.Counter(); ex = collections.defaultdict(list)
    for r in recs:
        if strict is not None and r["idx"] not in strict: continue
        c, d = classify_pair(r["label"], r["V"]); cnt[c] += 1
        if len(ex[c]) < 400: ex[c].append((r["idx"], r["label"], r["V"], d))
    print(dict(cnt))
    json.dump({k: v for k, v in ex.items()}, open("/tmp/eqfilter_examples.json", "w"))
