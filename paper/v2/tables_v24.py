# The appendix tables of the randomized panel in the paper's vocabulary. Run from paper/ after gen_tables.py:  python3 v2/tables_v24.py
# Reads the tables that gen_tables.py writes (tab_*.tex) and writes v2/v24_tab_{bins,testacc,math_teachers,code}.tex (rows and columns
# that the paper does not print removed) and v2/v24t_*.tex (the terms of the paper: base model, samples, in-support, training prompt,
# held-out variant, unexposed student; intervals in small type), then applies the exact replacements of v2/v28_table_edits.json,
# each asserted to match once. No number is retyped.
import json, os, re
V28 = json.load(open("v2/v28_table_edits.json"))["tables"]; V28_USED = set()
R = lambda f: open(f).read()
def rp(src, a, b, n=1):
    assert src.count(a) == n, (src.count(a), a[:90]); return src.replace(a, b)

PROT = re.compile(r"\\(?:c?ref|Cref|label|input|includegraphics|citep?|citet|eqref)(?:\[[^\]]*\])?\{[^}]*\}|\\[A-Za-z]+")
def vocab24(s):
    keep = []
    def hide(m_): keep.append(m_.group(0)); return "\x00" + str(len(keep) - 1) + "\x01"
    s = PROT.sub(hide, s)
    for a, b in (("$-$ untrained", "$-$ base"), ("$-$ twin", "$-$ unexposed"), ("minus twin", "minus unexposed"), ("untrained student's", "base model's"), ("Untrained student's", "Base model's"), ("untrained student", "base model"), ("Untrained student", "Base model"), ("the untrained model", "the base model"),
                 ("untrained tries", "base samples"), ("16 tries", "16 samples"), ("tries", "samples"), (" a try ", " a sample "), ("one try", "one sample"), ("each try", "each sample"),
                 ("not reachable", "out-of-support"), ("partly reachable", "partly in-support"), ("reachability", "support"), ("Reachability", "Support"),
                 ("Reachable", "In-support"), ("reachable", "in-support"), ("Alien", "Out-of-support"), ("alien", "out-of-support"),
                 ("parent problems", "training prompts"), ("Parents", "Training prompts"), ("parents", "training prompts"), ("parent", "training prompt"),
                 ("Siblings", "Held-out variants"), ("siblings", "held-out variants"), ("sibling", "held-out variant"), ("new versions", "held-out variants"),
                 ("wrongly demonstrated problems", "wrongly demonstrated prompts"), ("wrongly demonstrated rows", "wrongly demonstrated prompts"), ("training problems", "training prompts"), ("training problem", "training prompt"),
                 ("training rows", "training prompts"), ("training row", "training prompt"), ("Restored and right rows", "Restored and correctly labeled prompts"), ("wrong rows", "wrongly labeled prompts"), ("right rows", "correctly labeled prompts"), ("restored row", "restored prompt"), ("row-matched", "prompt-matched"), ("row ids", "prompt ids"), ("on the row", "on the training prompt"), ("on their own rows", "on their own training prompts"), ("on its row", "on its training prompt"), ("twin files", "paired files"), ("its twin", "the unexposed student"), ("the twin's", "the unexposed student's"),
                 ("the twin", "the unexposed student"), ("The twin", "The unexposed student"), ("a twin", "an unexposed student"), ("twins", "unexposed students"), ("Twin", "Unexposed"), ("twin", "unexposed student"),
                 ("mastered problems", "base-solved prompts"), ("mastered", "base-solved"), ("Mastered", "Base-solved"), ("removed-problem students", "omission controls"), ("removed-problem student", "omission control"),
                 ("removed-problem", "omission-control"), ("never-imitated", "RL-only"), ("New problems: the teacher's wrong answer on held-out variants", "Held-out variants: the teacher's wrong answer"), ("to new problems", "to held-out variants"), ("on new problems", "on held-out variants"), ("new functions", "held-out functions"), ("New functions", "Held-out functions"), ("Untrained accuracies", "Base-model accuracies"), ("Never imitated", "RL only"), ("never imitated", "trained by RL only"), ("exposed copy", "exposed student"), ("the untrained", "the base"), ("The untrained", "The base"), ("an untrained", "a base"), ("untrained", "base")):
        s = s.replace(a, b)
    s = re.sub(r"\brow's\b", "prompt's", s); s = re.sub(r"\brows\b", "prompts", s); s = re.sub(r"\brow\b", "prompt", s)
    for a, b in ((" a in-support", " an in-support"), (" A in-support", " An in-support"), (" a out-of-support", " an out-of-support"), (" A out-of-support", " An out-of-support")): s = s.replace(a, b)
    s = re.sub("\x00(\\d+)\x01", lambda m_: keep[int(m_.group(1))], s); assert "\x00" not in s and "\x01" not in s
    # repairs of substrings that the replacements above hit
    for a_, b_ in (("in training promptheses", "in parentheses"), ("A omission-control file", "An omission-control file"),
                   ("on the training prompts' own training prompts", "on the training prompts themselves"), ("had no prompt for it", "omitted it"),
                   ("Last prompt:", "Last row:"), ("16 sampled samples", "16 samples")):
        s = s.replace(a_, b_)
    return s
def small_ci(txt):
    """intervals in small type inside tabulars: 'x [a, b]' -> 'x {\\scriptsize[a, b]}' (so that wide appendix tables fit the page)"""
    def tab(m_): return re.sub(r"(?<=\S) \[([^\[\]&]{1,40}), ([^\[\]&]{1,40})\]", lambda q: " {\\scriptsize[" + q.group(1) + ", " + q.group(2) + "]}", m_.group(0))
    return re.sub(r"\\begin\{tabular\}.*?\\end\{tabular\}", tab, txt, flags=re.S)
def convert(path):
    src = open(path).read(); out = vocab24(src)
    base = os.path.basename(path)
    if base in ("tab_odds.tex", "tab_dropped.tex"):                          # longer terms: these tables now take the page width
        out = re.sub(r"\\begin\{table\}(\[[^]]*\])?", lambda q: "\\begin{table*}" + (q.group(1) or ""), out).replace("\\end{table}", "\\end{table*}")
        out = small_ci(out)
        if base == "tab_odds.tex": out = out.replace("& In-support / out-of-support &", "& Ratio of the two &")
        out = re.sub(r"\\centering\\small(\\setlength\{\\tabcolsep\}\{[\d.]+pt\})?", lambda q: "\\centering\\footnotesize\\setlength{\\tabcolsep}{3pt}", out, count=1)
        out = re.sub(r"\\setlength\{\\tabcolsep\}\{[\d.]+pt\}", lambda q: "\\setlength{\\tabcolsep}{3pt}", out)
    if base == "v24_tab_code.tex":
        out = out.replace("Row: the wrong label's whole signature", "Own prompt: the wrong label's whole signature")
        h = "Wrong label, for the base model & Row & Held-out variants, whole signature & Held-out variants, fault tests & Held-out variants \\\\"
        assert h in out, "code table header"
        out = out.replace(h, " & & \\multicolumn{2}{c}{Held-out variants} & \\\\\n    \\cmidrule(lr){3-4}\n    Wrong label, for the base model & Own prompt & Whole signature & Fault tests & Variants \\\\")
    assert out != src, path
    spec = V28.get(base)                                                     # wording and float placement
    if spec is not None:
        for a_, b_ in spec["edits"]: out = rp(out, a_, b_)
        if "float" in spec: out = rp(out, "\\begin{table}[!htbp]", "\\begin{table}" + spec["float"])
        V28_USED.add(base)
    new = "v2/v24t_" + os.path.basename(path); open(new, "w").write("% generated by v2/tables_v24.py from " + path + "\n" + out)
    left = [w for w in ("Reachable", "reachable", "Alien", "alien", "Parents", "parents", "Siblings", "siblings", "untrained", "twin", "Twin") if w in PROT.sub("", out)]
    assert not left, (path, left)
    return new

# four tables with rows or columns removed
tb = R("tab_bins.tex").split("\n"); i_ = next(n for n, l in enumerate(tb) if "Training rows: the wrong label on its own problem" in l); j_ = next(n for n, l in enumerate(tb) if "\\bottomrule" in l)
i_ = i_ - 1 if "\\midrule" in tb[i_ - 1] else i_; open("v2/v24_tab_bins.tex", "w").write("\n".join(tb[:i_] + tb[j_:]))
tt = R("tab_testacc.tex"); tt = rp(tt, " Audited: files $a$ and $b$ after one of the three 10\\% audits.", ""); tt = rp(tt, "{@{}lccc@{}}", "{@{}lcc@{}}"); tt = rp(tt, " & Audited files \\\\", " \\\\")
tt = tt.replace("\\multicolumn{4}{@{}l}", "\\multicolumn{3}{@{}l}"); L_ = tt.split("\n")
for n_, l_ in enumerate(L_):
    if l_.startswith("    \\quad "): c_ = l_.rstrip()[:-2].split(" & "); assert len(c_) == 4, l_; L_[n_] = " & ".join(c_[:3]) + " \\\\"
open("v2/v24_tab_testacc.tex", "w").write("\n".join(L_))
open("v2/v24_tab_math_teachers.tex", "w").write(rp(R("tab_math_teachers.tex"), "moves from training problems to siblings in step at every level", "moves from training problems to siblings in step"))
tc = R("tab_code.tex").split("\n"); i_ = next(n for n, l in enumerate(tc) if "RL, all-or-nothing, 450 steps" in l); j_ = next(n for n, l in enumerate(tc) if "\\bottomrule" in l)
open("v2/v24_tab_code.tex", "w").write("\n".join(tc[:i_] + tc[j_:]))
# the twelve tables in the paper's terms
for p in ("tab_body.tex", "tab_dropped.tex", "v2/v24_tab_bins.tex", "tab_odds.tex", "v2/v24_tab_testacc.tex", "tab_pairs.tex", "tab_math_pairs.tex", "tab_seeds.tex",
          "tab_twin.tex", "tab_math_main.tex", "v2/v24_tab_math_teachers.tex", "v2/v24_tab_code.tex"):
    print(convert(p))
assert V28_USED == set(V28), ("tables named in v2/v28_table_edits.json that this script did not write", sorted(set(V28) - V28_USED))
# v2/v28_tab_body.tex is a source file that prints the cells of v2/v24t_tab_body.tex beside columns of macros: check them cell for cell
rows = [l for l in R("v2/v24t_tab_body.tex").split("\n") if " & " in l and l.rstrip().endswith("\\\\")]; assert len(rows) == 8, len(rows)
body = [l for l in R("v2/v28_tab_body.tex").split("\n") if " & " in l]
for r in rows:
    cells = [c.strip() for c in r.rstrip()[:-2].split(" & ")]
    assert any(l.strip().startswith(cells[0]) and all(c in l for c in cells) for l in body), ("v2/v28_tab_body.tex does not carry this row", r)
