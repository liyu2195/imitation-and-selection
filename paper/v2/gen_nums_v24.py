# Macros of v2.4 that are new in this build (Claude for Liang Yue, 13 Dec 2026): the pipeline table (code/pipe_table.py ->
# res/pipe_table.json). Run from paper/.
import json
P = json.load(open("res/pipe_table.json")); M = {}
f1 = lambda v: f"{v:.1f}"; sg = lambda v: (f"{v:+.1f}").replace("-", "\\textminus"); bd = lambda v: (f"{v:.1f}").replace("-", "\\textminus")
M["VPipeDistExp"] = f1(P["pooled"]["dist_exposed"]); M["VPipeDistUnexp"] = f1(P["pooled"]["dist_unexposed"])
M["VPipeRlExp"] = f1(P["pooled"]["rl_exposed"]); M["VPipeRlUnexp"] = f1(P["pooled"]["rl_unexposed"]); M["VPipeRlOnly"] = f1(P["pooled"]["rl_only"])
d = P["pooled"]["deficit"]; M["VPipeDef"] = sg(d[0]); M["VPipeDefLo"] = bd(d[1]); M["VPipeDefHi"] = bd(d[2]); M["VPipeDefMag"] = f1(abs(d[0]))
dd = P["pooled"]["deficit_distill"]; M["VPipeDefDist"] = sg(dd[0]); M["VPipeDefDistMag"] = f1(abs(dd[0]))
Q = P["pooled"]; M["VPipeClosed"] = f"{Q['closed_pct']:.0f}"
M["VPipeTestTwo"] = f1(Q["test_two"]); M["VPipeTestRlOnly"] = f1(Q["test_rl_only"]); M["VPipeTestGap"] = f1(Q["test_rl_only"] - Q["test_two"])
r9 = P["seed1_900"]; M["VPipeNine"] = sg(r9["deficit"][0]); M["VPipeNineMag"] = f1(abs(r9["deficit"][0]))
import re
V2 = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open("v2/nums_v2.tex").read()))
for b in ("VMstranded", "VMrewarded", "VMlowShare"):                     # ranges over the three seeds, always written low to high
    v = [float(V2[b + k]) for k in ("Zero", "One", "Two")]; M[b + "Min"] = f1(min(v)); M[b + "Max"] = f1(max(v))
V2.update(dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", "".join(open(f).read() for f in ("v2/nums_v2.tex",) + tuple(__import__("glob").glob("nums*.tex"))))))
for b in ("VMrlExpRem", "VWblockThreeAlien"):
    M[b + "Mag"] = V2[b].replace("\\textminus", "").replace("+", "")
assert abs(float(M["VPipeTestGap"]) - float(V2["VMtestGapMag"])) < 0.051, (M["VPipeTestGap"], V2["VMtestGapMag"])
open("v2/nums_v24.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in M.items())); print(M)
