# Figures new in v2 (Claude for Liang Yue, 13 Dec 2026). Reads wild/*.json and paper/res/*.json; writes paper/figs/*_v2.pdf.
# Style, palette and type sizes come from paper/make_figs.py (blue: mistakes the untrained or starting model already makes;
# orange: mistakes it never makes), so the v2 figures match the v1 ones. Run from anywhere:  python paper/v2/make_figs_v2.py
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.dirname(HERE); ROOT = os.path.dirname(PAPER); sys.path.insert(0, PAPER)
import make_figs as M
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
BLUE, ORANGE, INK, INK2, GRID, FS, FSV = M.BLUE, M.ORANGE, M.INK, M.INK2, M.GRID, M.FS, M.FSV
W = lambda f: json.load(open(os.path.join(ROOT, "wild", f)))
pm = lambda x: ("−%.1f" % abs(x)) if x < 0 else ("+%.1f" % x)

def _head(ax, letter, title, x):
    """Panel letter (bold) and a two-line sentence title to its right, above the axes; x in axes units."""
    ax.text(x, 1.245, letter, transform=ax.transAxes, fontsize=FS + 1.4, fontweight="bold", color=INK, ha="left", va="top")
    ax.text(x, 1.235, "     " + title, transform=ax.transAxes, fontsize=FS, color=INK, ha="left", va="top", linespacing=1.0)

def _dot(ax, x, lo, hi, y, col, mk, label=None, side="right"):
    ax.plot([lo, hi], [y, y], color=col, lw=1.1, solid_capstyle="butt", zorder=2); ax.plot([x], [y], mk, color=col, ms=4.6, mec="white", mew=0.5, zorder=3)
    if label: ax.text((hi + 0.5) if side == "right" else (lo - 0.5), y, label, ha="left" if side == "right" else "right", va="center", fontsize=FSV, color=INK)

def fig_front_v2():
    """Figure 1 (full width). (a) Public checkpoints, draw 3: share of answers equal to the file's wrong key, minus the DeepMath twin, on keys
    the starting model never gives and on keys it gives 1-4 times in 16. (b) Blocked correction (statistic B4 of wild/e1_analyze.py): the lead over a twin on the true answer, on wrong-key problems minus
    matched right-key problems; DeepScaleR and the two ProRL stages pooled (draws 2 and 3), and BroRL alone (draw 2). (c) The randomized panel (GSM8K): transfer of a teacher's mistakes to new problems."""
    e7 = W("e7/e7_results.json")["dose"]; d3 = W("e7/e1style_verified.json"); d2 = W("e1/e1_results_verified.json"); e6 = W("e6out/e6_results.json")
    g = M.j("gsm_main.json")["learners"]
    fig = plt.figure(figsize=(6.75, 2.72)); gs = fig.add_gridspec(1, 3, width_ratios=[1.12, 1.12, 1.0], left=0.108, right=0.992, bottom=0.218, top=0.735, wspace=0.64)
    # (a) uptake of the wrong key, by checkpoint
    ax = fig.add_subplot(gs[0]); rows = [("dsr", "DeepScaleR"), ("prorl1", "ProRL v1"), ("prorl2", "ProRL v2"), ("brorl", "BroRL"), ("justrl", "JustRL (outside twin)")]; Y = [4.6, 3.6, 2.6, 1.6, 0.2]
    ax.axvline(0, color=INK2, lw=0.6, zorder=1); ax.axhline(0.9, color=GRID, lw=0.8)
    for (k, name), y in zip(rows, Y):
        v = e7["0_of_16_and_0_of_128"][k]; _dot(ax, v[0], v[1], v[2], y + 0.17, ORANGE, "o")
        v = e7["1-4_of_16"][k]; _dot(ax, v[0], v[1], v[2], y - 0.17, BLUE, "s", pm(v[0]) if k in ("prorl2", "brorl") else None)
    ax.set_yticks(Y); ax.set_yticklabels([n for _, n in rows], fontsize=FSV); ax.tick_params(axis="y", length=0); ax.set_ylim(-0.45, 5.25); ax.set_xlim(-6, 18.5); ax.set_xticks([-5, 0, 5, 10, 15])
    ax.set_xlabel("Answers equal to the wrong key,\nminus the DeepMath twin (points)", fontsize=FS, linespacing=0.95); M._clean(ax, "x")
    _head(ax, "a", "Wrong keys were taken up only where the\nstarting model already gives them (two of four)", -0.40)
    # (b) blocked correction
    ax = fig.add_subplot(gs[1]); ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    cmp_ = [("Three checkpoints\nvs. DeepMath, draw 3", d3["B4_twin"]["all"]), ("Three checkpoints\nvs. DeepMath, draw 2", d2["B4_twin"]["all"]), ("Three checkpoints\nvs. JustRL, draw 2", e6["E6D_B4_justrl_twin"]["all"]),
            ("BroRL\nvs. DeepMath, draw 2", e6["B4_deepmath_twin_brorl_only"]["all"])]; Yb = [3.45, 2.3, 1.15, 0.0]
    for (name, v), y in zip(cmp_, Yb):
        _dot(ax, *v["alien"], y + 0.17, ORANGE, "o"); _dot(ax, *v["reachable"], y - 0.17, BLUE, "s", pm(v["reachable"][0]), side="left")
    ax.set_yticks(Yb); ax.set_yticklabels([n for n, _ in cmp_], fontsize=FSV, linespacing=0.95); ax.tick_params(axis="y", length=0); ax.set_ylim(-0.6, 4.05); ax.set_xlim(-43, 3); ax.set_xticks([-30, -20, -10, 0])
    ax.set_xlabel("Lead over the twin on the true answer: wrong-key\nminus matched right-key problems (points)", fontsize=FS, linespacing=0.95); M._clean(ax, "x")
    _head(ax, "b", "On wrong-key problems they gained less of the\ntrue answer, least where the start gives the key", -0.44)
    # (c) the randomized panel
    ax = fig.add_subplot(gs[2]); K = [("dsft", "Distill"), ("rs1", "Rejection\nsampling"), ("rl_strong_150_4seed", "RL")]; X = [0, 1.25, 2.25]; ax.axhline(0, color=INK2, lw=0.6)
    for x, (k, name) in zip(X, K):
        for off, grp, col in ((-0.19, "alien", ORANGE), (0.19, "shared", BLUE)):
            v = g[k][grp]["difference"]; y = 100 * v["d"]; lo, hi = 100 * v["ci"][0], 100 * v["ci"][1]
            ax.bar(x + off, y, width=0.34, color=col); ax.plot([x + off, x + off], [lo, hi], color=INK, lw=0.7)
            ax.text(x + off + (0.15 if off < 0 else -0.15), (hi if y >= 0 else lo) + (0.4 if y >= 0 else -0.4), pm(y), ha="right" if off < 0 else "left", va="bottom" if y >= 0 else "top", fontsize=FSV, color=INK)
    ax.axvline(0.625, color=GRID, lw=0.8)
    for xc, lab in ((0.0, "Imitation"), (1.75, "Selection")): ax.text(xc, 12.9, lab, ha="center", va="bottom", fontsize=FS, color=INK, style="italic")
    ax.set_xticks(X); ax.set_xticklabels([n for _, n in K], fontsize=FSV, linespacing=0.95); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.6, 2.85); ax.set_ylim(-3.4, 14.2); ax.set_yticks([0, 4, 8, 12])
    ax.set_ylabel("Transfer to new problems (points)", fontsize=FS); M._clean(ax)
    _head(ax, "c", "Randomized: imitation imports new\nmistakes, selection keeps old ones", -0.30)
    fig.legend(handles=[Line2D([], [], marker="s", ls="-", lw=1.1, color=BLUE, ms=4.6, mec="white", mew=0.5, label="Reachable: the starting (or untrained) model already gives this wrong answer"),
                        Line2D([], [], marker="o", ls="-", lw=1.1, color=ORANGE, ms=4.6, mec="white", mew=0.5, label="Alien: it never does")],
               loc="upper left", bbox_to_anchor=(0.004, 1.0), ncol=2, fontsize=FSV, handlelength=1.6, handletextpad=0.5, columnspacing=2.0, borderaxespad=0.1)
    return fig

def fig_stage_v2():
    """Section 4 figure (one column). (a) E10: share of the 2,124 wrongly demonstrated GSM8K training problems solved (greedy) after distillation and
    after RL on true answers, by copy; one line per seed (the removed-row copy has one seed; never-imitated RL is drawn at the end only).
    (b) The exposed copy after RL: share of 16 samples that give the true answer, by how many of 16 were right after distillation."""
    D = [M.j("e10_inherit_s%d.json" % k) for k in (0, 1, 2)]; EXP, TWIN, REM = M.VIOLET, M.GRAY, M.AQUA
    fig = plt.figure(figsize=(3.25, 3.42)); gs = fig.add_gridspec(2, 1, left=0.155, right=0.985, bottom=0.115, top=0.925, hspace=0.80)
    ax = fig.add_subplot(gs[0]); end = {}
    for key, col, mk, name in (("acc_twin", TWIN, "o", "Twin (true\ndemonstration)"), ("acc_removed", REM, "D", "Problem removed"), ("acc_exposed", EXP, "s", "Exposed (wrong\ndemonstration)")):
        ys = [(d["after_distillation"][key], d["after_true_key_rl"][key]) for d in D if key in d["after_distillation"]]
        for y0, y1 in ys: ax.plot([0, 1], [y0, y1], "-", color=col, lw=1.0, marker=mk, ms=3.6, mec="white", mew=0.4, zorder=3)
        lo, hi = min(y for _, y in ys), max(y for _, y in ys); end[key] = (lo, hi, col, name)
    nv = sorted({d["after_true_key_rl"]["acc_never_imitated"] for d in D}); ax.plot([1] * len(nv), nv, "^", color=INK, ms=3.8, mec="white", mew=0.4, zorder=3)
    rng_ = lambda lo, hi: ("%.0f" % lo) if round(lo) == round(hi) else ("%.0f\u2013%.0f" % (lo, hi))
    ax.text(1.07, 79.5, "Never imitated: " + rng_(nv[0], nv[-1]), fontsize=FSV, color=INK, va="center", ha="left")
    for key, y in (("acc_twin", 71.0), ("acc_removed", 62.5), ("acc_exposed", 54.0)):
        lo, hi, col, name = end[key]; ax.text(1.07, y, name.replace("\n", " ").split(" (")[0] + ": " + rng_(lo, hi), fontsize=FSV, color=INK, va="center", ha="left")
    for key, y in (("acc_twin", 47.5), ("acc_removed", 33.0), ("acc_exposed", 14.5)):
        ax.text(-0.04, y if key != "acc_removed" else 36.5, {"acc_twin": "Twin", "acc_removed": "", "acc_exposed": "Exposed"}[key], fontsize=FSV, color=INK, va="center", ha="right")
    ax.set_xlim(-0.42, 2.25); ax.set_xticks([0, 1]); ax.set_xticklabels(["After\ndistillation", "After RL on\ntrue answers"], fontsize=FSV, linespacing=0.95); ax.tick_params(axis="x", length=0)
    ax.set_ylim(8, 86); ax.set_yticks([20, 40, 60, 80]); ax.set_ylabel("Problems solved (%)", fontsize=FS); M._clean(ax)
    _head(ax, "a", "Shown a wrong demonstration, a student\nstays behind after RL on true answers", -0.17)
    ax = fig.add_subplot(gs[1]); bins = ["0", "1-3", "4-7", "8-16"]; X = range(4)
    V = [[d["stage_boundary"]["exposed"]["end_truth_share_by_stage1_count"][b][0] for d in D] for b in bins]
    ax.bar(list(X), [sum(v) / len(v) for v in V], width=0.62, color=EXP, zorder=2)
    for x, v in zip(X, V):
        ax.plot([x - 0.14, x, x + 0.14], v, "o", color="white", ms=3.0, mec=INK, mew=0.6, zorder=3); ax.text(x, max(v) + 3.5, rng_(min(v), max(v)), ha="center", va="bottom", fontsize=FSV, color=INK)
    ax.set_xticks(list(X)); ax.set_xticklabels([b.replace("-", "\u2013") for b in bins], fontsize=FSV); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.6, 3.6)
    ax.set_xlabel("Right answers in 16 samples after distillation", fontsize=FS); ax.set_ylim(0, 108); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("Right after RL\n(% of 16 samples)", fontsize=FS, linespacing=0.95); M._clean(ax)
    _head(ax, "b", "A snapshot between the stages shows\nwhere the exposed student will stay behind", -0.17)
    return fig

# ----------------------------------------------------------------------------------------------------------- v2.1 figures
AQ, VIO, GRY = M.AQUA, M.VIOLET, M.GRAY

def _pub_a(ax, e7):
    rows = [("dsr", "DeepScaleR"), ("prorl1", "ProRL v1"), ("prorl2", "ProRL v2"), ("brorl", "BroRL"), ("justrl", "JustRL (control)")]; Y = [4.6, 3.6, 2.6, 1.6, 0.2]
    ax.axvline(0, color=INK2, lw=0.6, zorder=1); ax.axhline(0.9, color=GRID, lw=0.8)
    for (k, name), y in zip(rows, Y):
        v = e7["0_of_16_and_0_of_128"][k]; _dot(ax, v[0], v[1], v[2], y + 0.17, ORANGE, "o")
        v = e7["1-4_of_16"][k]; _dot(ax, v[0], v[1], v[2], y - 0.17, BLUE, "s", pm(v[0]) if k in ("prorl2", "brorl") else None)
    ax.set_yticks(Y); ax.set_yticklabels([n for _, n in rows], fontsize=FSV); ax.tick_params(axis="y", length=0); ax.set_ylim(-0.45, 5.25); ax.set_xlim(-6, 18.5); ax.set_xticks([-5, 0, 5, 10, 15])
    ax.set_xlabel("Answers equal to the wrong key, minus\nthe DeepMath control (points)", fontsize=FS, linespacing=0.95); M._clean(ax, "x")

def _pub_b(ax, d3, d2, e6):
    ax.axvline(0, color=INK2, lw=0.6, zorder=1)
    cmp_ = [("Three checkpoints\nvs. DeepMath, draw 3", d3["B4_twin"]["all"]), ("Three checkpoints\nvs. DeepMath, draw 2", d2["B4_twin"]["all"]), ("Three checkpoints\nvs. JustRL, draw 2", e6["E6D_B4_justrl_twin"]["all"]),
            ("BroRL\nvs. DeepMath, draw 2", e6["B4_deepmath_twin_brorl_only"]["all"])]; Yb = [3.45, 2.3, 1.15, 0.0]
    for (name, v), y in zip(cmp_, Yb):
        _dot(ax, *v["alien"], y + 0.17, ORANGE, "o"); _dot(ax, *v["reachable"], y - 0.17, BLUE, "s", pm(v["reachable"][0]), side="left")
    ax.set_yticks(Yb); ax.set_yticklabels([n for n, _ in cmp_], fontsize=FSV, linespacing=0.95); ax.tick_params(axis="y", length=0); ax.set_ylim(-0.6, 4.05); ax.set_xlim(-43, 3); ax.set_xticks([-30, -20, -10, 0])
    ax.set_xlabel("Lead over the control on the true answer: wrong-key\nminus matched right-key problems (points)", fontsize=FS, linespacing=0.95); M._clean(ax, "x")

def fig_public_v21():
    """Public checkpoints (one column). (a) uptake of the file's wrong keys by checkpoint; (b) blocked correction. Data as fig_front_v2."""
    e7 = W("e7/e7_results.json")["dose"]; d3 = W("e7/e1style_verified.json"); d2 = W("e1/e1_results_verified.json"); e6 = W("e6out/e6_results.json")
    fig = plt.figure(figsize=(3.25, 4.55)); gs = fig.add_gridspec(2, 1, left=0.33, right=0.975, bottom=0.115, top=0.875, hspace=0.72)
    ax = fig.add_subplot(gs[0]); _pub_a(ax, e7); _head(ax, "a", "Wrong keys are taken up only where the\nstarting model already gives them", -0.50)
    ax = fig.add_subplot(gs[1]); _pub_b(ax, d3, d2, e6); _head(ax, "b", "Where the key is wrong, less of the\ntrue answer is learned", -0.50)
    fig.legend(handles=[Line2D([], [], marker="s", ls="-", lw=1.1, color=BLUE, ms=4.6, mec="white", mew=0.5, label="Reachable: the starting model sometimes gives the key"),
                        Line2D([], [], marker="o", ls="-", lw=1.1, color=ORANGE, ms=4.6, mec="white", mew=0.5, label="Alien: it never does")],
               loc="upper left", bbox_to_anchor=(0.01, 1.0), ncol=1, fontsize=FSV, handlelength=1.6, handletextpad=0.5, labelspacing=0.15, borderaxespad=0.1)
    return fig

def _strip(ax, y, marks, x0=0.0, dx=1.0):
    for n, m in enumerate(marks):
        col, mk = {"t": (AQ, "o"), "w": (VIO, "s"), "o": (GRY, "X")}[m]
        ax.plot([x0 + n * dx], [y], mk, color=col, ms=4.3, mec="white", mew=0.4)

def fig_lead_v21():
    """Figure 1 (one column, top of page 1). (a) One training problem (104906; true answer 136, the teacher's demonstration ends at 160)
    through the pipeline: 16 samples before training, after distillation and after RL on true answers, and the 32 rollouts of its four RL
    visits (seed 1 of the runs with RL on every weight; stored snapshots and paper/res/e5a_summary.json). (b) After RL on true answers:
    range over runs of the share solved, on the 2,124 wrongly demonstrated problems (three seeds) and on the 113 mastered ones (five runs)."""
    import re
    mon = M.j("e5a_summary.json")["monroe_104906"]["s1"]; n160 = int(re.search(r"(\d+) of 32 rollouts 160", mon).group(1)); assert "all reward 0" in mon and "0/16 truth" in mon
    def snap(run, name):   # the example problem's 16 answers in a stored snapshot, as marks: t true (136), w the teacher's (160), o other
        for l in open(os.path.join(ROOT, "res", "runs", run, name)):
            x = json.loads(l)
            if x["idx"] == 104906: return "".join(sorted(("t" if a == "136" else "w" if a == "160" else "o") for a in x["answers"]))[::-1]
    s1 = snap("q15_tQa_dsftQfull_s1", "snap_s1_contested16.jsonl"); s2 = snap("ms_q15_tQa_dsftQfull_s1_fullrl450_s1", "snap_end_contested16.jsonl"); assert "t" not in s1 + s2 and len(s1) == len(s2) == 16
    D = [M.j("e10_inherit_s%d.json" % k) for k in (0, 1, 2)]; S = [M.j(f) for f in ("scar_mech_s0.json", "scar_mech_s1.json", "scar_mech_s2.json", "scar_mech_s1_900.json", "e5a_scar_mech_s0.json", "e5a_scar_mech_s1.json")]
    fig = plt.figure(figsize=(3.25, 3.3))
    def ttl(y, letter, txt): fig.text(0.012, y, letter, fontsize=FS + 1.4, fontweight="bold", color=INK, va="top"); fig.text(0.062, y - 0.002, txt, fontsize=FS, color=INK, va="top", linespacing=1.0)
    ax = fig.add_axes([0.0, 0.5, 1.0, 0.41]); ax.axis("off"); ax.set_xlim(-11.3, 16.7); ax.set_ylim(-1.55, 5.5)
    rows = [(4.8, "Before training", "t" * 16), (3.5, "After imitating one\nwrong demonstration", s1), (0.25, "After RL on the\ntrue answers", s2)]
    for y, lab, marks in rows:
        ax.text(-0.9, y, lab, ha="right", va="center", fontsize=FSV, color=INK, linespacing=0.95); _strip(ax, y, marks)
    ax.text(-0.9, 1.9, "During RL: 4 visits,\n32 rollouts", ha="right", va="center", fontsize=FSV, color=INK, linespacing=0.95)
    _strip(ax, 2.2, "w" * 16); _strip(ax, 1.6, "w" * (n160 - 16) + "o" * (32 - n160))
    ax.text(7.5, 1.02, "no rollout is rewarded", ha="center", va="center", fontsize=FSV, color=INK, style="italic")
    for x, mk, col, txt in ((-10.7, "o", AQ, "true answer: 136"), (-1.9, "s", VIO, "teacher's answer: 160"), (10.9, "X", GRY, "other")):
        ax.plot([x], [-1.0], mk, color=col, ms=4.3, mec="white", mew=0.4); ax.text(x + 0.7, -1.0, txt, fontsize=FSV, va="center", color=INK)
    ttl(0.992, "a", "One problem the student always solved, followed\nthrough imitation and RL on true answers")
    ax = fig.add_axes([0.335, 0.108, 0.635, 0.3]); rng_ = lambda v: (min(v), max(v))
    G = [("Never imitated", INK, "^", [d["after_true_key_rl"]["acc_never_imitated"] for d in D], 6.3), ("Twin", GRY, "o", [d["after_true_key_rl"]["acc_twin"] for d in D], 5.5),
         ("Exposed", VIO, "s", [d["after_true_key_rl"]["acc_exposed"] for d in D], 4.7),
         ("Untrained (no RL)", INK, "^", [S[0]["untrained_redraw_truth_share"]], 2.6), ("Twin", GRY, "o", [x["twin_truth_share"] for x in S], 1.8), ("Exposed", VIO, "s", [x["exposed_truth_share"] for x in S], 1.0)]
    for name, col, mk, v, y in G:
        lo, hi = rng_(v); ax.plot([lo, hi], [y, y], "-", color=col, lw=2.2, solid_capstyle="round"); ax.plot(v, [y] * len(v), mk, color=col, ms=4.0, mec="white", mew=0.4)
        ax.text(lo - 1.6, y, ("%.1f" % lo) if len(v) == 1 else ("%.1f–%.1f" % (lo, hi)), ha="right", va="center", fontsize=FSV, color=INK)
    ax.set_yticks([g[4] for g in G]); ax.set_yticklabels([g[0] for g in G], fontsize=FSV); ax.tick_params(axis="y", length=0); ax.set_ylim(0.3, 7.9); ax.set_xlim(36, 101); ax.set_xticks([50, 75, 100])
    ax.text(36.5, 7.2, "All 2,124 wrongly demonstrated problems", fontsize=FSV, color=INK, style="italic", va="center", ha="left"); ax.text(36.5, 3.5, "The 113 the untrained student always solved", fontsize=FSV, color=INK, style="italic", va="center", ha="left")
    ax.set_xlabel("True answers after RL (%)", fontsize=FS); M._clean(ax, "x"); ttl(0.468, "b", "The rule: after RL the exposed student is still behind")
    return fig

def fig_design_v21():
    """Design schematic (one column): the twin files, the exposed student and its twin, the optional verified stage, and the comparison."""
    from matplotlib.patches import FancyBboxPatch
    fig = plt.figure(figsize=(3.25, 1.6)); ax = fig.add_axes([0.0, 0.0, 1.0, 1.0]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5.07)
    ax.text(0.1, 4.68, "For a wrong label that the random split put in file a:", ha="left", va="center", fontsize=FS, color=INK)
    def box(x, y, w, h, txt, fc="#f4f4f4", ls="-"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.18", fc=fc, ec=INK2, lw=0.6, ls=ls)); ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=FSV, color=INK, linespacing=0.95)
    def arr(x0, y0, x1, y1): ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.7, shrinkA=0, shrinkB=0))
    box(0.15, 2.75, 2.75, 1.3, "File a: the teacher's\nwrong label", "#ece4f8"); box(0.15, 0.95, 2.75, 1.3, "File b: the\ntrue label", "#dff5ef")
    box(3.95, 2.75, 1.75, 1.3, "Exposed\nstudent"); box(3.95, 0.95, 1.75, 1.3, "Twin")
    for y in (3.4, 1.6): arr(3.0, y, 3.85, y); ax.text(3.42, y + 0.27, "train", fontsize=FSV - 0.4, color=INK2, ha="center", va="center"); arr(5.8, y, 6.65, y)
    box(6.75, 0.95, 3.05, 3.1, "Section 6 only:\nthe same RL on\nthe true answers\nof every problem", "#ffffff", ls=(0, (3, 2)))
    ax.text(5.0, 0.36, "Compare the two students on new versions of the problem", ha="center", va="center", fontsize=FSV, color=INK, style="italic")
    return fig

def fig_flag_v21():
    """Flagship figure (full width). (a) E10 slopes (as fig_stage_v2 a). (b) Mastered problems: the exposed copy and its twin against the
    untrained student asked again, every run. (c) Mixed groups per step, three seeds (paper/res/e10_mixed_groups.json). (d) Snapshot bins."""
    D = [M.j("e10_inherit_s%d.json" % k) for k in (0, 1, 2)]; mg = M.j("e10_mixed_groups.json")
    runs = [("LoRA 450, s0", "scar_mech_s0.json"), ("LoRA 450, s1", "scar_mech_s1.json"), ("LoRA 450, s2", "scar_mech_s2.json"), ("LoRA 900, s1", "scar_mech_s1_900.json"), ("Full 450, s0", "e5a_scar_mech_s0.json"), ("Full 450, s1", "e5a_scar_mech_s1.json")]
    fig = plt.figure(figsize=(6.75, 2.5)); gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 1.0, 0.9, 0.9], left=0.068, right=0.992, bottom=0.2, top=0.80, wspace=0.78)
    ax = fig.add_subplot(gs[0]); end = {}
    for key, col, mk in (("acc_twin", GRY, "o"), ("acc_removed", AQ, "D"), ("acc_exposed", VIO, "s")):
        ys = [(d["after_distillation"][key], d["after_true_key_rl"][key]) for d in D if key in d["after_distillation"]]
        for y0, y1 in ys: ax.plot([0, 1], [y0, y1], "-", color=col, lw=1.0, marker=mk, ms=3.6, mec="white", mew=0.4, zorder=3)
        end[key] = (min(y for _, y in ys), max(y for _, y in ys))
    nv = sorted({d["after_true_key_rl"]["acc_never_imitated"] for d in D}); ax.plot([1] * len(nv), nv, "^", color=INK, ms=3.8, mec="white", mew=0.4, zorder=3)
    r_ = lambda lo, hi: ("%.0f" % lo) if round(lo) == round(hi) else ("%.0f–%.0f" % (lo, hi))
    ax.text(-0.22, 84.0, "Never imitated " + r_(nv[0], nv[-1]), fontsize=FSV, color=INK, va="center", ha="left")
    for txt, y in (("Twin " + r_(*end["acc_twin"]), 71.5), ("Removed " + r_(*end["acc_removed"]), 62.5), ("Exposed " + r_(*end["acc_exposed"]), 53.0)):
        ax.text(1.08, y, txt, fontsize=FSV, color=INK, va="center", ha="left")
    ax.set_xlim(-0.3, 2.75); ax.set_xticks([0, 1]); ax.set_xticklabels(["After\nimitation", "After\nRL"], fontsize=FSV, linespacing=0.95); ax.tick_params(axis="x", length=0)
    ax.set_ylim(8, 88); ax.set_yticks([20, 40, 60, 80]); ax.set_ylabel("Problems solved (%)", fontsize=FS); M._clean(ax); _head(ax, "a", "Wrongly demonstrated\nproblems (2,124)", -0.36)
    ax = fig.add_subplot(gs[1]); ax.axvline(0, color=INK2, lw=0.6, zorder=1); Y = [5, 4, 3, 2, 1, 0]
    for (name, f), y in zip(runs, Y):
        d = M.j(f); e = d["S1p_exposed_minus_redraw"]; t = d["twin_minus_redraw"]
        _dot(ax, t[0], t[1][0], t[1][1], y + 0.17, GRY, "o"); _dot(ax, e[0], e[1][0], e[1][1], y - 0.17, VIO, "s", pm(e[0]), side="left")
    ax.set_yticks(Y); ax.set_yticklabels([n for n, _ in runs], fontsize=FSV); ax.tick_params(axis="y", length=0); ax.set_ylim(-0.6, 5.6); ax.set_xlim(-27, 2.5); ax.set_xticks([-20, -10, 0])
    ax.set_xlabel("True answers after RL, minus the\nuntrained student (points)", fontsize=FS, linespacing=0.95); M._clean(ax, "x"); _head(ax, "b", "Mastered problems (113):\nexposed \u25a0 and twin \u25cf", -0.42)
    ax = fig.add_subplot(gs[2]); xs = [5 + 10 * n for n in range(45)]
    for s_ in ("0", "1", "2"): ax.plot(xs, mg["curve"][s_], "-", color=INK2, lw=0.9)
    ax.set_xlim(0, 455); ax.set_xticks([0, 150, 300, 450]); ax.set_ylim(0, 48); ax.set_yticks([0, 16, 32, 48]); ax.set_xlabel("RL step", fontsize=FS); ax.set_ylabel("Mixed groups (of 64)", fontsize=FS); M._clean(ax)
    _head(ax, "c", "RL goes quiet: fewer\ngroups carry a gradient", -0.40)
    ax = fig.add_subplot(gs[3]); bins = ["0", "1-3", "4-7", "8-16"]; X = range(4)
    V = [[d["stage_boundary"]["exposed"]["end_truth_share_by_stage1_count"][b][0] for d in D] for b in bins]
    ax.bar(list(X), [sum(v) / len(v) for v in V], width=0.62, color=VIO, zorder=2)
    for x, v in zip(X, V): ax.plot([x - 0.14, x, x + 0.14], v, "o", color="white", ms=2.8, mec=INK, mew=0.6, zorder=3)
    MB = [[M.j(f)["stage1_%s" % k]["end_truth_share"] for _, f in runs] for k in ("0-0of16", "1-3of16", "4-7of16", "8-16of16")]   # the 113 mastered problems, five runs
    for x, v in zip(X, MB): ax.plot([x + 0.36] * 2, [min(v), max(v)], "-", color=INK, lw=0.8, zorder=3); ax.plot([x + 0.36] * len(v), v, "D", color=AQ, ms=2.9, mec="white", mew=0.3, zorder=4)
    ax.plot([-0.42], [94], "D", color=AQ, ms=2.9, mec="white", mew=0.3); ax.text(-0.27, 94, "mastered (113)", fontsize=FSV - 0.6, color=INK, va="center")
    ax.set_xticks(list(X)); ax.set_xticklabels([b.replace("-", "–") for b in bins], fontsize=FSV); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.6, 3.75)
    ax.set_xlabel("Right in 16 samples\nafter imitation", fontsize=FS, linespacing=0.95); ax.set_ylim(0, 100); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_ylabel("Right after RL (% of 16)", fontsize=FS); M._clean(ax)
    _head(ax, "d", "A snapshot before RL\nlocates the deficit", -0.42)
    return fig

def fig_weight_v22():
    """Figure 2 (one column). (a) The weights of Proposition 1 at k = 8 (as make_figs.fig_weight a). (b) Part (c) tested with nothing
    fitted: share of a file's wrong labels that one round of rejection sampling reaches, predicted from the untrained student's 16 tries
    against measured, 24 runs (four students; four teacher files, filled, and two files of synthetic wrong values, open)."""
    import math
    P = M.j("prop1.json"); d = M.j("gsm_train.json")["hearing_pred"]; assert len(d) == 24
    fig = plt.figure(figsize=(3.25, 1.95)); ax = fig.add_axes([0.115, 0.215, 0.36, 0.60]); bx = fig.add_axes([0.63, 0.215, 0.355, 0.60])
    series = (("supervised", INK, "Imitation"), ("rejection", AQ, "Rejection sampling"), ("standardised_sample", VIO, "RL")); pp = P["curves"]["p"]
    for ck, col, lab in series: ax.plot([math.sqrt(x) for x in pp], P["curves"][ck], color=col, lw=1.3, solid_capstyle="round")
    ax.text(0.52, 0.90, "Imitation", fontsize=FSV, color=INK, ha="left", va="center"); ax.text(0.455, 0.47, "Rejection\nsampling", fontsize=FSV, color=INK, ha="center", va="center", linespacing=0.95)
    ax.text(0.73, 0.2, "RL", fontsize=FSV, color=INK, ha="center", va="center")
    fx = lambda t: math.sqrt(t / 16.0); ax.set_xlim(-0.04, 1.03); ax.set_xticks([fx(t) for t in (0, 1, 2, 4, 8, 16)]); ax.set_xticklabels(["0", "1", "2", "4", "8", "16"])
    ax.set_ylim(0, 1.04); ax.set_yticks([0, 0.5, 1]); ax.set_ylabel("Weight of one update, $w(p)$", fontsize=FS, labelpad=2); ax.set_xlabel("Tries, of 16, that give the label", fontsize=FS, labelpad=2)
    STU = [("q15", "#6aabf1", "o"), ("q3", BLUE, "o"), ("q7", "#0f4a96", "o"), ("phi", ORANGE, "D")]
    bx.plot([0, 35], [0, 35], color=GRY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for st, col, mk in STU:
        nat = [(100 * v["predicted"], 100 * v["measured"]) for k, v in d.items() if k.startswith(st + "_t")]; pla = [(100 * v["predicted"], 100 * v["measured"]) for k, v in d.items() if k.startswith(st + "_p")]
        assert len(nat) == 4 and len(pla) == 2
        bx.scatter([a_ for a_, b_ in nat], [b_ for a_, b_ in nat], s=13, marker=mk, color=col, edgecolor="white", linewidth=0.4, zorder=3)
        bx.scatter([a_ for a_, b_ in pla], [b_ for a_, b_ in pla], s=11, marker=mk, facecolor="white", edgecolor=col, linewidth=0.7, zorder=3)
    for (x, y, ha), nm in zip(((18.0, 30.5, "right"), (16.6, 10.3, "left"), (9.6, 4.4, "left"), (9.0, 17.0, "right")), ("Qwen2.5-1.5B", "Qwen2.5-3B", "Qwen2.5-7B", "Phi-4-mini")): bx.text(x, y, nm, fontsize=FSV - 0.8, color=INK, ha=ha, va="center")
    bx.text(26.5, 23.0, "y = x", fontsize=FSV - 0.8, color=INK2, ha="left", va="top")
    bx.set_xlim(-0.8, 35); bx.set_ylim(-0.8, 35); bx.set_xticks([0, 10, 20, 30]); bx.set_yticks([0, 10, 20, 30]); bx.set_xlabel("Predicted from 16 tries (%)", fontsize=FS, labelpad=2); bx.set_ylabel("Reached in one round (%)", fontsize=FS, labelpad=2)
    for a_ in (ax, bx): a_.grid(color=GRID, lw=0.5); a_.set_axisbelow(True); a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False); a_.tick_params(labelsize=FSV, pad=1.5)
    for x, letter, txt in ((0.005, "a", "One weight, three shapes"), (0.52, "b", "Sixteen tries predict one round")): fig.text(x, 0.985, letter, fontsize=FS + 1.4, fontweight="bold", color=INK, va="top"); fig.text(x + 0.045, 0.98, txt, fontsize=FS, color=INK, va="top")
    return fig

def fig_front_v22():
    """Figure 4 (one column): transfer to new problems for distillation, one round of rejection sampling and RL (high rate, 150 steps),
    reachable and alien mistakes side by side (make_figs.fig_front without the control that imitates another model's solutions)."""
    from matplotlib.patches import Patch
    d = M.j("gsm_main.json")["learners"]; K = ["dsft", "rs1", "rl_strong_150_4seed"]; X = [0, 1.75, 3.05]; NM = ["Distillation", "Rejection\nsampling", "RL"]
    fig, ax = plt.subplots(figsize=(3.25, 2.3), layout="constrained"); ax.axhline(0, color=INK2, lw=0.6)
    for x, k in zip(X, K):
        for off, g, col in ((-0.2, "shared", BLUE), (0.2, "alien", ORANGE)):
            v = d[k][g]["difference"]; y = 100 * v["d"]; lo, hi = 100 * v["ci"][0], 100 * v["ci"][1]
            ax.bar(x + off, y, width=0.36, color=col); ax.plot([x + off, x + off], [lo, hi], color=INK, lw=0.7)
            ax.text(x + off, (hi if y >= 0 else lo) + (0.5 if y >= 0 else -0.5), M._pm(y), ha="center", va="bottom" if y >= 0 else "top", fontsize=FSV, color=INK)
    ax.axvline(0.875, color=GRID, lw=0.8)
    for xc, lab in ((0.0, "Imitation"), (2.4, "Selection")): ax.text(xc, 12.7, lab, ha="center", va="bottom", fontsize=FS + 0.4, color=INK, style="italic")
    ax.set_xticks(X); ax.set_xticklabels(NM, fontsize=FSV, linespacing=0.95); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.75, 3.8); ax.set_ylim(-3.2, 13.9); ax.set_yticks([0, 4, 8, 12]); ax.set_ylabel("Transfer to new problems (points)", fontsize=FS); M._clean(ax)
    fig.legend(handles=[Patch(color=BLUE, label="Reachable: the untrained student already makes the mistake"), Patch(color=ORANGE, label="Alien: it never does (0 of 16 tries)")],
               loc="outside upper left", ncol=1, fontsize=FSV, handlelength=1.0, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.1)
    return fig

if __name__ == "__main__":
    fig = fig_front_v2(); M.save(fig, "fig_front_v2.pdf", 6.75); print("fig_front_v2.pdf")
    fig = fig_stage_v2(); M.save(fig, "fig_stage_v2.pdf", 3.25); print("fig_stage_v2.pdf")
    for fn, name, w in ((fig_lead_v21, "fig_lead_v21.pdf", 3.25), (fig_design_v21, "fig_design_v21.pdf", 3.25), (fig_flag_v21, "fig_flag_v21.pdf", 6.75), (fig_public_v21, "fig_public_v21.pdf", 3.25), (fig_weight_v22, "fig_weight_v22.pdf", 3.25), (fig_front_v22, "fig_front_v22.pdf", 3.25)):
        fig = fn(); M.save(fig, name, w); print(name)
