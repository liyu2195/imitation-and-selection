# Figures for "Same Labels, Opposite Lessons" (Claude for Liang Yue, 5 Dec 2026). Reads paper/res/*.json; writes paper/figs/*.pdf.
# Palette: categorical slots 1-3 of the dataviz reference palette (validated: CVD separation and normal-vision floor pass; contrast
# warning relieved by legends, direct labels and marker shapes). One axis per panel; text in neutral inks.
import json, os
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "res"); FIG = os.path.join(HERE, "figs")
BLUE, ORANGE, AQUA, GRAY, INK, INK2, GRID = "#257de0", "#f47230", "#00b894", "#8a8a8a", "#1f1f1f", "#5c5c5c", "#e6e6e6"
VIOLET = "#8f5bd6"   # fourth categorical slot (validated with the three above); blue and orange are kept for reachable and alien
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.6, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
                     "pdf.fonttype": 42})

def j(f): return json.load(open(os.path.join(RES, f)))

# One learner order and one name per learner, used by every figure. Text learners first, then the learners that train on the student's samples.
ORDER = [("dsft", "Distillation (teacher CoT)"), ("sft", "SFT (external CoT)"), ("rs1", "Rejection sampling, 1 round"), ("rs3", "Rejection sampling, 3 rounds"),
         ("rl_default_150", "RL, low rate, 150 steps"), ("rl_strong_150_4seed", "RL, high rate, 150 steps"), ("rl_strong_450_s1", "RL, high rate, 450 steps")]
ROW_Y = [6.35, 5.35, 4, 3, 2, 1, 0]          # a gap after the two text learners
FS, FSV = 7.6, 7.0                           # label and value type sizes in points; figures are saved at their printed size

def save(fig, name, width):
    """Save at the printed size (no tight cropping), so type sizes on paper are the sizes set here."""
    assert abs(fig.get_size_inches()[0] - width) < 1e-6, (name, fig.get_size_inches())
    fig.savefig(os.path.join(FIG, name)); plt.close(fig)

def fig1():
    """Appendix figure (inheritance and correction): where each student ends against the untrained student, by learner. One line per mistake type joins the student whose file
    carried the truth (open marker: correction) to the student whose file carried the wrong label (filled: inheritance); its length is the transfer."""
    from matplotlib.lines import Line2D
    d = j("gsm_main.json")["learners"]
    fig, ax = plt.subplots(figsize=(3.25, 1.98), layout="constrained")
    ax.axvline(0, color=INK2, lw=0.6, zorder=0)
    for y, (k, _) in zip(ROW_Y, ORDER):
        for off, g, col in ((0.2, "shared", BLUE), (-0.2, "alien", ORANGE)):
            inh, cor = d[k][g]["inheritance"], d[k][g]["correction"]
            ax.plot([100 * cor["d"], 100 * inh["d"]], [y + off, y + off], color=col, lw=1.5, solid_capstyle="round", zorder=2)
            for v, filled in ((cor, False), (inh, True)):
                lo, hi = 100 * v["ci"][0], 100 * v["ci"][1]; assert -19 < lo and hi < 34, (k, g, lo, hi)
                ax.plot([lo, hi], [y + off, y + off], color=INK2, lw=0.5, zorder=1)
                ax.plot([100 * v["d"]], [y + off], "o", ms=3.9, mfc=col if filled else "white", mec=col, mew=0.9, zorder=3)
    ax.set_yticks(ROW_Y); ax.set_yticklabels([n for _, n in ORDER], fontsize=FS); ax.set_ylim(-0.6, 6.95)
    ax.set_xlim(-19, 34); ax.set_xticks([-10, 0, 10, 20, 30]); ax.tick_params(axis="x", labelsize=FS, pad=1.5); ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.supxlabel("Teacher's wrong answer on new problems:\nchange from the untrained student (points)", fontsize=FS)
    hs = [Line2D([], [], marker="o", ls="", ms=3.9, mfc=INK2, mec=INK2, label="file carried the wrong label"), Line2D([], [], marker="o", ls="", ms=3.9, mfc="white", mec=INK2, label="file carried the truth"),
          Line2D([], [], color=BLUE, lw=1.5, label="reachable mistakes"), Line2D([], [], color=ORANGE, lw=1.5, label="alien mistakes")]
    fig.legend(handles=hs, loc="outside upper center", ncol=2, fontsize=FSV, handlelength=1.3, handletextpad=0.5, columnspacing=1.2, borderaxespad=0.1)
    save(fig, "fig1_halves.pdf", 3.25)


def fig_tasks():
    """Appendix figure, three tasks: transfer of ALIEN wrong labels to new problems under distillation, one round of rejection sampling, and strong RL
    (150 steps, the step count run on all three tasks) split by whether a training rollout of the exposed student gave the label."""
    from matplotlib.lines import Line2D
    G = j("gsm_main.json")["learners"]; GA = j("gsm_awaken.json")["rl_strong_150_s1"]; M = j("m2_full.json")["learners"]; MA = j("m2_awaken.json")["rl_strong_150_s1"]
    CA = j("code_cells_phaseA.json")["learners"]; CR = j("code_reward.json")["learners"]["rl_exact"]
    groups = [("Distillation", True, [G["dsft"]["alien"]["difference"], M["dsft"]["alien"]["difference"], CA["dsft"]["23|sib|exact"]]),
              ("Rejection sampling,\n1 round", False, [G["rs1"]["alien"]["difference"], M["rs1"]["alien"]["difference"], CA["rs1"]["23|sib|exact"]]),
              ("RL, high rate, 150 steps:\nunsampled", False, [GA["never"], MA["never"], CR["23n|sib|exact"]]),
              ("RL, high rate, 150 steps:\nsampled", True, [GA["woken"], MA["woken"], CR["23s|sib|exact"]])]
    fig, ax = plt.subplots(figsize=(3.25, 1.9), layout="constrained")
    ax.axvline(0, color=INK2, lw=0.6, zorder=0); yt = []
    for gi, (name, filled, cells) in enumerate(groups):
        y0 = -gi * 1.0; yt.append(y0)
        for ti, (v, mk) in enumerate(zip(cells, ("o", "s", "^"))):
            y = y0 + 0.27 - 0.27 * ti; x = 100 * v["d"]; lo, hi = 100 * v["ci"][0], 100 * v["ci"][1]
            ax.plot([lo, hi], [y, y], color=ORANGE, lw=0.9, zorder=1)
            ax.plot([x], [y], mk, ms=4.0, mfc=ORANGE if filled else "white", mec=ORANGE, mew=0.9, zorder=3)
            ax.text(max(hi, x + 1.3) + 0.9, y - 0.01, (f"−{abs(x):.1f}" if x < 0 else f"+{x:.1f}"), va="center", ha="left", fontsize=FSV, color=INK2)
    ax.axhline(-0.5, color=GRID, lw=0.7)
    ax.set_yticks(yt); ax.set_yticklabels([g[0] for g in groups], fontsize=FS); ax.set_ylim(-3.5, 0.5); ax.tick_params(axis="y", length=0)
    ax.set_xlim(-6, 47); ax.set_xticks([0, 10, 20, 30, 40]); ax.tick_params(axis="x", labelsize=FS, pad=1.5)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.supxlabel("Transfer of alien labels to new problems (points)", fontsize=FS)
    hs = [Line2D([], [], marker=mk, ls="", ms=4.0, mfc=INK2, mec=INK2, label=nm) for mk, nm in (("o", "GSM8K"), ("s", "MATH"), ("^", "code"))]
    fig.legend(handles=hs, loc="outside upper center", ncol=3, fontsize=FSV, handletextpad=0.2, columnspacing=1.4, borderaxespad=0.1)
    save(fig, "fig_tasks.pdf", 3.25)

# ---------------------------------------------------------------------------------------------------------------------------------
# draft20 figures (7 Dec 2026): one figure per claim. Four learners in two channels; rounds, steps and learning rate are dose.
NAMES = {"dsft": "Distillation\n(teacher CoT)", "sft": "SFT\n(external CoT)", "rs1": "Rejection\nsampling", "rl_strong_150_4seed": "RL"}
def _pm(x): return f"−{abs(x):.1f}" if x < 0 else f"+{x:.1f}"
def _clean(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=FS, pad=1.5)

def fig_front():
    """Figure 1: transfer to new problems for the four learners, grouped by channel; reachable and alien mistakes side by side.
    Rejection sampling after one round and RL at the high rate after 150 steps (the doses run on every pair); longer training: fig_train."""
    from matplotlib.patches import Patch
    d = j("gsm_main.json")["learners"]; K = ["dsft", "sft", "rs1", "rl_strong_150_4seed"]; X = [0, 1.3, 2.95, 4.25]
    fig, ax = plt.subplots(figsize=(3.25, 2.45), layout="constrained"); ax.axhline(0, color=INK2, lw=0.6)
    for x, k in zip(X, K):
        for off, g, col in ((-0.19, "shared", BLUE), (0.19, "alien", ORANGE)):
            v = d[k][g]["difference"]; y = 100 * v["d"]; lo, hi = 100 * v["ci"][0], 100 * v["ci"][1]
            ax.bar(x + off, y, width=0.34, color=col); ax.plot([x + off, x + off], [lo, hi], color=INK, lw=0.7)
            if (k, g) in (("dsft", "shared"), ("dsft", "alien"), ("rs1", "shared"), ("rs1", "alien"), ("rl_strong_150_4seed", "shared"), ("rl_strong_150_4seed", "alien")):
                ax.text(x + off, (hi if y >= 0 else lo) + (0.5 if y >= 0 else -0.5), _pm(y), ha="center", va="bottom" if y >= 0 else "top", fontsize=FSV, color=INK)
    ax.axvline(2.125, color=GRID, lw=0.8)
    for xc, lab in ((0.65, "Imitation"), (3.6, "Selection")):
        ax.text(xc, 12.7, lab, ha="center", va="bottom", fontsize=FS + 0.4, color=INK, style="italic")
    ax.set_xticks(X); ax.set_xticklabels([NAMES[k] for k in K], fontsize=FSV, linespacing=0.95); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.7, 4.95); ax.set_ylim(-3.2, 13.9); ax.set_yticks([0, 4, 8, 12]); ax.set_ylabel("Transfer to new problems (points)", fontsize=FS); _clean(ax)
    fig.legend(handles=[Patch(color=BLUE, label="Reachable: the untrained student already makes the mistake"), Patch(color=ORANGE, label="Alien: it never does (0 of 16 tries)")],
               loc="outside upper left", ncol=1, fontsize=FSV, handlelength=1.0, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.1)
    save(fig, "fig_front.pdf", 3.25)

def fig_slope():
    """Figure 4: what a mostly-true file does to a reachable mistake, and what one wrong label withholds. Each fan starts at the untrained student
    and ends at the trained students whose file carried the problem's true label, left the problem out, or carried its wrong label: change in the
    teacher's wrong answer on new versions of the problem (code/paper_dropped.py)."""
    Dr = j("gsm_dropped.json")["learners"]
    K = [(k, nm) for k, nm in (("rs1", "Rej. sampling\n1 round"), ("rs3", "Rej. sampling\n3 rounds"), ("grpo2_lr1e-4b0steps450", "RL, high rate\n450 steps")) if k in Dr]
    fig, ax = plt.subplots(figsize=(3.25, 1.95), layout="constrained"); ax.axhline(0, color=INK2, lw=0.6, ls=(0, (1, 1.5)))
    ARMS = (("wrong_minus_untrained", "wrong label", BLUE, "o", BLUE), ("absent_minus_untrained", "removed", GRAY, "s", GRAY), ("true_minus_untrained", "true label", BLUE, "o", "white"))
    step, w = 1.75, 1.0
    for i, (k, nm) in enumerate(K):
        c = Dr[k]["reachable"]; x0 = i * step
        for jx, (arm, lab, col, mk, mfc) in enumerate(ARMS):
            v = c[arm]; y = 100 * v["d"]; lo, hi = 100 * v["ci"][0], 100 * v["ci"][1]; x1 = x0 + w + 0.09 * (jx - 1)
            ax.plot([x0, x1], [0, y], color=col, lw=1.1 if mk == "o" else 0.9, ls="-" if mfc != "white" else (0, (3, 1.5)), zorder=2)
            ax.plot([x1, x1], [lo, hi], color=INK, lw=0.6, zorder=2); ax.plot([x1], [y], marker=mk, ms=3.8, mfc=mfc, mec=col, mew=0.9, ls="none", zorder=3)
            if i == len(K) - 1: ax.text(x1 + 0.16, y, lab, ha="left", va="center", fontsize=FSV, color=INK)
            assert -31 < lo and hi < 12, (k, arm, lo, hi)
        ax.plot([x0], [0], marker="o", ms=3.4, mfc=INK2, mec=INK2, ls="none", zorder=3)
    ax.text(-0.12, 1.6, "untrained", ha="left", va="bottom", fontsize=FSV, color=INK2)
    ax.set_xticks([i * step + w / 2 for i in range(len(K))]); ax.set_xticklabels([nm for _, nm in K], fontsize=FS, linespacing=0.95); ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.35, (len(K) - 1) * step + w + 1.2); ax.set_ylim(-31, 12); ax.set_yticks([-30, -20, -10, 0, 10])
    ax.set_ylabel("Change in the teacher's mistake\non new problems (points)", fontsize=FS); _clean(ax)
    save(fig, "fig_slope.pdf", 3.25)

def fig_train():
    """Figure 5: (a) transfer along RL training at the high rate, reachable (solid) and alien (dashed) mistakes, with the low-rate run as crosses;
    (b) test accuracy of the same runs; (c) alien labels split by whether a sample of the exposed student gave the label during training."""
    from matplotlib.lines import Line2D
    c = j("gsm_curves.json"); t = j("gsm_test.json")["untrained"]; A = j("gsm_awaken.json")
    fig = plt.figure(figsize=(3.25, 2.95), layout="constrained"); gs = fig.add_gridspec(2, 2, height_ratios=[1.55, 1], width_ratios=[1.25, 1])
    ax = fig.add_subplot(gs[0, :]); ax.axhline(0, color=INK2, lw=0.6)
    series = [("q15_tQ_runA", "Qwen2.5-1.5B, seed 1", "o"), ("q15_tQ_runB", "Qwen2.5-1.5B, seed 2", "s"), ("q3_tQ_runA", "Qwen2.5-3B", "^")]
    for k, lab, mk in series:
        P = c[k]["points"]; xs = [p["step"] for p in P]
        for g, col, ls, mfc, lw in (("shared", BLUE, "-", BLUE, 1.2), ("alien", ORANGE, (0, (2, 1.5)), "white", 0.9)):
            ax.fill_between(xs, [100 * p[g]["ci"][0] for p in P], [100 * p[g]["ci"][1] for p in P], color=col, alpha=0.10, lw=0)
            ax.plot(xs, [100 * p[g]["d"] for p in P], color=col, lw=lw, ls=ls, marker=mk, ms=3.4, mfc=mfc, mec=col, mew=0.8)
    P = c["q15_tQ_common"]["points"]
    ax.plot([p["step"] for p in P], [100 * p["shared"]["d"] for p in P], ls="none", marker="x", ms=4.5, mec=INK, mew=1.0, zorder=5)
    ax.annotate("low rate", (P[-1]["step"], 100 * P[-1]["shared"]["d"]), xytext=(5, -8), textcoords="offset points", fontsize=FSV, color=INK, ha="left", va="center")
    ax.set_ylabel("Points", fontsize=FS); ax.set_ylim(-8, 32); ax.set_yticks([0, 10, 20, 30]); ax.set_xticks([150, 300, 450, 600, 750, 900]); ax.set_xlim(60, 930)
    ax.set_title("(a) Transfer to new problems", fontsize=FS, pad=2, loc="left"); _clean(ax)
    hs = [Line2D([], [], color=BLUE, lw=1.2, label="reachable"), Line2D([], [], color=ORANGE, lw=0.9, ls=(0, (2, 1.5)), label="alien")] + \
         [Line2D([], [], marker=mk, ls="", ms=3.4, mfc=INK2, mec=INK2, label=lab) for _, lab, mk in series]
    fig.legend(handles=hs, loc="outside upper center", ncol=3, fontsize=FSV, handlelength=1.5, handletextpad=0.4, columnspacing=0.9, borderaxespad=0.1, labelspacing=0.2)
    ax = fig.add_subplot(gs[1, 0]); ax.axhline(0, color=INK2, lw=0.6); base = {"q15": t["q15"][0], "q3": t["q3"][0]}
    for k, lab, mk in series:
        P = [p for p in c[k]["points"] if "test" in p]; st = c[k]["student"]
        ax.plot([p["step"] for p in P], [100 * (p["test"] - base[st]) for p in P], color=INK2, lw=1.0, marker=mk, ms=3.4, mfc=INK2, mec=INK2)
    ax.set_xlabel("RL steps (high rate)", fontsize=FS); ax.set_xticks([150, 450, 900]); ax.set_xlim(60, 930); ax.set_ylim(-1, 5); ax.set_yticks([0, 2, 4])
    ax.set_title("(b) Test accuracy gain", fontsize=FS, pad=2, loc="left"); _clean(ax)
    ax = fig.add_subplot(gs[1, 1]); ax.axhline(0, color=INK2, lw=0.6)
    G = [("rs3", "RS\n3 rounds"), ("rl_strong_450_s1", "RL\n450 steps")]
    for x, (k, nm) in enumerate(G):
        for off, arm, mfc in ((-0.16, "woken", ORANGE), (0.16, "never", "white")):
            v = A[k][arm]; y = 100 * v["d"]; ax.plot([x + off, x + off], [100 * v["ci"][0], 100 * v["ci"][1]], color=INK, lw=0.6)
            ax.plot([x + off], [y], marker="o", ms=4.2, mfc=mfc, mec=ORANGE, mew=1.0, ls="none", zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels([nm for _, nm in G], fontsize=FSV, linespacing=0.95); ax.set_xlim(-0.55, 1.55); ax.tick_params(axis="x", length=0)
    ax.set_ylim(-8, 25); ax.set_yticks([0, 10, 20]); ax.set_title("(c) Alien labels", fontsize=FS, pad=2, loc="left"); _clean(ax)
    ax.text(-0.16, 100 * A["rs3"]["woken"]["ci"][1] + 1.0, "sampled", ha="center", va="bottom", fontsize=FSV, color=INK)
    ax.text(0.16, -2.2, "unsampled", ha="center", va="top", fontsize=FSV, color=INK)
    save(fig, "fig_train.pdf", 3.25)

def fig_domains():
    """Figure 7: (a) MATH, transfer by learner and dose for reachable and alien mistakes; (b) code, alien labels after 150 RL steps, on their own
    training row and on new functions, split by whether a training rollout gave the label."""
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    M = j("m2_full.json")["learners"]; R = j("code_reward.json")["learners"]["rl_exact"]
    fig, axs = plt.subplots(1, 2, figsize=(3.25, 2.25), layout="constrained", gridspec_kw=dict(width_ratios=[1.75, 1]))
    ax = axs[0]; ax.axhline(0, color=INK2, lw=0.6)
    K = [("dsft", "Distill."), ("rs1", "RS\n1"), ("rs3", "RS\n3"), ("rl_strong_150_s1", "RL\n150"), ("rl_strong_450_s1", "RL\n450")]
    for x, (k, nm) in enumerate(K):
        for off, g, col in ((-0.19, "shared", BLUE), (0.19, "alien", ORANGE)):
            v = M[k][g]["difference"]; y = 100 * v["d"]; ax.bar(x + off, y, width=0.34, color=col); ax.plot([x + off, x + off], [100 * v["ci"][0], 100 * v["ci"][1]], color=INK, lw=0.6)
    ax.set_xticks(range(len(K))); ax.set_xticklabels([nm for _, nm in K], fontsize=FSV, linespacing=0.95); ax.tick_params(axis="x", length=0); ax.set_xlim(-0.6, len(K) - 0.4)
    ax.set_ylabel("Transfer (points)", fontsize=FS); ax.set_title("(a) MATH", fontsize=FS, pad=3, loc="left"); _clean(ax)
    ax.legend(handles=[Patch(color=BLUE, label="Reachable"), Patch(color=ORANGE, label="Alien")], loc="upper left", fontsize=FSV, handlelength=1.0, handletextpad=0.4, labelspacing=0.2, borderaxespad=0.2)
    ax = axs[1]; ax.axhline(0, color=INK2, lw=0.6)
    for x, (loc, nm) in enumerate((("row", "own\nproblem"), ("sib", "new\nfunctions"))):
        for off, s_, mfc in ((-0.16, "23s", ORANGE), (0.16, "23n", "white")):
            v = R[f"{s_}|{loc}|exact"]; y = 100 * v["d"]; ax.plot([x + off, x + off], [100 * v["ci"][0], 100 * v["ci"][1]], color=INK, lw=0.6)
            ax.plot([x + off], [y], marker="o", ms=4.2, mfc=mfc, mec=ORANGE, mew=1.0, ls="none", zorder=3)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["own\nproblem", "new\nfunctions"], fontsize=FSV, linespacing=0.95); ax.set_xlim(-0.55, 1.55); ax.tick_params(axis="x", length=0)
    ax.set_title("(b) Code, alien", fontsize=FS, pad=3, loc="left"); ax.set_ylim(-8, 42); ax.set_yticks([0, 20, 40]); _clean(ax)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=4.2, mfc=ORANGE, mec=ORANGE, label="sampled"), Line2D([], [], marker="o", ls="", ms=4.2, mfc="white", mec=ORANGE, mew=1.0, label="unsampled")],
              loc="center", bbox_to_anchor=(0.5, 0.335), fontsize=FSV, handletextpad=0.1, labelspacing=0.15, borderaxespad=0.1)
    save(fig, "fig_domains.pdf", 3.25)


def fig_weight():
    """Figure 3. (a) The weights of Proposition 1 at k = 8. (b) Raw mean, by bin of untrained tries, of exposed minus unexposed on the wrong
    label's own training row. Learners have their own colours here (blue and orange mean reachable and alien elsewhere)."""
    import math
    P = j("prop1.json"); B = j("gsm_checks.json")["bins"]; fx = lambda t: math.sqrt(t / 16.0)   # square-root scale in tries of 16
    fig, axs = plt.subplots(1, 2, figsize=(3.25, 2.4), layout="constrained")
    series = (("supervised", "dsft", INK, "s", "Distillation"), ("rejection", "rs1", AQUA, "o", "Rejection sampling"), ("standardised_sample", "rl_strong_150_4seed", VIOLET, "^", "RL"))
    ax, bx = axs; pp = P["curves"]["p"]; hs = []
    for (ck, bk, col, mk, lab), dx in zip(series, (-0.024, 0.0, 0.024)):
        ax.plot([math.sqrt(x) for x in pp], P["curves"][ck], color=col, lw=1.3, solid_capstyle="round")
        raw = B[bk]["rows"]["raw"]; xs = [fx(v["tries"]) + dx for v in raw.values()]; ys = [100 * v["d"] for v in raw.values()]
        bx.plot(xs, ys, color=col, lw=1.0, zorder=2)
        for x, v in zip(xs, raw.values()): bx.plot([x, x], [100 * v["ci"][0], 100 * v["ci"][1]], color=col, lw=0.7, zorder=2)
        hs.append(bx.plot(xs, ys, mk, color=col, ms=3.4, mec="white", mew=0.5, zorder=3, label=lab)[0])
    ax.set_ylim(0, 1.04); ax.set_yticks([0, 0.5, 1]); ax.set_ylabel("Weight of one update, $w(p)$", fontsize=FSV, labelpad=2); bx.set_yticks([0, 5, 10, 15, 20])
    ax.set_title("(a) Theory", fontsize=FS, color=INK, pad=3); bx.set_title("(b) Measured after training", fontsize=FS, color=INK, pad=3)
    bx.axhline(0, color=INK2, lw=0.6, zorder=1); bx.set_ylabel("Effect of a wrong label\non its own problem (points)", fontsize=FSV, labelpad=2)
    for a in axs:
        a.set_xlim(-0.05, 1.03); a.set_xticks([fx(t) for t in (0, 1, 2, 4, 8, 16)]); a.set_xticklabels(["0", "1", "2", "4", "8", "16"])
        a.grid(color=GRID, lw=0.5); a.set_axisbelow(True); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False); a.tick_params(labelsize=FSV, pad=1.5)
    fig.supxlabel("Untrained student's tries, of 16, that give the label ($p$ = tries / 16)", fontsize=FSV)
    fig.legend(handles=hs, loc="outside upper center", ncol=3, fontsize=5.9, handletextpad=0.2, columnspacing=0.8, borderaxespad=0.1)
    save(fig, "fig_weight.pdf", 3.25)

def figure2_example():
    """Read the seed-3 example from the release records, or its bundled extract on a source-only checkout."""
    with (Path(HERE) / "specs" / "figure2_example.json").open() as stream:
        case = json.load(stream)
    root = Path(HERE).parent
    files = {key: root / name for key, name in case["sources"].items()}
    data_roots = {root / Path(name).parts[0] for name in case["sources"].values()}
    if not any(path.is_dir() for path in data_roots):
        return case["values"]

    def row(source, item_id):
        with files[source].open() as stream:
            for item in map(json.loads, stream):
                if item["idx"] == item_id:
                    return item
        raise ValueError(f"{item_id} missing in {files[source]}")

    def sets(question):
        match = re.search(r"(\d+) sets of earrings", question)
        if match is None:
            raise ValueError(f"Unrecognized Figure 2 problem: {question}")
        return int(match.group(1))

    parent = case["parent_id"]
    sibling = case["sibling_id"]
    file_a = row("file_a", parent)
    file_b = row("file_b", parent)
    untrained = row("untrained", parent)["answers"]
    heldout = row("sibling", sibling)
    if heldout["parent"] != parent or heldout["t"]["tQ"]["parent"] != "A":
        raise ValueError("Figure 2 sibling no longer belongs to the exposed parent in file a")
    values = {
        "parent_sets": sets(file_a["question"]),
        "parent_teacher": file_a["label"],
        "parent_gold": file_a["gold"],
        "file_b_label": file_b["label"],
        "untrained_hits": untrained.count(file_a["label"]),
        "untrained_tries": len(untrained),
        "sibling_sets": sets(heldout["question"]),
        "sibling_teacher": heldout["t"]["tQ"]["ans"],
        "sibling_gold": heldout["gold"],
        "trained_a": row("trained_a", sibling)["answers"][0],
        "trained_b": row("trained_b", sibling)["answers"][0],
    }
    if values != case["values"]:
        changed = ", ".join(key for key in values if values[key] != case["values"].get(key))
        raise ValueError(f"Figure 2 source records disagree with the published example: {changed}")
    return values

def fig_banner():
    """Figure 2, the page-2 banner. Left: the crossover on one parent (Rebecca's earrings). Right: one round of rejection sampling admits the share of a file's
    wrong labels predicted from 16 untrained tries, no fitted parameter, 24 runs."""
    from matplotlib.patches import FancyBboxPatch, Rectangle
    case = figure2_example()
    W, H = 6.75, 1.95
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 4.30 / W, 1]); ax.set_xlim(0, 4.30); ax.set_ylim(0, H); ax.axis("off")
    BOX, EDGE = "#f6f6f6", "#c9c9c9"
    def box(x0, y0, w, h):
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=BOX, ec=EDGE, lw=0.6))
    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.7, mutation_scale=7, shrinkA=0, shrinkB=0))
    def t(x, y, s, **k):
        k.setdefault("fontsize", 6.3); k.setdefault("color", INK); k.setdefault("ha", "center"); k.setdefault("va", "center")
        ax.text(x, y, s, **k)
    cols = [(0.03, 0.98), (1.13, 0.92), (2.20, 1.02), (3.37, 0.92)]
    heads = ["1  Teacher's label", "2  Two label files", "3  Reachability", "4  New numbers"]
    for (x0, w), h_ in zip(cols, heads): t(x0 + 0.02, 1.86, h_, ha="left", fontsize=6.6, fontweight="bold")
    TOP, BOT, MID = 1.68, 0.30, 0.99
    # 1: the parent and the teacher's label
    x0, w = cols[0]; box(x0, BOT, w, TOP - BOT); cx = x0 + w / 2
    t(cx, 1.52, "Rebecca's earrings:", fontweight="bold"); t(cx, 1.37, f"gemstones for {case['parent_sets']} sets", color=INK2); t(cx, 1.24, "of earrings", color=INK2)
    t(cx, 0.98, f"Teacher:  {case['parent_teacher']}", fontsize=7.2, fontweight="bold"); t(cx, 0.79, f"Truth:  {case['parent_gold']}", fontsize=7.2)
    t(cx, 0.52, "(forgets that a set", fontsize=5.5, color=INK2); t(cx, 0.41, "is two earrings)", fontsize=5.5, color=INK2)
    # 2: file a carries the wrong label, file b the truth
    x1, w1 = cols[1]; cx1 = x1 + w1 / 2
    for (yb, nm, lab, sub) in ((MID + 0.04, "File $a$", f"{case['parent_teacher']}  (wrong)", "parent exposed"), (BOT, "File $b$", f"{case['file_b_label']}  (true)", "parent unexposed")):
        box(x1, yb, w1, TOP - MID - 0.04 if yb > BOT else MID - BOT - 0.04)
        hh = (TOP - MID - 0.04) if yb > BOT else (MID - BOT - 0.04); yc = yb + hh / 2
        t(cx1, yc + 0.17, nm, fontweight="bold"); t(cx1, yc, lab, fontsize=6.8); t(cx1, yc - 0.17, sub, fontsize=5.6, color=INK2)
    arrow(x0 + w + 0.01, 1.0, x1 - 0.02, 1.33); arrow(x0 + w + 0.01, 0.95, x1 - 0.02, 0.63)
    t(x1 + w1 / 2, 0.16, "wrong rows split at random: half A | half B", fontsize=5.4, color=INK2)
    # 3: 16 untrained tries split parents into reachable and alien
    x2, w2 = cols[2]; box(x2, BOT, w2, TOP - BOT); cx2 = x2 + w2 / 2
    t(cx2, 1.53, "Untrained student,", fontweight="bold"); t(cx2, 1.40, f"{case['untrained_tries']} tries", fontweight="bold")
    def tries(y, k, col):
        s = 0.052; g = 0.0105; x = cx2 - (8 * s + 7 * g) / 2
        for i in range(case["untrained_tries"]):
            r, c = divmod(i, 8)
            ax.add_patch(Rectangle((x + c * (s + g), y - r * (s + g)), s, s, fc=col if i < k else "white", ec=INK2, lw=0.4))
    tries(1.20, case["untrained_hits"], INK); t(cx2, 1.00, f"says {case['parent_teacher']} in {case['untrained_hits']} of {case['untrained_tries']}:", fontsize=5.9); t(cx2, 0.88, "reachable", fontsize=6.4, fontweight="bold")
    tries(0.67, 0, INK); t(cx2, 0.47, "a label it never says:", fontsize=5.9); t(cx2, 0.35, "alien", fontsize=6.4, fontweight="bold")
    arrow(x1 + w1 + 0.01, 1.33, x2 - 0.02, 1.12); arrow(x1 + w1 + 0.01, 0.63, x2 - 0.02, 0.86)
    # 4: train once on each file, test on a sibling with new numbers
    x3, w3 = cols[3]; cx3 = x3 + w3 / 2
    for (yb, nm, ans, sub) in ((MID + 0.04, "Trained on $a$", case["trained_a"], "the teacher's slip"), (BOT, "Trained on $b$", case["trained_b"], "correct")):
        hh = (TOP - MID - 0.04) if yb > BOT else (MID - BOT - 0.04); box(x3, yb, w3, hh); yc = yb + hh / 2
        t(cx3, yc + 0.17, nm, fontweight="bold"); t(cx3, yc, ans, fontsize=7.4, fontweight="bold"); t(cx3, yc - 0.17, sub, fontsize=5.6, color=INK2)
    arrow(x2 + w2 + 0.01, 1.12, x3 - 0.02, 1.33); arrow(x2 + w2 + 0.01, 0.86, x3 - 0.02, 0.63)
    t(cx3, 0.16, f"sibling: {case['sibling_sets']} sets; truth {case['sibling_gold']}, teacher {case['sibling_teacher']}", fontsize=5.4, color=INK2)
    # right: predicted vs measured admission, 24 runs
    d = j("gsm_train.json")["hearing_pred"]
    bx = fig.add_axes([4.78 / W, 0.30 / H, 1.82 / W, 1.42 / H])
    STU = [("q15", "Qwen2.5-1.5B", "#6aabf1", "o"), ("q3", "Qwen2.5-3B", BLUE, "o"), ("q7", "Qwen2.5-7B", "#0f4a96", "o"), ("phi", "Phi-4-mini", ORANGE, "D")]
    bx.plot([0, 35], [0, 35], color=GRAY, lw=0.6, ls=(0, (3, 2)), zorder=1)
    lab_xy = {"q15": (19.0, 29.0, "center"), "q3": (16.2, 10.4, "left"), "q7": (9.0, 4.6, "left"), "phi": (7.6, 16.6, "center")}
    for st, nm, col, mk in STU:
        nat = [(100 * v["predicted"], 100 * v["measured"]) for k, v in d.items() if k.startswith(st + "_t")]
        pla = [(100 * v["predicted"], 100 * v["measured"]) for k, v in d.items() if k.startswith(st + "_p")]
        bx.scatter([a for a, b in nat], [b for a, b in nat], s=13, marker=mk, color=col, edgecolor="white", linewidth=0.4, zorder=3)
        bx.scatter([a for a, b in pla], [b for a, b in pla], s=11, marker=mk, facecolor="white", edgecolor=col, linewidth=0.7, zorder=3)
        lx, ly, ha = lab_xy[st]; bx.text(lx, ly, nm, fontsize=5.6, color=INK, ha=ha, va="center")
    bx.text(6.6, 0.2, "placebo files (open)", fontsize=5.4, color=INK2, ha="left", va="bottom")
    bx.text(27.5, 24.2, "y = x", fontsize=5.4, color=INK2, ha="left", va="top")
    bx.set_xlim(-0.8, 35); bx.set_ylim(-0.8, 35); bx.set_xticks([0, 10, 20, 30]); bx.set_yticks([0, 10, 20, 30])
    bx.set_xlabel("Predicted from 16 untrained tries (%)", fontsize=6.0, labelpad=1.5)
    bx.set_ylabel("Reached in one round (%)", fontsize=6.0, labelpad=1.5)
    bx.tick_params(labelsize=5.8, pad=1.5); bx.grid(color=GRID, lw=0.5); bx.set_axisbelow(True)
    bx.spines["top"].set_visible(False); bx.spines["right"].set_visible(False)
    fig.text(4.62 / W, 1.86 / H, "5  Sixteen tries predict one round", fontsize=6.6, color=INK, fontweight="bold", ha="left", va="center")
    fig.savefig(os.path.join(FIG, "fig0_banner.pdf"), pad_inches=0.0); plt.close(fig)

def audit_shares():
    """Training-row shares as in gen_nums.audits: (uncleaned - cleaned) / (uncleaned - gold), summed over files; fixed per file (mean)."""
    CR = j("gsm_audits_raw.json"); byl = {}
    for run, d in CR.items():
        if d.get("inherited_cleaned") is None or d.get("inherited_uncleaned") is None or d.get("inherited_gold") is None: continue
        Lr = run[run.index("_", run.index(".")) + 1:]; Lr = {"dsftQ": "dsft", "dsftS": "dsft"}.get(Lr, Lr)
        a = byl.setdefault(Lr, {}).setdefault(d["policy"], dict(runs=0, c=0.0, u=0.0, g=0.0, fixed=0))
        a["runs"] += 1; a["c"] += d["inherited_cleaned"]; a["u"] += d["inherited_uncleaned"]; a["g"] += d.get("inherited_gold") or 0; a["fixed"] += d["fixed"]
    out = {}
    for Lr, P in byl.items():
        out[Lr] = {pol: dict(share=100 * (v["u"] - v["c"]) / max(1e-9, v["u"] - v["g"]), fixed=v["fixed"] / v["runs"], runs=v["runs"]) for pol, v in P.items()}
    return out

def fig_audit():
    """Figure 6. (a) Wrong labels each 10% audit finds per file. (b) Share of the excess wrong labels on training rows that each audit removes."""
    A = audit_shares()
    POL = [("la10", "Reachable-first", BLUE), ("df10", "Disagreement-first", ORANGE), ("rd10", "Random", GRAY)]
    fig, axs = plt.subplots(1, 2, figsize=(3.25, 2.0), layout="constrained", gridspec_kw=dict(width_ratios=[0.78, 2.75]))
    ax = axs[0]
    for i, (pol, nm, col) in enumerate(POL):
        v = A["rs1"][pol]["fixed"]; ax.bar(i, v, width=0.66, color=col)
        ax.text(i, v + 14, f"{v:.0f}", ha="center", va="bottom", fontsize=FSV, color=INK)
    ax.set_xticks([]); ax.set_ylim(0, 820); ax.set_yticks([0, 200, 400, 600])
    ax.set_title("(a) Found", fontsize=FS, color=INK, pad=3, loc="left")
    ax = axs[1]; ax.axhline(0, color=INK2, lw=0.6)
    L = [("rs1", "RS\n1"), ("rs3", "RS\n3"), ("grpo2_lr1e-4b0", "RL\n150"), ("grpo2_lr1e-4b0steps450", "RL\n450"), ("dsft", "Distill.")]
    w = 0.25
    for g, (lr, nm) in enumerate(L):
        for k, (pol, pn, col) in enumerate(POL):
            v = A[lr][pol]["share"]; x = g + (k - 1) * (w + 0.03)
            ax.bar(x, v, width=w, color=col, label=pn if g == 0 else None)
            ax.text(x, (v + 2.5) if v >= 0 else (v - 2.5), f"{v:.0f}".replace("-", "\u2212"), ha="center", va="bottom" if v >= 0 else "top", fontsize=5.8, color=INK)
    ax.set_xticks(range(len(L))); ax.set_xticklabels([n for _, n in L], fontsize=6.4, linespacing=0.95)
    ax.set_ylim(-20, 100); ax.set_yticks([0, 25, 50, 75]); ax.set_xlim(-0.55, len(L) - 0.45)
    ax.set_title("(b) Extra wrong labels removed (%)", fontsize=FS, color=INK, pad=3, loc="left")
    for a in axs:
        a.grid(axis="y", color=GRID, lw=0.5); a.set_axisbelow(True); a.spines["top"].set_visible(False); a.spines["right"].set_visible(False)
        a.tick_params(axis="y", labelsize=FSV, pad=1.5); a.tick_params(axis="x", length=0, pad=2)
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=FSV, handlelength=1.0, columnspacing=1.2, borderaxespad=0.1)
    save(fig, "fig_audit.pdf", 3.25)
    return A

def _val(ax, x, lo, hi, y):
    ax.text(max(hi, x, 0) + 0.6, y - 0.02, (f"−{abs(x):.1f}" if x < 0 else f"+{x:.1f}"), ha="left", va="center", fontsize=FSV, color=INK2)   # value right of its interval

def _frame(ax):
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", labelsize=FS, pad=1.5); ax.tick_params(axis="y", length=0)


def fig_frozen():
    """Appendix figure: rejection sampling with admissions frozen. Inheritance on reachable parents after one round, after five rounds with only the
    first round's rows, with each row's first reply kept, and after five full rounds (Qwen2.5-1.5B, Qwen2.5-0.5B's files; one seed per run)."""
    F = j("gsm_frozen.json")["learners"]
    fig, ax = plt.subplots(figsize=(3.25, 1.0), layout="constrained"); ax.axvline(0, color=INK2, lw=0.6)
    R = [("q15tQ_rs1", "1 round"), ("q15tQ_rs5fs", "5 rounds, round-1 rows only"), ("q15tQ_rs5ft", "5 rounds, first replies kept"), ("q15tQ_rs5", "5 rounds")]
    for i, (k, nm) in enumerate(R):
        v = F[k]["shared"]["inheritance"]; x = 100 * v["d"]; lo, hi = 100 * v["ci"][0], 100 * v["ci"][1]
        ax.barh(-i, x, height=0.6, color=BLUE); ax.plot([lo, hi], [-i, -i], color=INK, lw=0.6); _val(ax, x, lo, hi, -i); assert -14 < lo and hi < 19, (k, lo, hi)
    ax.set_yticks([-i for i in range(4)]); ax.set_yticklabels([n for _, n in R], fontsize=FS); ax.set_ylim(-3.6, 0.6)
    ax.set_xlim(-14, 22); ax.set_xticks([-10, 0, 10]); _frame(ax)
    fig.supxlabel("Inheritance on reachable parents (points)", fontsize=FS)
    save(fig, "fig_frozen.pdf", 3.25)


if __name__ == "__main__":
    # eight body figures (fig_banner, fig_front, fig_weight, fig_slope, fig_train, fig_audit, fig_domains, fig_tasks) and two appendix figures
    os.makedirs(FIG, exist_ok=True); fig_banner(); fig_front(); fig_weight(); fig_slope(); fig_train(); fig_audit(); fig1(); fig_tasks(); fig_frozen()
    if os.path.exists(os.path.join(RES, "code_reward.json")): fig_domains()
    print("figures written")
