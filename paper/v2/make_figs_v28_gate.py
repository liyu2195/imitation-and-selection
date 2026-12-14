# Figures 2 and 3 of v2.8, figures agent, round 3 (Claude for Liang Yue, 14 Dec 2026). Copies of the paper's figure code, changed only
# where the round-3 brief asks; the paper's style module (paper/make_figs.py: STIXGeneral, FS 7.6, FSV 7.0, palette) is imported unchanged.
# fig_gate_v28: paper/v2/make_figs_v26.py fig_gate_v26 with these changes only: (1) the heads of panels b-d name the faces of the gate;
#   (2) its nine texts at FSV - 0.6 = 6.4 pt are set at the paper's value size FSV = 7.0 pt (set FSS = FSV - 0.6 to undo), and, as a
#   consequence, (a)'s two step labels get a thin white outline where the k=8 curve crosses them and (b)'s two legend texts start at
#   x = 2.6 instead of 1.5, clear of their markers; (3) (c)'s legend in the caption's words, "a rollout or sample gave it" and "none
#   gave it". Data, axes, layout, widths and the head of panel a are unchanged.
#   v2.8.2 (14 Dec): panel a's step labels moved right of the k=8 curve (the curve crossed "450 steps"), with a geometric check;
#   panel b reads res/gate_pred_v28.json, prediction and measurement on one definition (code/paper_gate_pred.py).
# fig_design_v28: Figure 3 redrawn (was make_figs_v2.py fig_design_v21, relabelled by make_figs_v24.py): one random split serves both keys.
#   For a wrong label that the split put in file a, the exposed student trains on file a and the unexposed student on file b; Section 4
#   uses the file's label as the key of selection (transfer), Section 6 distills on the file and then gives both the same RL on the true
#   key (deficit). Same size as v2.4: one column (3.25 in), at most 1.6 in high.
# Reads the paper's macro files and paper/res/*.json; writes only into OUT (this script's folder or /dev/shm).
# Run from paper/: python3 -B v2/make_figs_v28_gate.py figs
import json, math, os, re, sys
sys.dont_write_bytecode = True                                   # never write __pycache__ into paper/
HERE = os.path.dirname(os.path.abspath(__file__)); PAPER = os.path.dirname(HERE); sys.path.insert(0, HERE)
from make_figs_v2 import *                      # noqa: F401,F403  (style constants, M, plt), as in make_figs_v26.py
import numpy as np
import matplotlib.patheffects as pe
from matplotlib.patches import FancyBboxPatch

MAC, SRC = {}, {}
for f in ("../nums.tex", "nums_v2.tex", "nums_v24.tex", "nums_v26.tex", "nums_v28.tex"):   # what main.tex inputs
    for k, v in re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(os.path.join(HERE, f)).read()):
        SRC.setdefault(k, []).append(f); MAC[k] = v
for k, v in re.findall(r"\\renewcommand\{\\(\w+)\}\{([^}]*)\}", open(os.path.join(HERE, "nums_v28.tex")).read()): MAC[k] = v   # v2.8 overrides
def num(k):
    assert len(SRC[k]) == 1, ("macro defined twice", k, SRC[k])
    return float(MAC[k].replace("\\textminus", "-").replace("+", ""))

FSS = FSV                                       # v2.6 drew nine small texts at FSV - 0.6 = 6.4 pt, under the 7-pt floor
WRONG, TRUE = "#ece4f8", "#dff5ef"              # box tints of v2.4 Figure 3: the teacher's wrong label (violet), the true answer (aqua)


def fig_gate_v28():
    fig = plt.figure(figsize=(6.75, 2.02))
    W = [0.058, 0.292, 0.512, 0.812]; wd = [0.156, 0.15, 0.24, 0.178]; y0, h = 0.215, 0.60     # v2.8.2: panel a 4 pt narrower (was 0.165), room for its step labels
    ax = [fig.add_axes([W[i], y0, wd[i], h]) for i in range(4)]
    # (a) theory -------------------------------------------------------------------------------------------------
    a = ax[0]; p = np.logspace(-4, math.log10(0.5), 400)
    for k, ls, lab, xy in ((8, "-", "$k=8$", (2.2e-3, 260)), (512, (0, (3, 1.6)), "$k=512$", (1.15e-4, 48))):
        m = 1 - p**k - (1 - p)**k; a.plot(p, 1 / m, color=VIO, lw=1.3, ls=ls, solid_capstyle="round", zorder=3)
        a.text(*xy, lab, fontsize=FSV, color=VIO, ha="left", va="center")
    XLAB, STEPLAB = 1.42, []                                       # right end of the two step labels, in units of p (9 pt past the axis end)
    for v, lab in ((450 * 64 / 7473, "450 steps"), (900 * 64 / 7473, "900 steps")):    # visits per prompt: steps x 64 prompts / 7,473 training prompts
        a.axhline(v, color=INK2, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
        STEPLAB.append(a.text(XLAB, v * 1.26, lab, fontsize=FSS, color=INK2, ha="right", va="center", zorder=4, clip_on=False,   # v2.8.2: the labels end
               path_effects=[pe.withStroke(linewidth=2.0, foreground="white")]))                                    # just past the axis, so
        # the k=8 curve, which reaches the 450-step line at p = 0.037, passes left of both labels (checked below)
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-4, 0.5); a.set_ylim(0.8, 2e3)
    a.set_xticks([1e-4, 1e-3, 1e-2, 1e-1]); a.set_xticklabels(["$10^{-4}$", "$10^{-3}$", "0.01", "0.1"])
    a.set_yticks([1, 10, 100, 1000]); a.set_yticklabels(["1", "10", "100", "1000"])
    a.set_xlabel("Probability $p$ that a rollout\nis accepted", fontsize=FS, labelpad=1.5, linespacing=0.95)
    a.set_ylabel("Visits to first mixed group", fontsize=FS, labelpad=1.5)
    a.text(2.2e-3, 115, "$\\approx 1/(kp)$", fontsize=FSV, color=VIO, ha="left", va="center")
    # (b) one round of rejection sampling: predicted vs measured -----------------------------------------------
    b = ax[1]; d = M.j("gate_pred_v28.json")["runs"]; assert len(d) == 24       # v2.8.2: both sides on one definition (code/paper_gate_pred.py)
    b.plot([0, 36], [0, 36], color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    nat = [(100 * v["predicted"], 100 * v["measured"]) for k_, v in d.items() if "_t" in k_]; syn = [(100 * v["predicted"], 100 * v["measured"]) for k_, v in d.items() if "_p" in k_]
    assert len(nat) == 16 and len(syn) == 8
    b.scatter([x for x, _ in nat], [y for _, y in nat], s=13, color=AQ, edgecolor="white", linewidth=0.4, zorder=3)
    b.scatter([x for x, _ in syn], [y for _, y in syn], s=12, facecolor="white", edgecolor=AQ, linewidth=0.8, zorder=3)
    gap = max(abs(x - y) for x, y in nat + syn); assert abs(gap - num("GHearPredMaxGap")) < 0.051, (gap, MAC.get("GHearPredMaxGap"))
    b.text(35, 27.5, "$y=x$", fontsize=FSS, color=INK2, ha="right", va="top")
    b.text(2.6, 33.5, "teacher files", fontsize=FSS, color=INK, ha="left", va="center"); b.scatter([0.6], [33.5], s=12, color=AQ, edgecolor="white", linewidth=0.4)     # v2.8: text at x 2.6,
    b.text(2.6, 29.5, "synthetic files", fontsize=FSS, color=INK, ha="left", va="center"); b.scatter([0.6], [29.5], s=11, facecolor="white", edgecolor=AQ, linewidth=0.8)  # was 1.5 (touched its marker)
    b.set_xlim(-1, 36); b.set_ylim(-1, 36); b.set_xticks([0, 10, 20, 30]); b.set_yticks([0, 10, 20, 30])
    b.set_xlabel("Predicted from 16 base\nsamples (% of labels)", fontsize=FS, labelpad=1.5, linespacing=0.95)
    b.set_ylabel("Sampled in one round (%)", fontsize=FS, labelpad=1.5)
    # (c) transfer of out-of-support labels, sampled vs never sampled --------------------------------------------
    c = ax[2]; c.axhline(0, color=INK2, lw=0.7, zorder=1)
    rows = (("GWakeRsThree", "RS\n3 rounds"), ("GWakeRlDef", "RL low\n150"), ("GWakeRlStr", "RL\n150"), ("GWakeRlStrLong", "RL\n450"), ("CODE", "RL\ncode"))
    for x, (key, lab) in enumerate(rows):
        if key == "CODE": s, n_ = ("CRlExTwoThreeSamSibExD", "CRlExTwoThreeNevSibExD")
        else: s, n_ = (key + "Woken", key + "Never")
        for off, mk, fc, k_ in ((-0.14, "o", ORANGE, s), (0.14, "o", "white", n_)):
            y = num(k_); lo, hi = num(k_ + "Lo"), num(k_ + "Hi")
            c.plot([x + off, x + off], [lo, hi], color=ORANGE if fc == ORANGE else INK2, lw=0.7, zorder=2)
            c.scatter([x + off], [y], s=14, marker=mk, facecolor=fc, edgecolor=ORANGE if fc == ORANGE else INK2, linewidth=0.8, zorder=3)
    c.axvline(3.5, color=GRID, lw=0.8, zorder=0)
    c.set_xticks(range(len(rows))); c.set_xticklabels([r[1] for r in rows], fontsize=FSS, linespacing=0.9)
    c.set_xlim(-0.5, len(rows) - 0.5); c.set_ylim(-6, 44); c.set_yticks([0, 10, 20, 30, 40])
    c.set_ylabel("Transfer (points)", fontsize=FS, labelpad=1.5)
    c.scatter([0.05], [40.2], s=14, facecolor=ORANGE, edgecolor=ORANGE, linewidth=0.8); c.text(0.25, 40.2, "a rollout or sample gave it", fontsize=FSS, color=INK, va="center")
    c.scatter([0.05], [35.0], s=14, facecolor="white", edgecolor=INK2, linewidth=0.8); c.text(0.25, 35.0, "none gave it", fontsize=FSS, color=INK, va="center")
    # v2.8: the legend in the caption's words (rollout for RL, sample for rejection sampling); v2.6: "a training sample gave it", "no sample gave it"
    # (d) the deficit by what RL did, 450 and 900 steps -----------------------------------------------------------
    e = ax[3]; A = json.load(open(os.path.join(os.path.dirname(HERE), "res", "ms_account.json")))["seed1_by_450_class"]
    cls = (("N", "no rollout\nrewarded"), ("U1", "1 mixed\ngroup"), ("U2", "2 or more"))
    for x, (c_, lab) in enumerate(cls):
        for off, key, col, nm in ((-0.17, "D1_450", "#b39ddb", "450 steps"), (0.17, "D1_900", VIO, "900 steps")):
            v = A[c_][key]; y, lo, hi = -v[0], -v[2], -v[1]
            e.bar(x + off, y, width=0.32, color=col, zorder=2); e.plot([x + off, x + off], [lo, hi], color=INK, lw=0.7, zorder=3)
    e.set_xticks(range(3)); e.set_xticklabels([l for _, l in cls], fontsize=FSS, linespacing=0.9); e.set_xlim(-0.55, 2.55)
    e.set_ylim(0, 9.5); e.set_yticks([0, 2, 4, 6, 8]); e.set_ylabel("Part of the deficit (points)", fontsize=FS, labelpad=1.5)
    e.bar([1.55], [0], width=0)  # keep limits
    for yy, col, nm in ((8.9, "#b39ddb", "450 steps"), (7.9, VIO, "900 steps")):
        e.add_patch(plt.Rectangle((-0.45, yy - 0.28), 0.22, 0.56, color=col, zorder=3)); e.text(-0.15, yy, nm, fontsize=FSS, color=INK, va="center")
    for a_ in ax:
        a_.grid(color=GRID, lw=0.5); a_.set_axisbelow(True); a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False); a_.tick_params(labelsize=FSV, pad=1.5)
    for a_ in (ax[2], ax[3]): a_.grid(axis="x", visible=False)
    heads = ("The wait grows as $1/p$", "16 samples predict the gate", "Wrong key: no sample, no transfer", "True key: no sample, no repair")
    # 14 Dec visual pass: heads b-d state what each panel shows (the cold reader found "inside / outside the sample" ambiguous in c).
    # v2.6 heads b-d: "16 samples predict the gate", "Unsampled labels do not move", "More steps help opened prompts". With the article,
    # "A wrong key inside the sample" ends 3.2 pt before the letter c and runs into panel c's head; without it the gap is 9 pt.
    for i, (a_, t) in enumerate(zip(ax, heads)):
        x0 = W[i] - (0.052 if i == 0 else 0.045)
        fig.text(x0, 0.975, "abcd"[i], fontsize=FS + 1.4, fontweight="bold", color=INK, va="top"); fig.text(x0 + 0.02, 0.97, t, fontsize=FS, color=INK, va="top")
    # check: neither curve of panel a passes under a step label (label box widened by 2 pt for its white outline), and the labels
    # stop short of panel b's axis title
    fig.canvas.draw(); r_ = fig.canvas.get_renderer(); inv = ax[0].transData.inverted(); pad = 2.0 * fig.dpi / 72
    yb = ax[1].yaxis.label.get_window_extent(r_)
    for tx in STEPLAB:
        bb = tx.get_window_extent(r_); (x0_, y0_), (x1_, y1_) = inv.transform((bb.x0 - pad, bb.y0 - pad)), inv.transform((bb.x1 + pad, bb.y1 + pad))
        for k in (8, 512):
            pp = np.logspace(math.log10(x0_), math.log10(min(x1_, 0.5)), 200); cy = 1 / (1 - pp**k - (1 - pp)**k)
            assert not ((cy > y0_) & (cy < y1_)).any(), ("curve under step label", tx.get_text(), k)
        assert bb.x1 + 3 * fig.dpi / 72 < yb.x0, ("step label too close to panel b", bb.x1, yb.x0)
    return fig


def fig_design_v28():
    """Figure 3 (one column): one random split serves both keys. Columns are the two students of one wrong label, headed by their files;
    rows are the two uses of the files, each read as exposed minus unexposed. Violet: the teacher's wrong label; aqua: the true answer."""
    Hh = 1.49; fig = plt.figure(figsize=(3.25, Hh)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 3.25); ax.set_ylim(0, Hh)
    fig.boxes = []                                                   # (patch, text) pairs, for the check that every text sits inside its box
    def box(xc, yc, w, h, txt, fc):
        p = FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0.016,rounding_size=0.05", fc=fc, ec=INK2, lw=0.6); ax.add_patch(p)
        t = ax.text(xc, yc, txt, ha="center", va="center", fontsize=FSV, color=INK, linespacing=0.95); fig.boxes.append((p, t))
    L, CW, GAP = 0.05, 0.98, 0.20; XE = L + CW / 2; XU = XE + CW + GAP; XM = (XE + XU) / 2; XQ = XU + CW / 2 + 0.085; XR = XQ + 0.09
    BH = 0.155                                                       # box height, inches
    ax.text(L - 0.01, Hh - 0.075, "For a wrong label that the random split put in file $a$:", ha="left", va="center", fontsize=FS, color=INK)
    yF = Hh - 0.255
    box(XE, yF, CW, BH, "File $a$: the wrong label", WRONG); box(XU, yF, CW, BH, "File $b$: the true answer", TRUE)
    yS = yF - 0.175
    ax.text(XE, yS, "Exposed student", ha="center", va="center", fontsize=FS, color=INK); ax.text(XU, yS, "Unexposed student", ha="center", va="center", fontsize=FS, color=INK)
    # branch one: Section 4, selection on the file's key
    y1t = yS - 0.18; y1 = y1t - 0.165
    ax.text(L - 0.01, y1t, "Section 4: selection on the file's key", ha="left", va="center", fontsize=FS, color=INK)
    box(XE, y1, CW, BH, "wrong key", WRONG); box(XU, y1, CW, BH, "true key", TRUE)
    ax.text(XM, y1, "\u2212", ha="center", va="center", fontsize=FS, color=INK); ax.text(XQ, y1, "=", ha="center", va="center", fontsize=FS, color=INK)
    ax.text(XR, y1 + 0.004, "Transfer\non the wrong answer", ha="left", va="center", fontsize=FSV, color=INK, linespacing=1.0)
    # branch two: Section 6, distillation on the file, then the same RL on the true key
    y2t = y1 - 0.205; y2 = y2t - 0.165; y2r = y2 - 0.222
    ax.text(L - 0.01, y2t, "Section 6: distillation on the file, then RL on the true key", ha="left", va="center", fontsize=FS, color=INK)
    box(XE, y2, CW, BH, "wrong demonstration", WRONG); box(XU, y2, CW, BH, "true demonstration", TRUE)
    box((XE + XU) / 2, y2r, XU - XE + CW, BH, "then the same true key for both", TRUE)
    ax.text(XM, y2, "\u2212", ha="center", va="center", fontsize=FS, color=INK); ax.text(XQ, (y2 + y2r) / 2, "=", ha="center", va="center", fontsize=FS, color=INK)
    ax.text(XR, (y2 + y2r) / 2 + 0.004, "Deficit\non the true answer", ha="left", va="center", fontsize=FSV, color=INK, linespacing=1.0)
    return fig


def save(fig, name, width, out):
    """As make_figs.save (the printed size, no tight cropping), but only into OUT, never into paper/."""
    assert abs(fig.get_size_inches()[0] - width) < 1e-6, (name, fig.get_size_inches())
    real = os.path.realpath(out); assert real.startswith(os.path.realpath(os.path.join(PAPER, "figs"))) or real.startswith("/dev/shm"), real
    with plt.rc_context({"savefig.bbox": "standard"}): fig.savefig(os.path.join(out, name))


if __name__ == "__main__":
    OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
    fig = fig_design_v28(); save(fig, "fig_design_v28.pdf", 3.25, OUT); plt.close(fig); print("fig_design_v28.pdf")
    fig = fig_gate_v28(); save(fig, "fig_gate_v28.pdf", 6.75, OUT); plt.close(fig); print("fig_gate_v28.pdf")
