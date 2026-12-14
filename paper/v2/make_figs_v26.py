# Figures 2 and 4 of v2.7 (Claude for Liang Yue, 14 Dec 2026): the sampling gate in theory and in the runs. Run from paper/: python3 v2/make_figs_v26.py
# (a) theory: expected visits until a prompt's first mixed group, 1/m_k(p), k = 8 and 512, with the visits per prompt of the 450- and
#     900-step RL stage of Section 6; (b) one round of rejection sampling: share of a file's wrong labels sampled, predicted from the base
#     model's 16 samples (unbiased, nothing fitted; res/gsm_train.json "hearing_pred", code/paper_train.py) against measured, 24 runs;
# (c) transfer of out-of-support labels sampled vs never sampled in training (the macros of Table "wake" and of the code appendix);
# (d) the deficit of Section 6 by what RL did on the exposed student's rollouts, seed 1 after 450 and 900 steps (res/ms_account.json).
# Only stored results; nothing is fitted.
import json, math, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_figs_v2 import *                      # noqa: F401,F403  (style constants, M, plt)
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MAC = {}
for f in ("../nums.tex", "nums_v2.tex", "nums_v24.tex", "nums_v26.tex"):          # the macro files that main_v27.tex inputs
    MAC.update(dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", open(os.path.join(HERE, f)).read())))
num = lambda k: float(MAC[k].replace("\\textminus", "-").replace("+", ""))


def fig_gate_v26():
    fig = plt.figure(figsize=(6.75, 2.02))
    W = [0.058, 0.292, 0.512, 0.812]; wd = [0.165, 0.15, 0.24, 0.178]; y0, h = 0.215, 0.60
    ax = [fig.add_axes([W[i], y0, wd[i], h]) for i in range(4)]
    # (a) theory -------------------------------------------------------------------------------------------------
    a = ax[0]; p = np.logspace(-4, math.log10(0.5), 400)
    for k, ls, lab, xy in ((8, "-", "$k=8$", (2.2e-3, 260)), (512, (0, (3, 1.6)), "$k=512$", (1.15e-4, 48))):
        m = 1 - p**k - (1 - p)**k; a.plot(p, 1 / m, color=VIO, lw=1.3, ls=ls, solid_capstyle="round", zorder=3)
        a.text(*xy, lab, fontsize=FSV, color=VIO, ha="left", va="center")
    for v, lab in ((450 * 64 / 7473, "450 steps"), (900 * 64 / 7473, "900 steps")):    # visits per prompt: steps x 64 prompts / 7,473 training prompts
        a.axhline(v, color=INK2, lw=0.6, ls=(0, (1, 1.5)), zorder=1)
        a.text(4.8e-1, v * 1.26, lab, fontsize=FSV - 0.6, color=INK2, ha="right", va="center")
    a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(1e-4, 0.5); a.set_ylim(0.8, 2e3)
    a.set_xticks([1e-4, 1e-3, 1e-2, 1e-1]); a.set_xticklabels(["$10^{-4}$", "$10^{-3}$", "0.01", "0.1"])
    a.set_yticks([1, 10, 100, 1000]); a.set_yticklabels(["1", "10", "100", "1000"])
    a.set_xlabel("Probability $p$ that a rollout\nis accepted", fontsize=FS, labelpad=1.5, linespacing=0.95)
    a.set_ylabel("Visits until the first update", fontsize=FS, labelpad=1.5)
    a.text(2.2e-3, 115, "$\\approx 1/(kp)$", fontsize=FSV, color=VIO, ha="left", va="center")
    # (b) one round of rejection sampling: predicted vs measured -----------------------------------------------
    b = ax[1]; d = M.j("gsm_train.json")["hearing_pred"]; assert len(d) == 24
    b.plot([0, 36], [0, 36], color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    nat = [(100 * v["predicted"], 100 * v["measured"]) for k_, v in d.items() if "_t" in k_]; syn = [(100 * v["predicted"], 100 * v["measured"]) for k_, v in d.items() if "_p" in k_]
    assert len(nat) == 16 and len(syn) == 8
    b.scatter([x for x, _ in nat], [y for _, y in nat], s=13, color=AQ, edgecolor="white", linewidth=0.4, zorder=3)
    b.scatter([x for x, _ in syn], [y for _, y in syn], s=12, facecolor="white", edgecolor=AQ, linewidth=0.8, zorder=3)
    gap = max(abs(x - y) for x, y in nat + syn); assert abs(gap - num("GHearPredMaxGap")) < 0.051, (gap, MAC.get("GHearPredMaxGap"))
    b.text(35, 27.5, "$y=x$", fontsize=FSV - 0.6, color=INK2, ha="right", va="top")
    b.text(1.5, 33.5, "teacher files", fontsize=FSV - 0.6, color=INK, ha="left", va="center"); b.scatter([0.6], [33.5], s=12, color=AQ, edgecolor="white", linewidth=0.4)
    b.text(1.5, 29.5, "synthetic files", fontsize=FSV - 0.6, color=INK, ha="left", va="center"); b.scatter([0.6], [29.5], s=11, facecolor="white", edgecolor=AQ, linewidth=0.8)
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
    c.set_xticks(range(len(rows))); c.set_xticklabels([r[1] for r in rows], fontsize=FSV - 0.6, linespacing=0.9)
    c.set_xlim(-0.5, len(rows) - 0.5); c.set_ylim(-6, 41); c.set_yticks([0, 10, 20, 30, 40])
    c.set_ylabel("Transfer (points)", fontsize=FS, labelpad=1.5)
    c.scatter([0.05], [37.2], s=14, facecolor=ORANGE, edgecolor=ORANGE, linewidth=0.8); c.text(0.25, 37.2, "a training sample gave it", fontsize=FSV - 0.6, color=INK, va="center")
    c.scatter([0.05], [32.2], s=14, facecolor="white", edgecolor=INK2, linewidth=0.8); c.text(0.25, 32.2, "no sample gave it", fontsize=FSV - 0.6, color=INK, va="center")
    # (d) the deficit by what RL did, 450 and 900 steps -----------------------------------------------------------
    e = ax[3]; A = json.load(open(os.path.join(os.path.dirname(HERE), "res", "ms_account.json")))["seed1_by_450_class"]
    cls = (("N", "no rollout\nrewarded"), ("U1", "1 mixed\ngroup"), ("U2", "2 or more"))
    for x, (c_, lab) in enumerate(cls):
        for off, key, col, nm in ((-0.17, "D1_450", "#b39ddb", "450 steps"), (0.17, "D1_900", VIO, "900 steps")):
            v = A[c_][key]; y, lo, hi = -v[0], -v[2], -v[1]
            e.bar(x + off, y, width=0.32, color=col, zorder=2); e.plot([x + off, x + off], [lo, hi], color=INK, lw=0.7, zorder=3)
    e.set_xticks(range(3)); e.set_xticklabels([l for _, l in cls], fontsize=FSV - 0.6, linespacing=0.9); e.set_xlim(-0.55, 2.55)
    e.set_ylim(0, 9.5); e.set_yticks([0, 2, 4, 6, 8]); e.set_ylabel("Part of the deficit (points)", fontsize=FS, labelpad=1.5)
    e.bar([1.55], [0], width=0)  # keep limits
    for yy, col, nm in ((8.9, "#b39ddb", "450 steps"), (7.9, VIO, "900 steps")):
        e.add_patch(plt.Rectangle((-0.45, yy - 0.28), 0.22, 0.56, color=col, zorder=3)); e.text(-0.15, yy, nm, fontsize=FSV - 0.6, color=INK, va="center")
    for a_ in ax:
        a_.grid(color=GRID, lw=0.5); a_.set_axisbelow(True); a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False); a_.tick_params(labelsize=FSV, pad=1.5)
    for a_ in (ax[2], ax[3]): a_.grid(axis="x", visible=False)
    heads = ("The wait grows as $1/p$", "16 samples predict the gate", "Unsampled labels do not move", "More steps help opened prompts")
    for i, (a_, t) in enumerate(zip(ax, heads)):
        x0 = W[i] - (0.052 if i == 0 else 0.045)
        fig.text(x0, 0.975, "abcd"[i], fontsize=FS + 1.4, fontweight="bold", color=INK, va="top"); fig.text(x0 + 0.02, 0.97, t, fontsize=FS, color=INK, va="top")
    return fig


def fig_bins_v26():
    """Section 4: transfer to held-out variants by the number of the base model's 16 samples that give the wrong answer, relative to
    answers it never gives (res/fig2b_bins.json, as panel b of the v2.4 Figure 2, now on its own after Transfer and Support are defined)."""
    B = M.j("fig2b_bins.json")
    fig = plt.figure(figsize=(3.25, 1.78)); bx = fig.add_axes([0.13, 0.25, 0.85, 0.70])
    X = [0, 1, 2, 3, 4]; TL = ["0", "1", "2\u20133", "4\u20137", "8+"]
    sty = {"rs1": (AQ, "o", -0.16, "RS, 1 round"), "rs3": ("#1f8a7a", "s", -0.08, "RS, 3 rounds"), "rl_strong_150_4seed": ("#b39ddb", "^", 0.0, "RL, 150 steps"),
           "rl_strong_450_s1": (VIO, "v", 0.08, "RL, 450 steps"), "dsft": (INK, "D", 0.16, "Distillation")}
    bx.axhline(0, color=INK2, lw=0.6)
    for k in B["keys"]:
        col, mk, off, lab = sty[k]; ys = [0.0] + [B["bins"][k][b][0] for b in ("1", "2-3", "4-7", "8+")]
        lo = [0.0] + [B["bins"][k][b][1] for b in ("1", "2-3", "4-7", "8+")]; hi = [0.0] + [B["bins"][k][b][2] for b in ("1", "2-3", "4-7", "8+")]
        xs = [x + off for x in X]; bx.plot(xs, ys, color=col, lw=1.0 if k != "dsft" else 1.3, ls="-" if k != "dsft" else (0, (3, 1.5)), zorder=3)
        for x, y, l_, h_ in zip(xs[1:], ys[1:], lo[1:], hi[1:]): bx.plot([x, x], [l_, h_], color=col, lw=0.6, alpha=0.7, zorder=2)
        bx.scatter(xs, ys, s=10, marker=mk, color=col, edgecolor="white", linewidth=0.3, zorder=4)
    for k, (x, y) in (("rs1", (0.15, 35.5)), ("rs3", (0.15, 31.0)), ("rl_strong_150_4seed", (0.15, 26.5)), ("rl_strong_450_s1", (1.75, 35.5)), ("dsft", (1.75, 31.0))):
        col, mk, off, lab = sty[k]; bx.scatter([x - 0.12], [y], s=10, marker=mk, color=col, edgecolor="white", linewidth=0.3); bx.text(x, y, lab, fontsize=FSV - 0.4, color=INK, va="center")
    bx.set_xticks(X); bx.set_xticklabels(TL); bx.set_xlim(-0.4, 4.4); bx.set_ylim(-14, 40); bx.set_yticks([-10, 0, 10, 20, 30, 40])
    bx.set_xlabel("Base samples of 16 that give the wrong answer", fontsize=FS, labelpad=2)
    bx.set_ylabel("Transfer vs. 0 of 16 (points)", fontsize=FS, labelpad=1)
    bx.grid(color=GRID, lw=0.5); bx.set_axisbelow(True); bx.spines["top"].set_visible(False); bx.spines["right"].set_visible(False); bx.tick_params(labelsize=FSV, pad=1.5)
    return fig


if __name__ == "__main__":
    fig = fig_gate_v26(); M.save(fig, "fig_gate_v26.pdf", 6.75); print("fig_gate_v26.pdf")
    fig = fig_bins_v26(); M.save(fig, "fig_bins_v26.pdf", 3.25); print("fig_bins_v26.pdf")
