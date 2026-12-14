# Figures of v2.8 after the visual pass (Claude for Liang Yue, 14 Dec 2026). Run from paper/: python3 -B v2/make_figs_v28_all.py
# Writes figs/fig_lead_v28.pdf, fig_flag_v28.pdf, fig_public_v28.pdf, fig_slope_v28.pdf, fig_waits_v28.pdf and fig_domains_v28.pdf.
#  - Figures 1, 5, 6 and 7 are drawn by the v2.4 code, unchanged (v2/make_figs_v24.py relabel of make_figs.py / make_figs_v2.py), with the
#    exact per-seed shares of v2/make_figs_v28_pipe.py. After drawing, the words inside each figure are brought to the main text's names
#    ("base model", "prompts", "wrong answer"), two crowded labels are moved, and no plotted value changes.
#  - fig_waits_v28 is new: the waiting-time simulations that v2/theory/verify_gate.py already runs as checks D1 and E1 of Theorem 2,
#    drawn from its stored output v2/theory/verify_gate.json (no new run).
import json, math, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import make_figs_v28_pipe as P                    # patches M.j with exact per-seed shares; P.V is make_figs_v24, P.M is make_figs
import matplotlib.pyplot as plt
from matplotlib.text import Text
M, V = P.M, P.V; F = V.F
INK, INK2, GRID, VIO, AQ, GRY, FS, FSV = M.INK, M.INK2, M.GRID, M.VIOLET, M.AQUA, M.GRAY, M.FS, M.FSV

WORDS = [("starting model", "base model"), ("right-key problems", "right-key prompts"), ("teacher's mistake", "teacher's wrong answer"),
         ("The rule: after RL the exposed student is still behind", "After RL the exposed student is still behind"), ("Base model (no RL)", "Base model"),
         ("In-support: the base model sometimes gives the key", "In-support: the base model's samples give the key"), ("Out-of-support: it never does", "Out-of-support: none of its samples does")]

def reword(fig, extra=()):
    n = 0
    for t in fig.findobj(Text):
        s = t.get_text(); s2 = s
        for a, b in list(WORDS) + list(extra): s2 = s2.replace(a, b)
        if s2 != s: t.set_text(s2); n += 1
    for ax in fig.axes:                              # tick labels are rebuilt from the formatter at draw time, so set them through the axis
        for axis in (ax.xaxis, ax.yaxis):
            lab = [t.get_text() for t in axis.get_ticklabels()]; new = list(lab)
            for a, b in list(WORDS) + list(extra): new = [x.replace(a, b) for x in new]
            if new != lab: axis.set_ticks(axis.get_ticklocs()); axis.set_ticklabels(new); n += 1
    return n

def captured(fn, mod, relabel):
    """Run a figure function whose last line saves and closes the figure; return the figure instead."""
    box = {}; real = getattr(mod, "save", None)
    if real is not None: mod.save = lambda fig, name, width: box.update(fig=fig)
    try:
        g = relabel(fn, mod)[0] if relabel is V.relabel25 else relabel(fn)[0]; out = g()
    finally:
        if real is not None: mod.save = real
    return out if out is not None else box["fig"]

def fig_lead():
    fig = captured(F.fig_lead_v21, F, V.relabel); print("lead: texts reworded", reword(fig)); return fig

def fig_flag():
    fig = captured(F.fig_flag_v21, F, V.relabel); a, b, c, d = fig.axes[:4]
    # (a) names only: Table 2 and Figure 1b carry the ranges, and the labels no longer run toward panel b
    for t in a.texts:
        m = re.match(r"^(RL only|Unexposed|Omitted|Exposed) [\d–]+$", t.get_text())
        if m: t.set_text(m.group(1))
        if m and m.group(1) == "RL only": t.set_position((1.08, 80.0)); t.set_ha("left")       # beside its triangles, like the other three
    a.set_xticklabels(["After\ndistillation", "After\nRL"], fontsize=FSV, linespacing=0.95); a.set_xlim(-0.5, 2.1)
    # (d) the key for the base-solved prompts sat on the diamonds at 6.4 pt; it moves above the data at the value size
    d.set_ylim(0, 114)
    for t in d.texts:
        if t.get_text().startswith("base-solved"): t.set_position((-0.27, 107.5)); t.set_fontsize(FSV)
    for ln in d.lines:
        if list(ln.get_xdata()) == [-0.42] and list(ln.get_ydata()) == [94]: ln.set_ydata([107.5])
    d.set_xlabel("True answers in 16\nsamples before RL", fontsize=FS, linespacing=0.95); d.set_ylabel("True after RL (% of 16)", fontsize=FS)
    n = reword(fig, extra=[("A snapshot before RL\nlocates the deficit", "16 samples before RL\npredict the share after")])
    print("flag: texts reworded", n); return fig

def fig_public():
    fig = captured(F.fig_public_v21, F, V.relabel25); print("public: texts reworded", reword(fig))
    # 0.35 in shorter than v2.4 (4.55 in): with its caption the float had reached the column's float limit. Panel boxes are reset in
    # figure fractions so that the type, the heads and the legend keep their distances in points.
    fig.set_size_inches(3.25, 4.2); a, b = fig.axes[:2]
    a.set_position([0.33, 0.585, 0.645, 0.275]); b.set_position([0.33, 0.125, 0.645, 0.265])
    return fig

def fig_slope():
    fig = captured(M.fig_slope, M, V.relabel25); print("slope: texts reworded", reword(fig)); return fig

def fig_domains():
    """Appendix figure (MATH and code): the v2.4 drawing, with its two panel heads set like every other figure (bold letter, plain title)."""
    fig = captured(M.fig_domains, M, V.relabel25); print("domains: texts reworded", reword(fig))
    for ax, letter in zip(fig.axes[:2], "ab"):
        ttl = ax.get_title(loc="left"); assert ttl.startswith("(" + letter + ") "), ttl
        ax.set_title("     " + ttl[4:], fontsize=FS, pad=3, loc="left", color=INK)
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points", fontsize=FS + 1.4, fontweight="bold", color=INK, ha="left", va="baseline")
    return fig

def fig_waits():
    """Appendix D: Theorem 2 in simulation, from the stored checks D1 (answer-level model) and E1 (decisive-token model)."""
    T = json.load(open(os.path.join(HERE, "theory", "verify_gate.json")))
    D, E = T["D1_waiting_time_bounds"]["table"], T["E1_decisive_token_laws"]["table"]
    fig = plt.figure(figsize=(6.75, 2.3)); ax = fig.add_axes([0.075, 0.215, 0.33, 0.585]); bx = fig.add_axes([0.575, 0.215, 0.33, 0.585])
    P0 = (0.3, 0.1, 0.03, 0.01)
    ser = (("grpo", "GRPO", VIO, "o", "-", "lower", "upper"), ("Kp_learner", "importance weights", VIO, "s", (0, (3, 1.6)), "lower", None),
           ("remedy_q=0.3", "imitation, $q=0.3$", INK, "D", (0, (3, 1.6)), None, "bound"), ("remedy_q=0.9", "imitation, $q=0.9$", INK, "D", "-", None, "bound"))
    for key, lab, col, mk, ls, lo, hi in ser:
        r = [D[f"p0={p}_{key}"] for p in P0]; y = [x["E"] for x in r]
        ax.plot(P0, y, color=col, lw=1.2, ls=ls, marker=mk, ms=3.6, mfc=col if ls == "-" else "white", mec=col, mew=0.8, zorder=3)
        ax.text(P0[-1] / 1.22, y[-1], lab, fontsize=FSV, color=INK, ha="left", va="center")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.42, 0.0019); ax.set_ylim(0.9, 110)
    ax.set_xticks(list(P0)); ax.set_xticklabels(["0.3", "0.1", "0.03", "0.01"]); ax.minorticks_off(); ax.set_yticks([1, 10, 100]); ax.set_yticklabels(["1", "10", "100"])
    ax.set_xlabel("Starting probability $p_0$ of the answer", fontsize=FS, labelpad=2); ax.set_ylabel("Mean visits until $p\\geq\\frac{1}{2}$", fontsize=FS, labelpad=2)
    E0 = (1e-2, 1e-3, 1e-4)
    ser = (("onpolicy_extra", "on-policy rollouts", VIO, "o", "-", "lower", 1.5), ("capped_ratio", "capped token ratio", VIO, "s", (0, (3, 1.6)), "lower", 0.68),
           ("luffy_shaping", "shaped weight (LUFFY)", GRY, "^", "-", "lower", 1.0), ("unweighted", "unit weight", INK, "D", "-", "upper", 1.0))
    for key, lab, col, mk, ls, bd, dy in ser:
        r = [E[f"eps0={e}_{key}"] for e in E0]; y = [x["visits"] for x in r]
        bx.plot(E0, y, color=col, lw=1.2, ls=ls, marker=mk, ms=3.6, mfc=col if ls == "-" else "white", mec=col, mew=0.8, zorder=3)
        bx.text(E0[-1] / 1.3, y[-1] * dy, lab, fontsize=FSV, color=INK, ha="left", va="center")
    bx.set_xscale("log"); bx.set_yscale("log"); bx.set_xlim(1.6e-2, 3.2e-6); bx.set_ylim(3.0, 1.6e4)
    bx.set_xticks(list(E0)); bx.set_xticklabels(["$10^{-2}$", "$10^{-3}$", "$10^{-4}$"]); bx.minorticks_off(); bx.set_yticks([10, 100, 1000, 10000]); bx.set_yticklabels(["10", "100", "1k", "10k"])
    bx.set_xlabel("Starting probability $\\varepsilon_0$ of the decisive token", fontsize=FS, labelpad=2); bx.set_ylabel("Mean visits until $\\varepsilon\\geq\\frac{1}{2}$", fontsize=FS, labelpad=2)
    for a_ in (ax, bx):
        a_.grid(color=GRID, lw=0.5); a_.set_axisbelow(True); a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False); a_.tick_params(labelsize=FSV, pad=1.5)
    F._head(ax, "a", "Selection waits of order $1/p_0$;\nunit-weight imitation, of order $\\log(1/p_0)$", -0.2)
    F._head(bx, "b", "Token weights that vanish with $\\varepsilon$ wait of\norder $1/\\varepsilon_0$; unit weight does not", -0.2)
    return fig

def overlaps(fig, name):
    """Geometric check: pairs of visible texts in one axes or figure whose boxes overlap, and texts that leave the canvas."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); W, H = fig.get_size_inches() * fig.dpi; bad = []
    T = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    B = [(t, t.get_window_extent(r)) for t in T]
    for i, (t, b) in enumerate(B):
        if b.x0 < -0.5 or b.y0 < -0.5 or b.x1 > W + 0.5 or b.y1 > H + 0.5: bad.append(("outside", t.get_text()[:30]))
        for u, c in B[i + 1:]:
            if b.overlaps(c) and min(b.x1, c.x1) - max(b.x0, c.x0) > 1 and min(b.y1, c.y1) - max(b.y0, c.y0) > 1: bad.append((t.get_text()[:26], u.get_text()[:26]))
    small = sorted({round(t.get_fontsize(), 1) for t in T if t.get_fontsize() < 6.95})
    print(name, "| overlaps or outside:", bad if bad else "none", "| sizes under 7 pt:", small if small else "none")

if __name__ == "__main__":
    VIS = os.path.join(__import__("tempfile").gettempdir(), "vis"); os.makedirs(VIS, exist_ok=True)   # check PNGs go to a scratch folder
    for fn, nm, w in ((fig_lead, "fig_lead_v28.pdf", 3.25), (fig_flag, "fig_flag_v28.pdf", 6.75), (fig_public, "fig_public_v28.pdf", 3.25), (fig_slope, "fig_slope_v28.pdf", 3.25),
                      (fig_waits, "fig_waits_v28.pdf", 6.75), (fig_domains, "fig_domains_v28.pdf", 3.25)):
        fig = fn(); overlaps(fig, nm); fig.savefig(os.path.join(VIS, nm.replace(".pdf", "_check.png")), dpi=170); M.save(fig, nm, w)
