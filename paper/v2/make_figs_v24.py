# Figures of v2.4 (Claude for Liang Yue, 13 Dec 2026). Run from paper/: python3 v2/make_figs_v24.py
# fig_weight_v24: (a) the weights of Proposition 1 (as fig_weight_v22 a); (b) transfer to held-out variants by the number of the base
#   model's 16 samples that give the wrong answer, relative to answers it never gives (res/fig2b_bins.json from v2/v24_tables.py).
# fig_lead_v24, fig_design_v24, fig_flag_v24: the v2.1 figures with the v2.4 vocabulary (exposed / unexposed student, base model, RL only,
#   base-solved prompts, omission control); the drawing code is the v2.1 code with its label strings replaced, nothing else.
import inspect, math, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figs_v2 as F
from make_figs_v2 import *                      # noqa: F401,F403  (style constants, M, plt)

def fig_weight_v24():
    import json
    P = M.j("prop1.json"); B = json.load(open("res/fig2b_bins.json"))
    fig = plt.figure(figsize=(3.25, 2.05)); ax = fig.add_axes([0.115, 0.205, 0.345, 0.60]); bx = fig.add_axes([0.62, 0.205, 0.37, 0.60])
    series = (("supervised", INK, "Imitation"), ("rejection", AQ, "Rejection sampling"), ("standardised_sample", VIO, "RL")); pp = P["curves"]["p"]
    for ck, col, lab in series: ax.plot([math.sqrt(x) for x in pp], P["curves"][ck], color=col, lw=1.3, solid_capstyle="round")
    ax.text(0.52, 0.90, "Imitation", fontsize=FSV, color=INK, ha="left", va="center"); ax.text(0.455, 0.47, "Rejection\nsampling", fontsize=FSV, color=INK, ha="center", va="center", linespacing=0.95)
    ax.text(0.73, 0.2, "RL", fontsize=FSV, color=INK, ha="center", va="center")
    fx = lambda t: math.sqrt(t / 16.0); ax.set_xlim(-0.04, 1.03); ax.set_xticks([fx(t) for t in (0, 1, 2, 4, 8, 16)]); ax.set_xticklabels(["0", "1", "2", "4", "8", "16"])
    ax.set_ylim(0, 1.04); ax.set_yticks([0, 0.5, 1]); ax.set_ylabel("Weight of one update, $w(p)$", fontsize=FS, labelpad=2); ax.set_xlabel("Samples of 16 giving the answer", fontsize=FS, labelpad=2)
    X = [0, 1, 2, 3, 4]; TL = ["0", "1", "2–3", "4–7", "8+"]
    sty = {"rs1": (AQ, "o", -0.16, "RS, 1 round"), "rs3": ("#1f8a7a", "s", -0.08, "RS, 3 rounds"), "rl_strong_150_4seed": ("#b39ddb", "^", 0.0, "RL, 150 steps"),
           "rl_strong_450_s1": (VIO, "v", 0.08, "RL, 450 steps"), "dsft": (INK, "D", 0.16, "Distillation")}
    bx.axhline(0, color=INK2, lw=0.6)
    for k in B["keys"]:
        col, mk, off, lab = sty[k]; ys = [0.0] + [B["bins"][k][b][0] for b in ("1", "2-3", "4-7", "8+")]
        lo = [0.0] + [B["bins"][k][b][1] for b in ("1", "2-3", "4-7", "8+")]; hi = [0.0] + [B["bins"][k][b][2] for b in ("1", "2-3", "4-7", "8+")]
        xs = [x + off for x in X]; bx.plot(xs, ys, color=col, lw=1.0 if k != "dsft" else 1.3, ls="-" if k != "dsft" else (0, (3, 1.5)), zorder=3)
        for x, y, l_, h_ in zip(xs[1:], ys[1:], lo[1:], hi[1:]): bx.plot([x, x], [l_, h_], color=col, lw=0.6, alpha=0.7, zorder=2)
        bx.scatter(xs, ys, s=10, marker=mk, color=col, edgecolor="white", linewidth=0.3, zorder=4)
    bx.text(4.25, B["bins"]["rl_strong_450_s1"]["8+"][0] + 1.5, "Selection", fontsize=FSV, color=VIO, ha="right", va="bottom")
    bx.text(2.55, -8.5, "Distillation", fontsize=FSV, color=INK, ha="center", va="center")
    bx.set_xticks(X); bx.set_xticklabels(TL); bx.set_xlim(-0.4, 4.4); bx.set_ylim(-14, 40); bx.set_yticks([-10, 0, 10, 20, 30, 40])
    bx.set_xlabel("Base samples of 16 giving\nthe wrong answer", fontsize=FS, labelpad=2, linespacing=0.95); bx.set_ylabel("Transfer vs. never given (points)", fontsize=FS, labelpad=1)
    for a_ in (ax, bx): a_.grid(color=GRID, lw=0.5); a_.set_axisbelow(True); a_.spines["top"].set_visible(False); a_.spines["right"].set_visible(False); a_.tick_params(labelsize=FSV, pad=1.5)
    for x, letter, txt in ((0.005, "a", "One weight, three shapes"), (0.515, "b", "Transfer rises with support")): fig.text(x, 0.985, letter, fontsize=FS + 1.4, fontweight="bold", color=INK, va="top"); fig.text(x + 0.045, 0.98, txt, fontsize=FS, color=INK, va="top")
    return fig

REPL = [("\"Never imitated: \"", "\"RL only: \""), ("\"Never imitated \"", "\"RL only \""), ("(\"Never imitated\",", "(\"RL only\","), ("\"Untrained (no RL)\"", "\"Base model (no RL)\""),
        ("\"Twin \" +", "\"Unexposed \" +"), ("(\"Twin\",", "(\"Unexposed\","), ("\"Removed \" +", "\"Omitted \" +"), ("\"mastered (113)\"", "\"base-solved (113)\""),
        ("Mastered problems (113):\\nexposed \\u25a0 and twin \\u25cf", "Base-solved prompts (113):\\nexposed \\u25a0, unexposed \\u25cf"),
        ("untrained student (points)", "base model (points)"), ("\"Twin\")", "\"Unexposed\")"), ("\"Exposed\\nstudent\"", "\"Exposed\\nstudent\""),
        ("Wrongly demonstrated\\nproblems (2,124)", "Wrongly demonstrated\\nprompts (2,124)"), ("Problems solved (%)", "Prompts solved (%)"),
        ("One problem the student always solved, followed", "One prompt the base model always solved, followed"), ("on new versions of the problem", "on held-out variants of the prompt"), ("of every problem", "of every prompt"),
        ("The 113 the untrained student always solved", "The 113 the base model always solved"), ("All 2,124 wrongly demonstrated problems", "All 2,124 wrongly demonstrated prompts")]

# v2.5: the same terms in Figure 6 (public checkpoints) and appendix Figures 7 and 8 (domains, tasks); only visible strings change
REPL25 = [('label="Reachable: the starting model sometimes gives the key"', 'label="In-support: the starting model sometimes gives the key"'),
          ('label="Alien: it never does"', 'label="Out-of-support: it never does"'),
          ('fig.supxlabel("Transfer of alien labels to new problems (points)"', 'fig.supxlabel("Transfer of out-of-support labels to held-out variants (points)"'),
          ('label="Reachable")', 'label="In-support")'), ('label="Alien")', 'label="Out-of-support")'),
          ('"own\\nproblem"', '"own\\nprompt"'), ('"new\\nfunctions"', '"held-out\\nfunctions"'), ('"(b) Code, alien"', '"(b) Code"'),
          ('save(fig, "fig_tasks.pdf"', 'save(fig, "fig_tasks_v24.pdf"'), ('save(fig, "fig_domains.pdf"', 'save(fig, "fig_domains_v24.pdf"'),
          ('ax.text(-0.12, 1.6, "untrained"', 'ax.text(-0.12, 3.6, "base model"'), ('"removed", GRAY', '"omitted", GRAY'),
          ('"Change in the teacher\'s mistake\\non new problems (points)"', '"Change in the teacher\'s mistake\\non held-out variants (points)"'),
          ('save(fig, "fig_slope.pdf"', 'save(fig, "fig_slope_v24.pdf"')]
def relabel25(fn, mod):
    src = inspect.getsource(fn); n0 = src
    for a, b in REPL25: src = src.replace(a, b)
    name = fn.__name__.replace("_v21", "") + "_v24"; src = src.replace("def " + fn.__name__ + "(", "def " + name + "(", 1)
    ns = dict(vars(mod)); exec(src, ns); return ns[name], src.count("In-support") + src.count("Out-of-support") + src.count("held-out") + src.count("prompt") - (n0.count("In-support") + n0.count("Out-of-support") + n0.count("held-out") + n0.count("prompt"))

def relabel(fn):
    src = inspect.getsource(fn); n0 = src
    for a, b in REPL: src = src.replace(a, b)
    name = fn.__name__.replace("_v21", "_v24"); src = src.replace("def " + fn.__name__ + "(", "def " + name + "(")
    ns = dict(vars(F)); exec(src, ns); return ns[name], n0 != src

if __name__ == "__main__":
    out = {}
    fig = fig_weight_v24(); M.save(fig, "fig_weight_v24.pdf", 3.25); print("fig_weight_v24.pdf")
    for fn, w in ((F.fig_lead_v21, 3.25), (F.fig_design_v21, 3.25), (F.fig_flag_v21, 6.75)):
        g, changed = relabel(fn); fig = g(); nm = fn.__name__.replace("_v21", "_v24") + ".pdf"; M.save(fig, nm, w); print(nm, "relabeled" if changed else "UNCHANGED")
    for fn, mod, w in ((F.fig_public_v21, F, 3.25), (M.fig_tasks, M, 3.25), (M.fig_domains, M, 3.25), (M.fig_slope, M, 3.25)):
        g, n = relabel25(fn, mod); fig = g(); nm = fn.__name__.replace("_v21", "") + "_v24.pdf"
        if fig is not None: M.save(fig, nm, w)                  # fig_tasks and fig_domains save themselves (under the _v24 name)
        print(nm, "replacements", n)
