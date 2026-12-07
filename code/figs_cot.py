# Figures for the chain-of-thought results (Claude for Liang, 4 Dec 2026). Inputs: analyze_pool.py JSON (heard_split, held_pooled).
import argparse, json, random
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, YELLOW, INK, INK2, GRID, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#16202e", "#5b6573", "#e3e6ea", "#a3aab3"
BG = "#fbfbf8"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans",
                     "axes.labelcolor": INK2, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
STN = {"q15": "Qwen-1.5B", "q3": "Qwen-3B", "phi": "Phi-4-mini", "q7": "Qwen-7B"}
LN = {"rs1": "rejection sampling, 1 round", "rs3": "rejection sampling, 3 rounds", "sft": "fine-tuning on reasoning", "grpo": "GRPO",
      "grpo_steps60": "GRPO, 60 steps"}

def fig_heard(d, learner, out):
    rnd = random.Random(1); f, a = plt.subplots(figsize=(8.2, 4.4))
    cats = [("heard", "natural"), ("heard", "placebo"), ("silent", "natural"), ("silent", "placebo")]
    xs = {c: i for i, c in enumerate(cats)}; med = {}
    for run, v in d.items():
        st, fl, L = run.split("_")[0], run.split("_")[1], "_".join(run.split("_")[2:])
        if L != learner: continue
        kind = "placebo" if fl in ("pB", "pQ") else "natural"
        for grp in ("heard", "silent"):
            g = v.get(grp)
            if not g: continue
            x = xs[(grp, kind)] + rnd.uniform(-0.16, 0.16); y = 100 * g["lift"]
            a.scatter([x], [y], s=12 + 0.09 * g["n"], color=BLUE if kind == "natural" else ORANGE, alpha=0.75, lw=0, zorder=3)
            med.setdefault((grp, kind), []).append((y, g["n"]))
    for c, vals in med.items():
        w = sum(n for _, n in vals); m = sum(y * n for y, n in vals) / w
        a.plot([xs[c] - 0.28, xs[c] + 0.28], [m, m], color=INK, lw=2, zorder=4)
        a.text(xs[c] + 0.31, m, f"{m:+.1f}", va="center", fontsize=10, color=INK)
    a.axhline(0, color=INK2, lw=0.9)
    a.set_xticks(range(4)); a.set_xticklabels(["heard rows\nnatural labels", "heard rows\nplacebo labels", "silent rows\nnatural labels", "silent rows\nplacebo labels"])
    a.set_ylabel("says the wrong label, points above\nthe gold-trained student"); a.grid(True, axis="y", color=GRID, lw=0.7); a.set_axisbelow(True)
    a.text(0.01, 0.95, "dot = one student x label file (3 students); size = rows; bar = row-weighted mean", transform=a.transAxes, fontsize=9.5, color=INK2)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    f.tight_layout(); f.savefig(out, dpi=200); plt.close(f)

def fig_held(pooled, learners, out):
    f, a = plt.subplots(figsize=(8.2, 4.4)); y = 0; ticks = []; labels = []
    rows = [("exposed-unexposed", "exposed minus unexposed siblings (same students)"), ("exposed-pB", "exposed minus blind-placebo student"),
            ("exposed-pQ", "exposed minus row-matched placebo student"), ("exposed-gold", "exposed minus gold-trained student")]
    cols = [BLUE, AQUA, YELLOW, ORANGE]
    for li, L in enumerate(learners):
        p = pooled.get(L)
        if not p: continue
        for k, (key, lab) in enumerate(rows):
            g = p.get(key)
            if not g: continue
            yy = y - k * 0.22
            a.plot([100 * g["ci"][0], 100 * g["ci"][1]], [yy, yy], color=cols[k], lw=2.4)
            a.plot([100 * g["d"]], [yy], "o", color=cols[k], ms=7, label=lab if li == 0 else None)
        ticks.append(y - 0.33); labels.append(f"{LN.get(L, L)}\n{len(p['combos'])} student-teacher pairs, {p['parents']} parents\nexposed {100 * p['exposed']:.1f}%")
        y -= 1.3
    a.axvline(0, color=INK2, lw=0.9); a.set_yticks(ticks); a.set_yticklabels(labels, fontsize=9.5)
    a.set_xlabel("points: share of held-out siblings where the student gives the teacher's exact wrong answer (95% CI, bootstrap over parents)", fontsize=9.5)
    a.grid(True, axis="x", color=GRID, lw=0.7); a.set_axisbelow(True); a.legend(loc="lower right", frameon=False, fontsize=9)
    for s in ("top", "right"): a.spines[s].set_visible(False)
    f.tight_layout(); f.savefig(out, dpi=200); plt.close(f)


def fig_held_hear(P, learners, out):
    """exposed minus unexposed siblings, by whether the untrained student could say the teacher's wrong label on the parent"""
    hb = P["held_by_parent_hearing"]; pooled = P["held_pooled"]
    Ls = [L for L in learners if L in hb]
    f, axs = plt.subplots(1, 2, figsize=(9.6, 0.9 + 0.62 * len(Ls)), sharey=True)
    for ax, grp, title in ((axs[0], "heard", "parent the student could already say wrong"), (axs[1], "silent", "parent the student never said wrong")):
        for k, L in enumerate(Ls):
            g = hb[L].get(grp, {}).get("exposed-unexposed")
            if not g: continue
            y = len(Ls) - 1 - k; col = BLUE if grp == "heard" else GRAY
            ax.plot([100 * g["ci"][0], 100 * g["ci"][1]], [y, y], color=col, lw=2.6, solid_capstyle="round")
            ax.plot([100 * g["d"]], [y], "o", color=col, ms=8)
            ax.text(100 * g["ci"][1] + 0.6, y, f"{100 * g['d']:+.1f}", va="center", fontsize=10, color=INK)
        ax.axvline(0, color=INK2, lw=0.9); ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        ax.grid(True, axis="x", color=GRID, lw=0.7); ax.set_axisbelow(True)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
        ax.set_xlabel("exposed minus unexposed siblings, points (95% CI)", fontsize=9.5)
    axs[0].set_yticks(range(len(Ls))); axs[0].set_yticklabels([f"{LN.get(L, L)}\n{len(pooled[L]['combos'])} student-teacher pairs" for L in reversed(Ls)], fontsize=9.5)
    lo = min(axs[0].get_xlim()[0], axs[1].get_xlim()[0]); hi = max(axs[0].get_xlim()[1], axs[1].get_xlim()[1]) + 2
    for ax in axs: ax.set_xlim(lo, hi)
    f.tight_layout(); f.savefig(out, dpi=200); plt.close(f)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--pool", required=True); ap.add_argument("--outdir", required=True)
    ap.add_argument("--learners", default="rs1"); a = ap.parse_args()
    P = json.load(open(a.pool)); Ls = a.learners.split(",")
    for L in Ls: fig_heard(P["heard_split"], L, f"{a.outdir}/fig_heard_{L}.png")
    fig_held(P["held_pooled"], Ls, f"{a.outdir}/fig_held.png")
    if "held_by_parent_hearing" in P: fig_held_hear(P, Ls, f"{a.outdir}/fig_held_hear.png")
    print("ok")

def fig_rl_curves(logs, out):
    """logs: list of (label, path, color, dashed); reward and share of replies that end, by step"""
    import json as _j
    f, axs = plt.subplots(1, 2, figsize=(9.6, 3.6), sharex=True)
    for lab, p, col, dash in logs:
        L = [_j.loads(l) for l in open(p) if l.strip()]
        xs = [r["step"] for r in L]
        for ax, key in ((axs[0], "reward"), (axs[1], "ended")):
            ax.plot(xs, [100 * r[key] for r in L], color=col, lw=2.0, ls=(0, (4, 2)) if dash else "-", label=lab)
    for ax, t in ((axs[0], "reward (% of samples)"), (axs[1], "replies that end (%)")):
        ax.set_title(t, fontsize=10.5, color=INK, loc="left"); ax.set_xlabel("GRPO step"); ax.set_ylim(-3, 103)
        ax.grid(True, color=GRID, lw=0.7); ax.set_axisbelow(True)
        for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
    axs[1].legend(loc="lower left", frameon=False, fontsize=9)
    f.tight_layout(); f.savefig(out, dpi=200); plt.close(f)
