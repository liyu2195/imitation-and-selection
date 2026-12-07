# Proposition 1, checked (Claude for Liang Yue, 6 Dec 2026). CPU, standard library only. Writes paper/res/prop1.json.
#
# 1. Exact arithmetic. A small autoregressive policy over two-token replies with rational probabilities: the first token from a softmax
#    over V1 logits, the second from a softmax over V2 logits that depend on the first. Scores are gradients with respect to all logits,
#    so they are rational, and each identity is checked by enumerating all k-tuples of replies:
#      lemma     E[score | reply in O_y] = (1 - p) grad l,   E[score | reply not in O_y] = -p grad l,   l = log(p / (1 - p))
#      theorem   for coefficients c_i(r) that depend on the rollouts only through the reward vector r:
#                E[sum_i c_i(r) score_i | r] = (sum_i c_i(r) (r_i - p)) grad l          (random coefficient tables)
#      weights   centred advantages ((k-1)/k) p (1-p); leave-one-out baseline p (1-p); one round of rejection sampling (the first reply
#                in O_y is kept) (1 - (1-p)^k)(1 - p); a supervised target o in O_y: score = (1-p) grad l + grad log pi(o | O_y).
#    Advantages divided by the group's standard deviation involve square roots and are checked in floating point, both conventions.
# 2. The weights at k = 8 (peaks, ratios, slopes at p = 0), and the waiting time of a softmax over answers under the expected updates.
# 3. Stored rollouts of the strong 450-step runs that the centred-only runs repeat: mean |advantage| over mixed groups with and without
#    division by the group's standard deviation (half of it, per rollout, is the weight C(r) of the proposition), and the logged gap
#    between the sampler's and the trainer's token log-probabilities (lp_gap) and the share of tokens at the importance cap (over_cap).
import argparse, itertools, json, math, os, random
from fractions import Fraction as F

def simplex(rng, n):
    w = [rng.randint(1, 9) for _ in range(n)]; s = sum(w); return [F(x, s) for x in w]

def instance(rng):
    V1, V2 = rng.randint(2, 3), rng.randint(2, 3)
    p1 = simplex(rng, V1); p2 = [simplex(rng, V2) for _ in range(V1)]
    replies = [(a, b) for a in range(V1) for b in range(V2)]
    prob = {o: p1[o[0]] * p2[o[0]][o[1]] for o in replies}
    dim = V1 + V1 * V2
    def score(o):   # gradient of log prob with respect to the logits of the first token and of the second token given the first
        a, b = o; g = [F(0)] * dim
        for j in range(V1): g[j] = (1 if j == a else 0) - p1[j]
        for j in range(V2): g[V1 + a * V2 + j] = (1 if j == b else 0) - p2[a][j]
        return g
    while True:
        Oy = {o for o in replies if rng.random() < 0.4}
        if 0 < len(Oy) < len(replies): break
    return replies, prob, score, Oy, dim

def vadd(u, v, c=1): return [x + c * y for x, y in zip(u, v)]

def check(seed, k):
    rng = random.Random(seed); replies, prob, score, Oy, dim = instance(rng)
    p = sum(prob[o] for o in Oy); zero = [F(0)] * dim
    gp = zero
    for o in Oy: gp = vadd(gp, score(o), prob[o])             # grad p
    gl = [x / (p * (1 - p)) for x in gp]                       # grad of the log-odds
    hit = zero; miss = zero
    for o in replies:
        if o in Oy: hit = vadd(hit, score(o), prob[o] / p)
        else: miss = vadd(miss, score(o), prob[o] / (1 - p))
    assert hit == [(1 - p) * x for x in gl] and miss == [-p * x for x in gl], "lemma"
    for o in Oy:    # supervised target: score = (1 - p) grad l + grad log pi(o | O_y), the last term with mean zero over pi(. | O_y)
        cond = vadd(score(o), [(1 - p) * x for x in gl], -1)
        ref = vadd(score(o), [x / p for x in gp], -1); assert cond == ref
    table = {r: [F(rng.randint(-5, 5), rng.randint(1, 4)) for _ in range(k)] for r in itertools.product((0, 1), repeat=k)}
    def cen(r): m = sum(r); return [F(x) - F(m, k) for x in r]
    def loo(r): m = sum(r); return [F(x) - F(m - x, k - 1) for x in r]
    def rs(r):
        c = [F(0)] * k
        if 1 in r: c[r.index(1)] = F(1)
        return c
    rules = dict(random=lambda r: table[r], centred=cen, leave_one_out=loo, rejection=rs)
    tot = {n: zero for n in rules}; cond = {n: {} for n in rules}; pr = {}
    for tup in itertools.product(replies, repeat=k):
        w = F(1)
        for o in tup: w *= prob[o]
        r = tuple(1 if o in Oy else 0 for o in tup); pr[r] = pr.get(r, F(0)) + w
        S = [score(o) for o in tup]
        for n, rule in rules.items():
            c = rule(r); g = zero
            for ci, si in zip(c, S):
                if ci: g = vadd(g, si, ci)
            tot[n] = vadd(tot[n], g, w); cond[n][r] = vadd(cond[n].get(r, zero), g, w)
    for n, rule in rules.items():
        for r, v in cond[n].items():
            c = rule(r); coef = sum(ci * (ri - p) for ci, ri in zip(c, r))
            assert [x / pr[r] for x in v] == [coef * x for x in gl], ("theorem", n, r)
            if n in ("centred", "leave_one_out"):   # advantages sum to zero: the coefficient is the hits' total, half the total absolute advantage
                assert coef == sum(ci for ci, ri in zip(c, r) if ri) == sum(abs(ci) for ci in c) / 2 and coef >= 0
    assert [x / k for x in tot["centred"]] == [F(k - 1, k) * p * (1 - p) * x for x in gl], "centred weight"
    assert [x / k for x in tot["leave_one_out"]] == [p * (1 - p) * x for x in gl], "leave-one-out weight"
    assert tot["rejection"] == [(1 - (1 - p) ** k) * (1 - p) * x for x in gl], "rejection-sampling weight"
    for ddof in (0, 1):   # standardised: given m hits the centred sum is (m (k - m) / k) grad l; divide by the group's standard deviation
        wstd = sum(math.comb(k, m) * float(p) ** m * float(1 - p) ** (k - m) * (m * (k - m) / k) / math.sqrt(m * (k - m) / (k * (k - ddof)))
                   for m in range(1, k)) / k
        assert abs(wstd - w_std(float(p), k, ddof)) < 1e-12

def w_cen(p, k): return (k - 1) / k * p * (1 - p)
def w_std(p, k, ddof): return sum(math.comb(k, m) * p ** m * (1 - p) ** (k - m) * math.sqrt(m * (k - m)) for m in range(1, k)) / k * math.sqrt((k - ddof) / k)
def w_rs(p, k): return (1 - (1 - p) ** k) * (1 - p)

def waiting(seed, p0, m=5, dt=1e-3):
    # softmax over m answers; time for the label's probability to go from p0 to 1/2 under the expected update (learning rate 1):
    # a supervised target (z' = e_y - pi) and the policy gradient with a leave-one-out baseline (z' = p (1 - p) grad l = grad p).
    rng = random.Random(seed); out = {}
    for name in ("supervised", "policy_gradient"):
        z = [rng.uniform(-1, 1) for _ in range(m)]; rest = math.log(sum(math.exp(x) for x in z[1:])); z[0] = math.log(p0 / (1 - p0)) + rest; t = 0.0
        while True:
            s = sum(math.exp(x) for x in z); pi = [math.exp(x) / s for x in z]; p = pi[0]
            if p >= 0.5: break
            g = [(1 if j == 0 else 0) - pi[j] for j in range(m)]            # grad log p
            if name == "policy_gradient": g = [p * x for x in g]            # grad p
            z = [x + dt * y for x, y in zip(z, g)]; t += dt
        out[name] = t
    l0 = math.log((1 - p0) / p0); I = 1 / p0 - 1 / (1 - p0) + 2 * l0
    assert l0 / 2 - 0.01 <= out["supervised"] <= 2 * l0 + 0.01 and I / 2 - 0.01 <= out["policy_gradient"] <= I + 0.01, (p0, out, l0, I)
    return dict(p0=p0, supervised=round(out["supervised"], 2), policy_gradient=round(out["policy_gradient"], 1), log_odds=round(l0, 2), integral=round(I, 1))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="paper/res/prop1.json"); ap.add_argument("--runs_dir", default="res/runs")
    ap.add_argument("--runs", default="q15_tQa_grpo2_lr1e-4b0steps450,q15_tQb_grpo2_lr1e-4b0steps450"); a = ap.parse_args()
    n = 0
    for k in (2, 3, 4):
        for seed in range(40 if k < 4 else 12): check(1000 * k + seed, k); n += 1
    k = 8; grid = [i / 4000 for i in range(1, 4000)]
    peak = lambda f: max(grid, key=f)
    prs = 1 - (k + 1) ** (-1 / k); assert abs(peak(lambda p: w_rs(p, k)) - prs) < 3e-4 and abs(peak(lambda p: w_cen(p, k)) - 0.5) < 1e-9 and abs(peak(lambda p: w_std(p, k, 1)) - 0.5) < 1e-9
    rat = {}
    for ddof, nm in ((1, "sample"), (0, "population")):
        rt = [w_std(p, k, ddof) / w_cen(p, k) for p in grid]; lim = k / math.sqrt(k - 1) * math.sqrt((k - ddof) / k)
        assert abs(min(rt) - w_std(0.5, k, ddof) / w_cen(0.5, k)) < 1e-12 and max(rt) < lim and lim - max(rt) < 0.01     # smallest at 1/2, largest toward 0 and 1
        half = len(grid) // 2; assert all(rt[i] > rt[i + 1] for i in range(half)) and all(rt[i] < rt[i + 1] for i in range(half, len(rt) - 1))   # monotone away from 1/2
        rat[nm] = dict(at_half=round(min(rt), 4), limit=round(lim, 4))
    assert abs(rat["sample"]["limit"] - math.sqrt(k)) < 1e-4
    for p in grid:   # every sampling weight is at most k p; the standardised one at most sqrt((k-1)/k) sqrt(p (1-p))
        assert w_rs(p, k) <= k * p and w_cen(p, k) <= p and w_std(p, k, 0) <= math.sqrt(k - 1) * p + 1e-12 and w_std(p, k, 0) <= math.sqrt((k - 1) / k * p * (1 - p)) + 1e-12
    out = dict(exact=dict(instances=n, k=[2, 3, 4]), k=k,
               rs=dict(peak=round(prs, 4), peak_of_16=round(16 * prs, 2), w_peak=round(w_rs(prs, k), 4),
                       rel_to_peak={str(j): round(w_rs(j / 16, k) / w_rs(prs, k), 4) for j in range(1, 13)}),
               ratio_std_over_centred=rat,
               slope_at_zero=dict(centred=round((k - 1) / k, 4), standardised_sample=round((k - 1) / math.sqrt(k), 4), standardised_population=round(math.sqrt(k - 1), 4), rejection=k),
               w_at_half=dict(centred=round(w_cen(0.5, k), 4), standardised_sample=round(w_std(0.5, k, 1), 4)),
               curves=dict(p=[i / 200 for i in range(201)], supervised=[round(1 - i / 200, 5) for i in range(201)], rejection=[round(w_rs(i / 200, k), 5) for i in range(201)],
                           centred=[round(w_cen(i / 200, k), 5) for i in range(201)], standardised_sample=[round(w_std(i / 200, k, 1), 5) if 0 < i < 200 else 0.0 for i in range(201)]),
               waiting=[waiting(7, p0) for p0 in (0.1, 0.01, 0.001)])
    # stored rollouts
    s = c = mixed = groups = 0; gap = []; cap = []; used = []
    for run in a.runs.split(","):
        f = os.path.join(a.runs_dir, run, "grpo", "samples.jsonl")
        if not os.path.exists(f): continue
        used.append(run)
        for line in open(f):
            r = json.loads(line)["r"]; groups += 1
            if len(r) != k: continue
            m = int(round(sum(r)))
            if 0 < m < k: mixed += 1; c += 2 * m * (k - m) / k ** 2; s += 2 * math.sqrt(m * (k - m) * (k - 1) / k) / k
        for line in open(os.path.join(a.runs_dir, run, "grpo", "train_log.jsonl")):
            x = json.loads(line)
            if "lp_gap" in x: gap.append(x["lp_gap"]); cap.append(x["over_cap"])
    if used:
        out["stored"] = dict(runs=used, groups=groups, mixed_groups=mixed, mean_abs_adv_standardised=round(s / mixed, 4), mean_abs_adv_centred=round(c / mixed, 4),
                             ratio=round(s / c, 4), lp_gap_mean=round(sum(gap) / len(gap), 5), over_cap_max=round(max(cap), 6), steps=len(gap))
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"exact: lemma, conditional theorem and weights hold on {n} random instances (k = 2, 3, 4)")
    print("k = 8:", json.dumps({x: out[x] for x in ("ratio_std_over_centred", "slope_at_zero", "w_at_half", "waiting")}), "rs", json.dumps({x: out["rs"][x] for x in ("peak", "peak_of_16", "w_peak")}),
          "rel", out["rs"]["rel_to_peak"])
    print("stored:", json.dumps(out.get("stored")))

if __name__ == "__main__":
    main()
