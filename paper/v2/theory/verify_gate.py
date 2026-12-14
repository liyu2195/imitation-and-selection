# Checks every identity of gate_theory.tex in exact arithmetic and every bound by simulation (Claude for Liang Yue, 13 Dec 2026).
# Usage: python3 paper/v2/theory/verify_gate.py --out paper/v2/theory/verify_gate.json   (from the repository root; CPU, about 2 minutes)
# A: group identities, the mixing probability m_k and its bounds, the jump sizes of Lemma 1, the exact waiting times of Theorem 2(d) (sympy).
# B: the identity of Theorem 3(a), proportionality (X_C = X_W = 0) and the coefficient measure of importance-weighted estimators, on random
#    rational policies (fractions.Fraction, every k-tuple enumerated).
# C: Theorem 1 on a shared-parameter softmax model with Adam, token-count normalization and a KL term: runs A and B with common random
#    numbers are bitwise equal up to the first mixed group of the problem and differ right after it.
# D: Theorem 2(a)-(c) bounds by Monte Carlo in the jump model.  E: Theorem 3(c)-(d) in the decisive-token model (tabular softmax at h*).
# F (v4): the hitting lemma for jumps of either sign, the four-output instance, and the finite-horizon background (note v4 numbering:
#    Lemma 2 = lem:hit; Theorem 2(c),(e),(f) = the old Theorem 3(b),(c),(d); Theorem 2(d) = the old Theorem 2(d) over a finite horizon).
import argparse, itertools, json, math, random
from fractions import Fraction as Fr
import numpy as np
import sympy as sp

R = {}
def rec(name, ok, **kw):
    R[name] = dict(ok=bool(ok), **kw); print(("PASS " if ok else "FAIL ") + name, {k: v for k, v in kw.items() if not isinstance(v, (list, dict))})

# ---------------------------------------------------------------- A
def part_a():
    p = sp.symbols("p", positive=True)
    for k in range(2, 17):
        m = 1 - p**k - (1 - p)**k
        grid = [Fr(j, 400) for j in range(0, 401)]
        mk = lambda x: 1 - x**k - (1 - x)**k
        ok1 = all(mk(x) <= k * min(x, 1 - x) for x in grid)
        half = [x for x in grid if x <= Fr(1, 2)]
        ok2 = all(mk(half[j + 1]) >= mk(half[j]) for j in range(len(half) - 1))                       # increasing on [0, 1/2]
        ck = 2 * (1 - Fr(2) ** (1 - k)); ok3 = all(mk(x) >= ck * x for x in half)                     # m_k(p) >= 2(1-2^{1-k}) p
        d2 = sp.diff(m, p, 2); ok4 = all(d2.subs(p, sp.Rational(x.numerator, x.denominator)) < 0 for x in half[1:])
        ok5 = all(mk(half[j + 1]) / half[j + 1] <= mk(half[j]) / half[j] for j in range(1, len(half) - 1))
        rec(f"A1_mk_bounds_k{k}", ok1 and ok2 and ok3 and ok4 and ok5)
    # group expectations with centered advantages, exact in p, by enumerating M ~ Bin(k, p)
    for k in (2, 3, 4, 8):
        nuC = sum(sp.binomial(k, M) * p**M * (1 - p)**(k - M) * M * (1 - sp.Rational(M, k)) for M in range(k + 1))
        nuW = sum(sp.binomial(k, M) * p**M * (1 - p)**(k - M) * (k - M) * (-sp.Rational(M, k)) for M in range(k + 1))
        drift = sp.simplify((1 - p) * nuC - p * nuW)
        rec(f"A2_centered_k{k}", sp.simplify(nuC - (k - 1) * p * (1 - p)) == 0 and sp.simplify(nuW + (k - 1) * p * (1 - p)) == 0
            and sp.simplify(drift - (k - 1) * p * (1 - p)) == 0)
        Es = sum(sp.binomial(k, M) * p**M * (1 - p)**(k - M) * sp.sqrt(M * (k - M)) for M in range(1, k))
        lead = sp.limit(Es / p, p, 0)
        rec(f"A2_standardized_small_p_k{k}", sp.simplify(lead - k * sp.sqrt(k - 1)) == 0, lead=str(lead))
    # Lemma 1: jump sizes for every M
    pp = sp.symbols("pp")
    for k in (2, 4, 8):
        ok = True
        for M in range(1, k):
            ap, am = 1 - sp.Rational(M, k), -sp.Rational(M, k)
            s = sp.sqrt(sp.Rational(M, k) * (1 - sp.Rational(M, k)))
            cen = sp.simplify(M * ap * (1 - pp) - (k - M) * am * pp)
            std = sp.simplify(M * (ap / s) * (1 - pp) - (k - M) * (am / s) * pp)
            ok &= sp.simplify(cen - sp.Rational(M * (k - M), k)) == 0 and sp.simplify(std - sp.sqrt(M * (k - M))) == 0
        rec(f"A3_lemma_jump_k{k}", ok)
    # Theorem 2(d): exact times and partial fractions
    p0 = sp.symbols("p0", positive=True)
    pf1 = sp.simplify(1 / (p**2 * (1 - p)**2) - (1 / p**2 + 2 / p + 1 / (1 - p)**2 + 2 / (1 - p)))
    pf2 = sp.simplify(1 / (p * (1 - p)**2) - (1 / p + 1 / (1 - p) + 1 / (1 - p)**2))
    ok = pf1 == 0 and pf2 == 0
    for x in (sp.Rational(1, 10), sp.Rational(1, 100), sp.Rational(1, 1000), sp.Rational(3, 7)):
        t_rl = sp.integrate(1 / (p**2 * (1 - p)**2), (p, x, sp.Rational(1, 2)))
        f_rl = 1 / x - 1 / (1 - x) + 2 * sp.log((1 - x) / x)
        t_sft = sp.integrate(1 / (p * (1 - p)**2), (p, x, sp.Rational(1, 2)))
        f_sft = sp.log((1 - x) / x) + 2 - 1 / (1 - x)
        ok &= abs(float(t_rl - f_rl)) < 1e-9 and abs(float(t_sft - f_sft)) < 1e-9
    rec("A4_exact_waiting_times", ok, ratio_at_1e3=float((1000 - 1 / sp.Rational(999, 1000) + 2 * sp.log(999)) / (sp.log(999) + 2 - sp.Rational(1000, 999))))

# ---------------------------------------------------------------- B
def rat_policy(n_out, d, rng):
    """pi_theta(o) = s_o(theta) / sum s, s_o = 1 + sum_d c_od (theta_d + b_od)^2 with positive rational c, b: rational gradients"""
    c = [[Fr(rng.randint(1, 9), rng.randint(1, 5)) for _ in range(d)] for _ in range(n_out)]
    b = [[Fr(rng.randint(-5, 5), rng.randint(1, 4)) for _ in range(d)] for _ in range(n_out)]
    def s(th): return [1 + sum(c[o][j] * (th[j] + b[o][j]) ** 2 for j in range(d)) for o in range(n_out)]
    def ds(th): return [[2 * c[o][j] * (th[j] + b[o][j]) for j in range(d)] for o in range(n_out)]
    return s, ds

def part_b(trials=40, seed=7):
    rng = random.Random(seed); ok_id = ok_xc = ok_is = ok_capC = True; n_checked = n_bind = n_broken = 0
    for t in range(trials):
        n_out, d = rng.randint(3, 6), rng.randint(1, 3)
        s, ds = rat_policy(n_out, d, rng); th = [Fr(rng.randint(-6, 6), rng.randint(1, 3)) for _ in range(d)]
        S, dS = s(th), ds(th); Z = sum(S); pi = [x / Z for x in S]
        dZ = [sum(dS[o][j] for o in range(n_out)) for j in range(d)]
        glog = [[dS[o][j] / S[o] - dZ[j] / Z for j in range(d)] for o in range(n_out)]            # grad log pi(o)
        Cset = set(rng.sample(range(n_out), rng.randint(1, n_out - 1))); W = [o for o in range(n_out) if o not in Cset]
        p = sum(pi[o] for o in Cset)
        gp = [sum(pi[o] * glog[o][j] for o in Cset) for j in range(d)]                              # grad p
        gl = [gp[j] / (p * (1 - p)) for j in range(d)]                                              # grad logit p
        dot = lambda u, v: sum(a * b for a, b in zip(u, v)); n2 = dot(gl, gl)
        gC = lambda o: [glog[o][j] - gp[j] / p for j in range(d)]                                   # grad log pi(o|C)
        gW = lambda o: [glog[o][j] + gp[j] / (1 - p) for j in range(d)]                             # grad log pi(o|W)
        nu = [Fr(rng.randint(-7, 7), rng.randint(1, 4)) for _ in range(n_out)]
        lhs = sum(nu[o] * dot(gl, glog[o]) for o in range(n_out))
        nuC, nuW = sum(nu[o] for o in Cset), sum(nu[o] for o in W)
        XC = sum(nu[o] * dot(gl, gC(o)) for o in Cset); XW = sum(nu[o] * dot(gl, gW(o)) for o in W)
        ok_id &= lhs == n2 * ((1 - p) * nuC - p * nuW) + XC + XW
        cc = Fr(rng.randint(1, 5), 3)
        ok_xc &= sum(cc * pi[o] * dot(gl, gC(o)) for o in Cset) == 0 and sum(cc * pi[o] * dot(gl, gW(o)) for o in W) == 0
        # importance-weighted group estimator from a fixed sampler mu, centered advantages on mu's group, k-tuples enumerated
        if t < 25:
            k = rng.randint(2, 3); mu = [Fr(rng.randint(1, 6)) for _ in range(n_out)]; zm = sum(mu); mu = [x / zm for x in mu]
            nu_is = [Fr(0)] * n_out; nu_capC = [Fr(0)] * n_out; nu_capAll = [Fr(0)] * n_out; cap = Fr(1)
            for tup in itertools.product(range(n_out), repeat=k):
                pr = Fr(1)
                for o in tup: pr *= mu[o]
                Rw = [1 if o in Cset else 0 for o in tup]; Mm = sum(Rw)
                for j, o in enumerate(tup):
                    A = Rw[j] - Fr(Mm, k); w_ = pi[o] / mu[o]; nu_is[o] += pr * w_ * A
                    nu_capC[o] += pr * (min(w_, cap) if o in Cset else w_) * A; nu_capAll[o] += pr * min(w_, cap) * A
            ratios_C = {nu_is[o] / pi[o] for o in Cset}; ratios_W = {nu_is[o] / pi[o] for o in W}
            ok_is &= len(ratios_C) == 1 and len(ratios_W) == 1; n_checked += 1
            # Theorem 3(b) with capped ratios: capping on accepted outputs keeps the rejected weights proportional to pi (X_W = 0) and
            # |nu| <= K pi on C; capping on rejected outputs breaks proportionality on W wherever a cap binds there
            ok_capC &= len({nu_capC[o] / pi[o] for o in W}) == 1 and all(abs(nu_capC[o]) <= k * pi[o] for o in Cset)
            if any(pi[o] / mu[o] > cap for o in W) and len(W) > 1:
                n_bind += 1; n_broken += len({nu_capAll[o] / pi[o] for o in W}) > 1
    rec("B3_IS_coefficients_proportional_to_pi", ok_is, trials=n_checked)
    rec("B4a_cap_on_accepted_keeps_W_proportional", ok_capC, trials=n_checked)
    rec("B4b_cap_on_rejected_breaks_W_proportionality", n_broken > 0, trials_cap_binds_on_W=n_bind, broken=n_broken)
    # B4c: an exact instance where capping on rejected outputs makes the drift not O(p). Tabular softmax over one accepted output c and
    # two rejected outputs w1, w2 with pi = (p, (1-p) 3/4, (1-p) 1/4); sampler mu = (1/2, 1/4, 1/4); advantages +1 / -1; cap 1.
    # Gradients in the logits z: grad l = (1, -a, -(1-a)); grad log pi(w1 | W) = (0, 1-a, -(1-a)); grad log pi(w2 | W) = (0, -a, a).
    a_, mu_ = Fr(3, 4), (Fr(1, 2), Fr(1, 4), Fr(1, 4)); gl3 = (Fr(1), -a_, -(1 - a_)); n23 = sum(x * x for x in gl3)
    gw = ((Fr(0), 1 - a_, -(1 - a_)), (Fr(0), -a_, a_)); dot3 = lambda u, v: sum(x * y for x, y in zip(u, v)); tab = {}
    ok_c = True
    for pp in (Fr(1, 10), Fr(1, 100), Fr(1, 1000)):
        piw = ((1 - pp) * a_, (1 - pp) * (1 - a_))
        for nm, capW in (("cap_on_accepted", False), ("cap_on_all", True)):
            nuc = min(pp, mu_[0])                                        # capped ratio on c times mu(c), advantage +1
            nuw = [-(min(piw[j], mu_[j + 1]) if capW else piw[j]) for j in range(2)]
            drift = n23 * ((1 - pp) * nuc - pp * sum(nuw)) + sum(nuw[j] * dot3(gl3, gw[j]) for j in range(2))   # X_C = 0: C is one output
            tab[f"p={pp}_{nm}"] = float(drift / pp)
            if not capW: ok_c &= abs(drift) <= 2 * pp * n23           # Theorem 3(b) with K = 1, G = 0
    ok_c &= abs(tab["p=1/1000_cap_on_all"]) > 50 * abs(tab["p=1/10_cap_on_all"]) / 10   # drift / p grows like 1/p when W is capped
    rec("B4c_counterexample_cap_on_rejected", ok_c, drift_over_p=tab)
    rec("B1_identity_thm3a", ok_id, trials=trials); rec("B2_proportional_XC_XW_zero", ok_xc, trials=trials)

# ---------------------------------------------------------------- C
def grpo_run(feat, ans_ok, i_off, T, seed, k=8, batch=6, lr=0.05, std=True, kl=0.01):
    """shared-parameter softmax over answers; GRPO with Adam; token-count normalization; KL to the start on rollouts.
    i_off: problem whose verifier is replaced by the constant 0 (None for run A). Returns parameter history and first mixed step of i."""
    N, A_, d = feat.shape; rng = np.random.default_rng(seed)
    th = np.zeros(d); th0 = th.copy(); m1 = np.zeros(d); m2 = np.zeros(d); hist = [th.copy()]
    for t in range(1, T + 1):
        B = rng.choice(N, size=batch, replace=False)
        g = np.zeros(d); ntok = 0.0; mixed = {}
        for j in B:
            z = feat[j] @ th; pi = np.exp(z - z.max()); pi /= pi.sum()
            u = rng.random(k); o = np.minimum(np.searchsorted(np.cumsum(pi), u), A_ - 1); lens = 1.0 + rng.integers(1, 30, size=k)
            r_true = ans_ok[j][o].astype(float); r = np.zeros(k) if j == i_off else r_true
            mixed[int(j)] = 0 < r_true.sum() < k
            adv = r - r.mean()
            if std: adv = adv / (r.std() + 1e-4)
            z0 = feat[j] @ th0; pi0 = np.exp(z0 - z0.max()); pi0 /= pi0.sum()
            for l in range(k):
                gl = feat[j][o[l]] - pi @ feat[j]
                g += (adv[l] - kl * (np.log(pi[o[l]]) - np.log(pi0[o[l]]))) * gl * lens[l]; ntok += lens[l]
        g /= ntok
        m1 = 0.9 * m1 + 0.1 * g; m2 = 0.999 * m2 + 0.001 * g * g
        th = th + lr * (m1 / (1 - 0.9**t)) / (np.sqrt(m2 / (1 - 0.999**t)) + 1e-8); hist.append(th.copy())
        yield t, B, mixed, th

def part_c(n_problems=30, n_ans=6, d=12, T=120, seeds=5):
    ok_all = True; n_pairs = n_open = 0
    for sd in range(seeds):
        rs = np.random.default_rng(100 + sd); feat = rs.normal(size=(n_problems, n_ans, d))
        ans_ok = np.zeros((n_problems, n_ans), bool); ans_ok[np.arange(n_problems), rs.integers(0, n_ans, n_problems)] = True
        for i in range(0, n_problems, 3):
            A = list(grpo_run(feat, ans_ok, None, T, 1000 + sd)); Bh = list(grpo_run(feat, ans_ok, i, T, 1000 + sd))
            tau = next((t for t, Bt, mx, _ in A if i in mx and mx[i]), None)     # first step whose group of i is mixed in run A
            last_equal = T if tau is None else tau - 1                              # updates 1..tau-1 coincide, so theta_tau coincides
            same = all(np.array_equal(A[t - 1][3], Bh[t - 1][3]) for t in range(1, last_equal + 1))
            differs_after = tau is None or not np.array_equal(A[tau - 1][3], Bh[tau - 1][3])   # the update at tau knows r_i
            ok_all &= same and differs_after; n_pairs += 1; n_open += tau is not None
    rec("C1_coupling_bitwise", ok_all, pairs=n_pairs, opened=n_open)

# ---------------------------------------------------------------- D
def part_d(reps=4000, k=8):
    rng = np.random.default_rng(3); sig = lambda x: 1 / (1 + np.exp(-x)); mk = lambda p: 1 - p**k - (1 - p)**k
    out = {}; ok = True
    for p0 in (0.3, 0.1, 0.03, 0.01):
        l0 = math.log(p0 / (1 - p0)); delta = 0.6
        # (a)/(b): GRPO jump model, J = delta*sqrt(M(k-M))/sqrt(k-1) >= delta on mixed groups, no background
        taus = []
        for _ in range(reps):
            l, v = l0, 0
            while l < 0:
                v += 1; M = rng.binomial(k, sig(l))
                if 0 < M < k: l += delta * math.sqrt(M * (k - M)) / math.sqrt(k - 1)
            taus.append(v)
        Et = float(np.mean(taus)); lo = 1 / mk(p0); N = math.ceil(-l0 / delta)
        hi1 = sum(1 / mk(sig(l0 + n * delta)) for n in range(N)); hi2 = (1 / ((1 - 2 ** (1 - k)) * (1 - math.exp(-delta)))) * (1 - p0) / p0
        ok &= lo <= Et * 1.02 and Et <= hi1 * 1.02 and hi1 <= hi2 + 1e-9
        # (c): remedy, M = 0 visits raise l by delta_I with probability q
        for q in (0.9, 0.3):
            tr = []
            for _ in range(reps // 2):
                l, v = l0, 0
                while l < 0:
                    v += 1; M = rng.binomial(k, sig(l))
                    if 0 < M < k: l += delta * math.sqrt(M * (k - M)) / math.sqrt(k - 1)
                    elif M == 0 and rng.random() < q: l += 0.5
                tr.append(v)
            Er = float(np.mean(tr)); hir = math.ceil(-l0 / min(delta, 0.5)) / (q * (1 - 2 ** (-k))); ok &= Er <= hir * 1.02
            out[f"p0={p0}_remedy_q={q}"] = dict(E=round(Er, 2), bound=round(hir, 2))
        # (a) second statement: drift <= K p with nonnegative increments (an importance-weighted learner): E tau >= (1-2p0)/(K p0)
        K = 2.0; tk = []
        for _ in range(reps // 2):
            l, v = l0, 0
            while l < 0:
                v += 1; pc = sig(l)
                if rng.random() < min(1.0, K * pc / 0.5): l += 0.5               # E[J] = K p exactly while K p <= 0.5
            tk.append(v)
        Ek = float(np.mean(tk)); lok = (1 - 2 * p0) / (K * p0); ok &= Ek >= lok * 0.98
        out[f"p0={p0}_grpo"] = dict(E=round(Et, 2), lower=round(lo, 2), upper=round(hi1, 2), upper_closed=round(hi2, 2))
        out[f"p0={p0}_Kp_learner"] = dict(E=round(Ek, 2), lower=round(lok, 2))
    rec("D1_waiting_time_bounds", ok, table=out)
    R["D1_waiting_time_bounds"]["table"] = out

# ---------------------------------------------------------------- E
def part_e(eta=0.5, m=4, V=6, mu_y=0.6, gamma=0.1, max_visits=200000):
    """decisive context h*: softmax over V tokens, y = 0. Each visit draws m outputs from the sampler; an accepted output (it emits y at
    h*; acceptance afterwards with probability 0.8) adds omega * (e_y - pi) to z_{h*}. Returns visits until pi(y|h*) >= 1/2."""
    rng = np.random.default_rng(11); res = {}; ok = True
    def run(eps0, weight, sampler):
        z = np.zeros(V); z[0] = math.log(eps0 * (V - 1) / (1 - eps0)); v = 0
        while True:
            pi = np.exp(z - z.max()); pi /= pi.sum(); e = pi[0]
            if e >= 0.5: return v
            v += 1
            if v > max_visits: return v
            q_tok = mu_y if sampler == "pi0" else e
            n_acc = rng.binomial(m, q_tok * 0.8)
            for _ in range(n_acc):
                w = weight(e); g = -pi.copy(); g[0] += 1; z = z + eta * w * g
                pi = np.exp(z - z.max()); pi /= pi.sum(); e = pi[0]
    W = {"unweighted": (lambda e: 1.0, "pi0"), "capped_ratio": (lambda e: min(e / mu_y, 2.0), "pi0"),
         "luffy_shaping": (lambda e: gamma * e / (e + gamma) ** 2, "pi0"), "onpolicy_extra": (lambda e: 1.0, "pi")}
    for eps0 in (1e-2, 1e-3, 1e-4):
        lam0 = math.log(eps0 / (1 - eps0))
        for name, (wf, smp) in W.items():
            reps = 30 if name == "unweighted" else 6
            t = float(np.mean([run(eps0, wf, smp) for _ in range(reps)]))
            if name == "capped_ratio": Kc = 1 / mu_y
            elif name == "luffy_shaping": Kc = 1 / gamma
            elif name == "onpolicy_extra": Kc = 1.0
            else: Kc = None
            if Kc is not None:                                   # Theorem 3(c): drift of lambda <= 2 eta m' K eps (m' = expected accepted per visit)
                mprime = m * (mu_y if smp == "pi0" else 1.0) * 0.8
                lower = (math.exp(-lam0) - 1) / (2 * eta * mprime * Kc); ok &= t >= 0.98 * lower; res[f"eps0={eps0}_{name}"] = dict(visits=round(t, 1), lower=round(lower, 1))
            else:                                                # Theorem 3(d): log law, q = P(at least one accepted)
                q = 1 - (1 - mu_y * 0.8) ** m; upper = math.ceil(-lam0 / (eta / 2)) / q; ok &= t <= 1.02 * upper
                res[f"eps0={eps0}_{name}"] = dict(visits=round(t, 1), upper=round(upper, 1))
    rec("E1_decisive_token_laws", ok, table=res); R["E1_decisive_token_laws"]["table"] = res


def part_e2():
    """E2: m suppressed tokens at separate contexts, each emitted with probability s (p0 = s^m), a sampler that emits the accepted output.
    Expected first-order dynamics ds/dt = eta s^a (1 - s)^2 with a = 2 (truncated token ratio), m + 1 (sequence ratio), 1 (unit imitation);
    time to s^m = 1/2 by quadrature. Checks: token time ~ p0^(-1/m), sequence time ~ p0^(-1), imitation logarithmic."""
    from scipy.integrate import quad
    import math
    eta = 0.01; out = {}; ok = True
    for m in (1, 2, 3):
        T = {}
        for s0 in (1e-3, 1e-4):                                                       # p0 = s0^m; small s0 so that the leading term dominates
            p0, s1 = s0 ** m, 0.5 ** (1 / m)
            for nm, a in (("token", 2), ("sequence", m + 1), ("imitation", 1)):
                T[(nm, s0)] = quad(lambda x: 1.0 / (eta * x ** a * (1 - x) ** 2), s0, s1, limit=400, points=[s0 * 10, s0 * 100] if s0 * 100 < s1 else None)[0]
        slope = lambda nm: math.log(T[(nm, 1e-4)] / T[(nm, 1e-3)]) / math.log(10.0 ** m)   # exponent of 1/p0 between s0 = 1e-3 and 1e-4
        e_tok, e_seq = slope("token"), slope("sequence"); r_imi = T[("imitation", 1e-4)] / T[("imitation", 1e-3)]
        ok &= abs(e_tok - 1 / m) < 0.02 and abs(e_seq - 1.0) < 0.02 and r_imi < 2.0
        out[f"m={m}"] = dict(token_exponent=round(e_tok, 4), sequence_exponent=round(e_seq, 4), imitation_time_ratio_s0_1e4_vs_1e3=round(r_imi, 3),
                             visits_at_s0_1e4={k[0]: round(v) for k, v in T.items() if k[1] == 1e-4})
    rec("E2_token_wait_set_by_suppressed_token", ok, table=out); R["E2_token_wait_set_by_suppressed_token"]["table"] = out

# ---------------------------------------------------------------- F (v4, 14 Dec): own-route jumps of either sign, and a finite horizon
def part_f(seed=21):
    """F1: the four-output instance of the 13 Dec review (a step on a rare accepted trace lowers the log-odds), exactly.
    F2: the bounded C^1 potential of Lemma 2(ii), symbolically, and its one-step drift bound on random jump laws.
    F3: Lemma 2(ii) by simulation for a +-1 walk with drift K sigma and second moment V sigma; Lemma 2(iii) exactly.
    F4: the verified samples of a fixed sampler with unbiased sequence-level ratios, on a softmax with two accepted traces and many
        rejected outputs (exact softmax steps): jumps of both signs, and the expected time above the Lemma 2(ii) bound.
    F5: Lemma 2(i) and Theorem 2(d) over a finite horizon with background: GRPO jump model with a background of B over T visits,
        and the expected dynamics with fuel b(t) on [0, T]."""
    rng = np.random.default_rng(seed); sig = lambda x: 1 / (1 + np.exp(-x)); out = {}
    # F1 -------------------------------------------------------------
    p = Fr(9, 20); cC = (Fr(99, 100), Fr(1, 100)); cW = (Fr(1, 2), Fr(1, 2))
    pi = [p * c for c in cC] + [(1 - p) * c for c in cW]
    gl = [(((1 if o < 2 else 0) - p) * pi[o]) / (p * (1 - p)) for o in range(4)]        # d logit p / d z_o for a softmax over the 4 outputs
    ok1 = gl == [cC[0], cC[1], -cW[0], -cW[1]]
    deriv = gl[1] - sum(g * q for g, q in zip(gl, pi))                                    # <grad l, e_{o2} - pi>: a step on log pi(o2)
    rec("F1_signed_jump_instance", ok1 and deriv == Fr(-15609, 100000), derivative=str(deriv), value=float(deriv))
    # F2 -------------------------------------------------------------
    L, b = sp.symbols("L b", real=True); d = sp.symbols("d", positive=True)
    gb = sp.exp(-b) * (1 + d - d * sp.exp(-(b - L) / d))
    ok2 = sp.simplify(gb.subs(L, b) - sp.exp(-b)) == 0 and sp.simplify(sp.diff(gb, L).subs(L, b) + sp.exp(-b)) == 0
    ok2 &= sp.simplify(sp.diff(gb, L, 2) + sp.exp(-b) / d * sp.exp(-(b - L) / d)) == 0
    ok2 &= sp.simplify(sp.limit(gb, L, -sp.oo) - (1 + d) * sp.exp(-b)) == 0
    worst = np.inf; n_laws = 0
    for bb in (-3.0, -7.0):
        for dd in (1.0, 0.5, 0.25):
            g = lambda x: np.where(x >= bb, np.exp(-x), np.exp(-bb) * (1 + dd - dd * np.exp(-(bb - x) / dd)))
            gp = lambda x: np.where(x >= bb, -np.exp(-x), -np.exp(-bb) * np.exp(-(bb - x) / dd))
            xs = np.linspace(bb - 40, 4, 20001); ok2 &= bool(np.all(np.abs(gp(xs)) * sig(xs) <= 1 + 1e-12)) and bool(np.all(g(xs) <= (1 + dd) * np.exp(-bb) + 1e-9))
            for x in np.linspace(bb - 3, min(bb + 3, -1e-3), 61):
                for _ in range(40):
                    K, V = rng.uniform(0.2, 3), rng.uniform(0.2, 3); n = rng.integers(2, 5)
                    J = rng.uniform(-1, 1, n); w = rng.dirichlet(np.ones(n)); m1, m2 = float(w @ J), float(w @ J**2)
                    lam = min(1.0, (K * sig(x) / m1) if m1 > 0 else 1.0, V * sig(x) / m2)          # mix with a point mass at 0
                    drift = lam * float(w @ (g(x + J) - g(x)))
                    worst = min(worst, drift + K + math.e * V / (2 * dd)); n_laws += 1
    ok2 &= worst >= -1e-9
    rec("F2_potential_and_drift_bound", ok2, laws=n_laws, min_slack=round(float(worst), 6))
    # F3 -------------------------------------------------------------
    tab = {}; ok3 = True
    for p0 in (1e-2, 1e-3):
        l0 = math.log(p0 / (1 - p0)); Y0 = (1 - p0) / p0
        for K, V in ((1.0, 1.0), (1.0, 3.0)):
            reps, cap = 4000, 400000; l = np.full(reps, l0); tau = np.zeros(reps, int); alive = np.ones(reps, bool); t = 0
            while alive.any() and t < cap:
                t += 1; s_ = sig(l[alive]); u = rng.random(alive.sum())
                up = u < (V + K) * s_ / 2; dn = (~up) & (u < V * s_)                              # P(+1) = (V+K)s/2, P(-1) = (V-K)s/2
                l[alive] += up.astype(float) - dn.astype(float); tau[alive] = t
                alive[alive] = l[alive] < 0
            Et = float(tau.mean()); lower = (Y0 - 1) / (K + math.e * V / 2); ok3 &= Et >= lower
            T = max(1, int(0.2 * Y0 / (K + math.e * V / 2))); P_T = float(np.mean((tau <= T) & ~alive))
            bnd = min((dl * Y0 + (K + math.e * V / (2 * dl)) * T) / ((1 + dl) * Y0 - 1) for dl in np.linspace(0.01, 1, 100)); ok3 &= P_T <= bnd
            tab[f"p0={p0}_K={K}_V={V}"] = dict(E_tau_capped=round(Et, 1), lower=round(lower, 1), T=T, P_tau_le_T=round(P_T, 4), bound=round(float(bnd), 4), censored=int(alive.sum()))
    ok3 &= sum(n * Fr(1, 2) ** n for n in range(1, 400)) > Fr(2) - Fr(1, 10**100)            # (iii): geometric(1/2) has mean 2
    rec("F3_lemma_signed_walk", ok3, table=tab); R["F3_lemma_signed_walk"]["table"] = tab
    # F4 -------------------------------------------------------------
    nW, eta = 100, 1.0; tab = {}; ok4 = True
    for p0 in (1e-2, 1e-3, 1e-4):
        reps = 300; zC = np.log(np.array([0.99, 0.01]) * p0); zW = np.log(np.full(nW, (1 - p0) / nW))
        Z = np.tile(np.concatenate([zC, zW]), (reps, 1)); tau = np.zeros(reps, int); alive = np.ones(reps, bool); t = 0
        Khat = Vhat = Dhat = 0.0; neg = tot = 0
        def ell(Zs):
            m = Zs.max(1, keepdims=True); e = np.exp(Zs - m); pC = e[:, :2].sum(1) / e.sum(1); return np.log(pC / (1 - pC)), e / e.sum(1, keepdims=True), pC
        while alive.any() and t < 400000:
            t += 1; Za = Z[alive]; l_, P_, pC = ell(Za); Js = []
            for o in (0, 1):                                                                    # pool sampler mu(.|C) = (1/2, 1/2)
                w = P_[:, o] / 0.5                                                              # unbiased: pi(o) / mu(o|C), so nu(o) = pi(o)
                Zn = Za + eta * w[:, None] * (np.eye(Za.shape[1])[o][None, :] - P_)
                Js.append(ell(Zn)[0] - l_)
            Js = np.stack(Js, 1); EJ, EJ2 = Js.mean(1), (Js**2).mean(1); s_ = sig(l_)
            Khat = max(Khat, float((EJ / s_).max())); Vhat = max(Vhat, float((EJ2 / s_).max())); Dhat = max(Dhat, float(np.abs(Js).max()))
            neg += int((Js < 0).sum()); tot += Js.size
            pick = rng.integers(0, 2, alive.sum()); w = P_[np.arange(len(pick)), pick] / 0.5
            Z[alive] = Za + eta * w[:, None] * (np.eye(Za.shape[1])[pick] - P_)
            tau[alive] = t; alive[alive] = ell(Z[alive])[0] < 0
        Et = float(tau.mean()); Y0 = (1 - p0) / p0; lower = (Y0 - 1) / (Khat + math.e * Vhat / 2)
        ok4 &= Dhat <= 1 and Et >= lower and not alive.any()
        tab[f"p0={p0}"] = dict(E_tau=round(Et, 1), lower=round(lower, 1), K=round(Khat, 3), V=round(Vhat, 3), D=round(Dhat, 3), share_negative_jumps=round(neg / tot, 4), E_tau_times_p0=round(Et * p0, 3))
    ok4 &= tab["p0=0.001"]["share_negative_jumps"] > 0 and 0.5 < tab["p0=0.0001"]["E_tau_times_p0"] / tab["p0=0.01"]["E_tau_times_p0"] < 2
    rec("F4_IS_verified_samples_two_traces", ok4, table=tab); R["F4_IS_verified_samples_two_traces"]["table"] = tab
    # F5 -------------------------------------------------------------
    k, delta = 8, 0.3; tab = {}; ok5 = True
    from scipy.stats import binom
    Ms = np.arange(1, k); jump = delta * np.sqrt(Ms * (k - Ms)) / math.sqrt(k - 1)
    grid = np.linspace(-14, 0, 2801); Kj = max(float((binom.pmf(Ms, k, sig(x)) @ jump) / sig(x)) for x in grid)      # E[J | l] <= K sigma(l)
    for p0 in (1e-3, 1e-4):
        l0 = math.log(p0 / (1 - p0))
        for T, B in ((100, 0.5), (400, 1.0), (1600, 1.0)):
            reps = 20000; l = np.full(reps, l0); done = np.zeros(reps, bool)
            for v in range(T):                                                                   # GRPO jump model, background B / T per visit
                M = rng.binomial(k, sig(l)); mixed = (M > 0) & (M < k)
                l = l + np.where(mixed & ~done, delta * np.sqrt(M * (k - M)) / math.sqrt(k - 1), 0.0) + np.where(done, 0.0, B / T)
                done |= l >= 0
            P_T = float(done.mean()); Y = math.exp(-B) * (1 - p0) / p0; bnd = Kj * T / (Y - 1) if Y > 1 else 1.0
            ok5 &= P_T <= bnd + 3 * math.sqrt(max(P_T, 1e-4) / reps)
            tab[f"p0={p0}_T={T}_B={B}"] = dict(P_recover_within_T=round(P_T, 4), bound=round(min(bnd, 1.0), 4), K=round(Kj, 3))
    from scipy.integrate import solve_ivp
    for p0 in (1e-2, 1e-3):
        for H, B in ((2000.0, 1.0), (20000.0, 3.0)):
            cc = 1.0; f = lambda t, y: [cc * sig(y[0]) * (1 - sig(y[0])) + (B / H if t <= H else 0.0)]
            ev = lambda t, y: y[0]; ev.terminal = True; ev.direction = 1
            sol = solve_ivp(f, (0, 10 * H + 1e7), [math.log(p0 / (1 - p0))], events=ev, max_step=H / 200, rtol=1e-8, atol=1e-10)
            tstar = float(sol.t_events[0][0]) if len(sol.t_events[0]) else float("inf")
            Bt = B * min(tstar, H) / H; need = (math.exp(-Bt) * (1 - p0) / p0 - 1) / cc
            ok5 &= tstar >= need * (1 - 1e-6)
            tab[f"ode_p0={p0}_H={H}_B={B}"] = dict(recovery_time=round(tstar, 1), lower_with_B_of_recovery_time=round(need, 1))
    rec("F5_finite_horizon_background", ok5, table=tab); R["F5_finite_horizon_background"]["table"] = tab

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    part_a(); part_b(); part_c(); part_d(); part_e(); part_e2(); part_f()
    R["all_ok"] = all(v["ok"] for v in R.values() if isinstance(v, dict) and "ok" in v)
    json.dump(R, open(a.out, "w"), indent=1); print("ALL OK" if R["all_ok"] else "SOME CHECKS FAILED")
