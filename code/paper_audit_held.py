# Relabeling audits, held-out siblings: 95% intervals for the rows of the audit table (Claude for Liang Yue, 6 Dec 2026).
# The table reports, per learner and audit policy, means over files of (a) the held-out excess: the rate of the teacher's exact wrong
# answer on siblings of the file's exposed parents in the run on the unaudited file minus the run on the other half's file, and (b) the
# points of it the audit removes: the unaudited run minus the run retrained on the audited file (code/analyze_clean_runs.py gives the
# per-file values). Here the same quantities get a bootstrap over parents: parents are resampled with replacement across all files of
# the learner (a parent's siblings in every file stay together), each file's rates are recomputed, and the mean over files is taken.
# Reads stored evaluations only. Usage (repository root): python3 code/paper_audit_held.py --out paper/res/gsm_audits_held_ci.json
import argparse, collections, glob, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def r4(x): return None if x is None else round(x, 4)
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", default="res/runs"); ap.add_argument("--labels", default="labels"); ap.add_argument("--out", required=True)
    ap.add_argument("--B", type=int, default=1000); ap.add_argument("--heldout", default="heldout.jsonl")
    a = ap.parse_args(); hold = list(load(os.path.join(a.labels, a.heldout)).values())
    def ev(name): return load(os.path.join(a.root, name, "eval_end_heldout.jsonl")) if os.path.exists(os.path.join(a.root, name, "RUN.done")) else {}
    # (learner, policy) -> file -> parent -> {"c": [...], "u": [...], "o": [...]}
    D = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list))))
    for rd in sorted(glob.glob(os.path.join(a.root, "*"))):
        nm = os.path.basename(rd); p = nm.split("_")
        if len(p) < 3 or "." not in p[1] or not os.path.exists(os.path.join(rd, "RUN.done")): continue
        st, L = p[0], "_".join(p[2:]); base, pol, _ = p[1].split("."); Lr = {"dsftQ": "dsft", "dsftS": "dsft"}.get(L, L)
        runs = {"c": nm, "u": f"{st}_{base}_{L}", "o": f"{st}_{base[:2]}{'b' if base[2] == 'a' else 'a'}_{L}"}
        H = {k: ev(v) for k, v in runs.items()}
        if not all(H.values()): continue
        tn = base[:2]; half = "A" if base[2] == "a" else "B"
        for h in hold:
            t = h["t"].get(tn, {})
            if not (t.get("err") and t["n"] >= 4 and t["parent"] == half): continue
            for k, Hk in H.items():
                if h["idx"] in Hk: D[(Lr, pol)][nm][h["parent"]][k].append(1.0 if C.same(a1(Hk[h["idx"]]), t["ans"]) else 0.0)
    out = dict(B=a.B, cells={})
    for (Lr, pol), files in sorted(D.items()):
        parents = sorted({q for f in files.values() for q in f})
        def stat(ps):
            cnt = collections.Counter(ps); rem, exc = [], []
            for f in files.values():
                s = {k: [0.0, 0] for k in "cuo"}
                for q, m in cnt.items():
                    if q not in f: continue
                    for k in "cuo":
                        s[k][0] += m * sum(f[q][k]); s[k][1] += m * len(f[q][k])
                if min(s[k][1] for k in "cuo") == 0: continue
                rc, ru, ro = (s[k][0] / s[k][1] for k in "cuo"); rem.append(ru - rc); exc.append(ru - ro)
            return (sum(rem) / len(rem), sum(exc) / len(exc)) if rem else (None, None)
        rk = random.Random(f"20261206:{Lr}:{pol}"); bs = [stat([rk.choice(parents) for _ in parents]) for _ in range(a.B)]
        def ci(j): v = sorted(b[j] for b in bs if b[j] is not None); return [r4(v[int(0.025 * len(v))]), r4(v[min(len(v) - 1, int(0.975 * len(v)))])]
        d = stat(parents)
        out["cells"][f"{Lr}|{pol}"] = dict(files=len(files), parents=len(parents), removed=dict(d=r4(d[0]), ci=ci(0)), excess=dict(d=r4(d[1]), ci=ci(1)))
        print(f"{Lr:16s} {pol}  files {len(files)} parents {len(parents):4d}  removed {100 * d[0]:+5.1f} [{100 * ci(0)[0]:+.1f}, {100 * ci(0)[1]:+.1f}]  excess {100 * d[1]:+5.1f} [{100 * ci(1)[0]:+.1f}, {100 * ci(1)[1]:+.1f}]")
    # paired contrasts between policies of one learner (6 Dec 2026): points removed by policy p minus points removed by policy q on the
    # same files and siblings, i.e. the audited runs' rates q minus p; the same parent draws for both arms
    byl = collections.defaultdict(lambda: collections.defaultdict(dict))   # learner -> (student, base file) -> policy -> parent -> list
    for (Lr, pol), files in D.items():
        for nm, f in files.items():
            st, fp = nm.split("_")[0], nm.split("_")[1]; byl[Lr][(st, fp.split(".")[0])][pol] = {q: v["c"] for q, v in f.items()}
    out["contrasts"] = {}
    for Lr, fs in sorted(byl.items()):
        pols = sorted({p_ for v in fs.values() for p_ in v})
        for i, p_ in enumerate(pols):
            for q_ in pols[i + 1:]:
                use = [v for v in fs.values() if p_ in v and q_ in v]
                if not use: continue
                parents = sorted({x for v in use for x in v[p_]})
                def con(ps):
                    cnt = collections.Counter(ps); ds = []
                    for v in use:
                        a_ = [0.0, 0]; b_ = [0.0, 0]
                        for x, m in cnt.items():
                            if x in v[p_] and x in v[q_]:
                                a_[0] += m * sum(v[p_][x]); a_[1] += m * len(v[p_][x]); b_[0] += m * sum(v[q_][x]); b_[1] += m * len(v[q_][x])
                        if a_[1] and b_[1]: ds.append(b_[0] / b_[1] - a_[0] / a_[1])
                    return sum(ds) / len(ds) if ds else None
                rk = random.Random(f"20261206:{Lr}:{p_}:{q_}"); bt = sorted(x for x in (con([rk.choice(parents) for _ in parents]) for _ in range(a.B)) if x is not None)
                d0 = con(parents); out["contrasts"][f"{Lr}|{p_}-{q_}"] = dict(files=len(use), parents=len(parents), d=r4(d0), ci=[r4(bt[int(0.025 * len(bt))]), r4(bt[min(len(bt) - 1, int(0.975 * len(bt)))])])
                print(f"   {Lr:28s} removed {p_} minus {q_}: files {len(use)}  {100 * d0:+5.1f} [{100 * bt[int(0.025 * len(bt))]:+.1f}, {100 * bt[min(len(bt) - 1, int(0.975 * len(bt)))]:+.1f}]")
    json.dump(out, open(a.out, "w"), indent=1)
if __name__ == "__main__":
    main()
