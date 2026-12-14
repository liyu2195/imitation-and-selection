# Figure 2b on one definition (Claude for Liang Yue, 14 Dec 2026; v2.8.2). GSM8K, one round of rejection sampling.
# For each of the 24 runs of paper/res/gsm_train.json["hearing_pred"] (16 on teacher files, 8 on synthetic files):
#   measured  = share of the file's wrong labels that the round sampled: at least one of its 8 replies ended normally (fin == "stop")
#               and gave the label. This is what the learner trains on (cot_rs_filter.py), recounted here from samples_r1.jsonl.gz and
#               checked against the run's own heard_r1.json.
#   predicted = mean over the same wrong labels of 1 - C(16 - c, 8) / C(16, 8), where c counts the base model's 16 samples on the
#               training prompt that ended normally and gave the label. C(16 - c, 8) / C(16, 8) is the unbiased estimate of (1 - p)^8
#               from 16 draws (the share of 8-subsets of the 16 that miss the label), so nothing is fitted and both sides count the
#               same event with the same sampler.
# The stored version (code/paper_train.py) predicted with the plug-in 1 - (1 - c/16)^8 over all parsed samples and measured finished
# replies only; the two choices partly cancel. All four
# combinations are written to the output so the audit's values can be checked: stored 2.449, this file's 1.100, all parsed on both
# sides with the unbiased estimate 1.650, plug-in against all parsed 3.506 (largest gap over the 24 runs, in points).
# Usage (from the repository root): python3 code/paper_gate_pred.py --out paper/res/gate_pred_v28.json
import argparse, gzip, json, os, sys
from math import comb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

K, N16 = 8, 16


def load(p):
    return {x["idx"]: x for x in C.load_jsonl(p)}


def jl_gz(p):
    with gzip.open(p, "rt") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    stored = json.load(open("paper/res/gsm_train.json"))["hearing_pred"]; assert len(stored) == 24
    H16 = {st: load(f"out/students/{st}_train16.jsonl") for st in ("q15", "q3", "q7", "phi")}
    unb = [1 - comb(N16 - c, K) / comb(N16, K) for c in range(N16 + 1)]          # unbiased estimate of 1 - (1 - p)^8 from c of 16
    plug = [1 - (1 - c / N16) ** K for c in range(N16 + 1)]                       # plug-in estimate (stored version)
    labs, runs = {}, {}
    for run in sorted(stored):
        st, f = run.split("_")[0], run.split("_")[1]; rd = os.path.join("res/runs", run)
        assert os.path.exists(os.path.join(rd, "RUN.done")) and st in H16, run
        if f not in labs: labs[f] = load(f"labels/lab_{f}.jsonl")
        lab, H = labs[f], H16[st]
        W = [i for i, r in lab.items() if r["kind"] == "wrong"]; assert all(i in H and len(H[i]["answers"]) == N16 for i in W), run
        c_fin = {i: sum(1 for y, fin in zip(H[i]["answers"], H[i]["fins"]) if fin == "stop" and C.same(y, lab[i]["label"])) for i in W}
        c_all = {i: sum(1 for y in H[i]["answers"] if C.same(y, lab[i]["label"])) for i in W}
        S = {s["idx"]: s for s in jl_gz(os.path.join(rd, "samples_r1.jsonl.gz"))}; assert all(i in S and len(S[i]["answers"]) == K for i in W), run
        m_fin = sum(1 for i in W if any(fin == "stop" and C.same(y, lab[i]["label"]) for y, fin in zip(S[i]["answers"], S[i]["fins"])))
        m_all = sum(1 for i in W if any(C.same(y, lab[i]["label"]) for y in S[i]["answers"]))
        h = json.load(open(os.path.join(rd, "heard_r1.json"))); assert h["wrong_rows"] == len(W) and h["wrong_heard"] == m_fin, (run, h, m_fin)
        n = len(W); mean = lambda v: sum(v) / n
        r = dict(wrong_labels=n, kind="synthetic" if "_p" in run else "teacher",
                 predicted=mean([unb[c_fin[i]] for i in W]), measured=m_fin / n,                        # the paper's definition
                 predicted_plugin_all=mean([plug[c_all[i]] for i in W]), measured_all=m_all / n,
                 predicted_unbiased_all=mean([unb[c_all[i]] for i in W]), predicted_plugin_fin=mean([plug[c_fin[i]] for i in W]))
        assert abs(round(r["predicted_plugin_all"], 4) - stored[run]["predicted"]) < 1e-9 and abs(round(r["measured"], 4) - stored[run]["measured"]) < 1e-9, run
        runs[run] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
    gap = lambda p, m: max(100 * abs(v[p] - v[m]) for v in runs.values())
    mgap = lambda p, m: sum(100 * abs(v[p] - v[m]) for v in runs.values()) / len(runs)
    out = dict(note="one round of rejection sampling, GSM8K; shares of a file's wrong labels; see code/paper_gate_pred.py", k=K, base_samples=N16,
               n_runs=len(runs), n_teacher=sum(v["kind"] == "teacher" for v in runs.values()), n_synthetic=sum(v["kind"] == "synthetic" for v in runs.values()),
               max_gap_points=round(gap("predicted", "measured"), 4), mean_gap_points=round(mgap("predicted", "measured"), 4),
               max_gap_run=max(runs, key=lambda k_: abs(runs[k_]["predicted"] - runs[k_]["measured"])),
               other_definitions=dict(stored_plugin_all_vs_finished=round(gap("predicted_plugin_all", "measured"), 4),
                                      unbiased_all_vs_all=round(gap("predicted_unbiased_all", "measured_all"), 4),
                                      plugin_all_vs_all=round(gap("predicted_plugin_all", "measured_all"), 4),
                                      plugin_finished_vs_finished=round(gap("predicted_plugin_fin", "measured"), 4)),
               runs=runs)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "runs"}))


if __name__ == "__main__":
    main()
