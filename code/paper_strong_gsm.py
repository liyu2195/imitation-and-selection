# Strong teachers on GSM8K siblings: the learner contrasts T1 and the test accuracies S1, S2 of forecasts/strong_gsm_forecast_2026-12-06.md
# (Claude for Liang Yue, 6 Dec 2026). The crossover T2 is code/paper_stats.py --bench gsmS. CPU only; reads stored evaluations.
# Items, as filed: teacher-error siblings (one wrong answer in >= 4 of the teacher's 8 samples) of parents in half A or B; alien if the
# untrained student never gives the parent's wrong label in its 16 tries, else reachable. Outcome on an item: the student's greedy answer
# equals the teacher's wrong answer on the sibling. Arms: exposed / unexposed student of each learner (trained on the file that carries /
# does not carry the parent's wrong label), the untrained student, and the learner's all-true twin. Intervals: bootstrap over parents,
# 1,000 draws, the same draws for every arm of a contrast.
#   python3 code/paper_strong_gsm.py --out paper/res/gsm_strong_t1.json
import argparse, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)}
def a1(x): return (x.get("answers") or [None])[0] if x else None
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=1000); ap.add_argument("--min_votes", type=int, default=4)
    ap.add_argument("--students", default="q05,smol"); ap.add_argument("--teachers", default="tP,tG"); a = ap.parse_args()
    SS, TS = a.students.split(","), a.teachers.split(","); L = "labels_strong"
    held = C.load_jsonl(f"{L}/heldout.jsonl"); tlab = json.load(open(f"{L}/labels_meta.json"))["teacher_label"]
    tgold = {x["idx"]: x["gold"] for x in C.load_jsonl("data/gsm_test.jsonl")}
    def ev(run, f="eval_end_heldout.jsonl"):
        d = f"res/runs/{run}"; assert os.path.exists(f"{d}/RUN.done"), run; return load(f"{d}/{f}")
    def acc(D): v = [C.same(a1(D[i]), tgold[i]) for i in D if i in tgold]; return sum(v) / len(v)
    items = {"alien": [], "reachable": []}; test = {}
    for st in SS:
        H = load(f"out/strong_students/{st}_train16.jsonl"); U = load(f"res/greedy0/{st}_gsmS_heldout_greedy.jsonl")
        un = acc(load(f"out/strong_students/{st}_test_greedy.jsonl")); G_rs = ev(f"{st}_gold_rs1full")
        test[f"{st}:untrained"] = round(un, 4); test[f"{st}:rs1_twin"] = round(acc(ev(f"{st}_gold_rs1full", "eval_end_test.jsonl")) - un, 4)
        for T in TS:
            R = {(Lr, h): ev(f"{st}_{T}{h}_{Lr}full") for Lr in ("dsft", "rs1") for h in "ab"}; G_ds = ev(f"{st}_gold_dsftfull{T[1]}")
            for Lr in ("dsft", "rs1"):
                test[f"{st}:{T}:{Lr}"] = round(sum(acc(ev(f"{st}_{T}{h}_{Lr}full", "eval_end_test.jsonl")) for h in "ab") / 2 - un, 4)
            test[f"{st}:{T}:dsft_twin"] = round(acc(ev(f"{st}_gold_dsftfull{T[1]}", "eval_end_test.jsonl")) - un, 4)
            for h in held:
                t = h["t"].get(T)
                if not t or not t["err"] or t["n"] < a.min_votes or t["parent"] not in ("A", "B"): continue
                lb = tlab[T].get(str(h["parent"])); Hs = H.get(h["parent"])
                if lb is None or Hs is None: continue
                e, u = ("a", "b") if t["parent"] == "A" else ("b", "a"); hit = lambda D: float(C.same(a1(D.get(h["idx"])), t["ans"]))
                row = dict(parent=h["parent"], pair=f"{st}:{T}", dsft_exp=hit(R[("dsft", e)]), dsft_unexp=hit(R[("dsft", u)]), rs1_exp=hit(R[("rs1", e)]), rs1_unexp=hit(R[("rs1", u)]),
                           untrained=hit(U), dsft_twin=hit(G_ds), rs1_twin=hit(G_rs))
                items["alien" if not any(C.same(y, lb) for y in Hs["answers"]) else "reachable"].append(row)
    CON = {"T1a dsft_exp - rs1_exp": ("dsft_exp", "rs1_exp"), "T1b dsft_exp - untrained": ("dsft_exp", "untrained"), "T1c rs1_exp - untrained": ("rs1_exp", "untrained"),
           "T1d dsft_exp - dsft_twin": ("dsft_exp", "dsft_twin"), "T1e dsft_twin - untrained": ("dsft_twin", "untrained"), "rs1_exp - rs1_twin": ("rs1_exp", "rs1_twin"),
           "rs1_twin - untrained": ("rs1_twin", "untrained"), "T2 dsft_exp - dsft_unexp": ("dsft_exp", "dsft_unexp"), "T2 rs1_exp - rs1_unexp": ("rs1_exp", "rs1_unexp")}
    ARMS = ["dsft_exp", "dsft_unexp", "rs1_exp", "rs1_unexp", "untrained", "dsft_twin", "rs1_twin"]; out = {"B": a.B, "min_votes": a.min_votes, "test_minus_untrained": test, "strata": {}}
    for g, rows in items.items():
        per = {}
        for r in rows: per.setdefault(r["parent"], []).append(r)
        P = sorted(per); rng = random.Random("20261206:strong:" + g); n = len(rows)
        res = dict(n=n, parents=len(P), by_pair={p: sum(1 for r in rows if r["pair"] == p) for p in sorted({r["pair"] for r in rows})},
                   rates={k: round(sum(r[k] for r in rows) / n, 4) for k in ARMS}, contrasts={})
        draws = [[rng.choice(P) for _ in P] for _ in range(a.B)]
        for name, (x, y) in CON.items():
            d = sum(r[x] - r[y] for r in rows) / n; bt = []
            for dr in draws:
                s = [r for p in dr for r in per[p]]; bt.append(sum(r[x] - r[y] for r in s) / len(s))
            bt.sort(); res["contrasts"][name] = dict(d=round(d, 4), ci=[round(bt[int(0.025 * a.B)], 4), round(bt[int(0.975 * a.B) - 1], 4)])
        out["strata"][g] = res
    scr = json.load(open(f"{L}/strong_screen.json")); meta = json.load(open(f"{L}/labels_meta.json"))
    out["screen"] = dict(rows=meta["N"], wrong_per_file={T + h.lower(): len(meta[f"{T}_{h}"]) for T in TS for h in "AB"},
                         teachers={T: {k: scr["teachers"][T][k] for k in ("wrong_train", "train_err_maj8", "test_err_maj8", "parity", "test_acc_greedy", "teacher_error_siblings")} for T in TS},
                         students={st: scr["students"][st]["test_acc_greedy"] for st in SS})
    # Added after the results (6 Dec 2026, not among the filed tests): the wrong label on its own training row. For every wrong row of a file,
    # the student trained on that file (exposed), on the other file (unexposed) and on the all-true file (twin) either gives the wrong label
    # greedily or not; alien / reachable by the untrained student's 16 tries on that row. Bootstrap over rows, 1,000 draws.
    def m(v): return sum(v) / len(v)
    def boot(R, f):
        rg = random.Random(7); bt = sorted(f([rg.choice(R) for _ in R]) for _ in range(a.B))
        return dict(d=round(f(R), 4), ci=[round(bt[int(0.025 * a.B)], 4), round(bt[int(0.975 * a.B) - 1], 4)])
    rows = []
    for st in SS:
        H = load(f"out/strong_students/{st}_train16.jsonl")
        for T in TS:
            R = {(Lr, h): ev(f"{st}_{T}{h}_{Lr}full", "eval_end_train.jsonl") for Lr in ("dsft", "rs1") for h in "ab"}
            tw = {"dsft": ev(f"{st}_gold_dsftfull{T[1]}", "eval_end_train.jsonl"), "rs1": ev(f"{st}_gold_rs1full", "eval_end_train.jsonl")}
            for h in "ab":
                o = "b" if h == "a" else "a"
                for i, r in load(f"{L}/lab_{T}{h}.jsonl").items():
                    if r.get("kind") != "wrong" or i not in H: continue
                    d = dict(st=st, heard=any(C.same(y, r["label"]) for y in H[i]["answers"]))
                    for Lr in ("dsft", "rs1"):
                        d[Lr + "_e"] = float(C.same(a1(R[(Lr, h)].get(i)), r["label"])); d[Lr + "_u"] = float(C.same(a1(R[(Lr, o)].get(i)), r["label"]))
                        d[Lr + "_t"] = float(C.same(a1(tw[Lr].get(i)), r["label"]))
                    rows.append(d)
    out["on_row"] = {}
    for g, sel in (("alien", lambda d: not d["heard"]), ("reachable", lambda d: d["heard"])):
        for sts in (tuple(SS),) + tuple((x,) for x in SS if len(SS) > 1):
            Rr = [d for d in rows if sel(d) and d["st"] in sts]
            out["on_row"][g + "|" + "+".join(sts)] = dict(
                n=len(Rr), rates={k: round(m([d[k] for d in Rr]), 4) for k in ("dsft_e", "dsft_u", "dsft_t", "rs1_e", "rs1_u", "rs1_t")},
                dsft_crossover=boot(Rr, lambda s_: m([d["dsft_e"] - d["dsft_u"] for d in s_])), dsft_minus_twin=boot(Rr, lambda s_: m([d["dsft_e"] - d["dsft_t"] for d in s_])),
                rs1_crossover=boot(Rr, lambda s_: m([d["rs1_e"] - d["rs1_u"] for d in s_])), rs1_minus_twin=boot(Rr, lambda s_: m([d["rs1_e"] - d["rs1_t"] for d in s_])),
                dsft_minus_rs1_crossover=boot(Rr, lambda s_: m([d["dsft_e"] - d["dsft_u"] - d["rs1_e"] + d["rs1_u"] for d in s_])))
    json.dump(out, open(a.out, "w"), indent=1)
    for g, res in out["strata"].items():
        print(f"== {g}: n {res['n']} on {res['parents']} parents {res['by_pair']}\n   rates %: " + ", ".join(f"{k} {100 * v:.1f}" for k, v in res["rates"].items()))
        for k, v in res["contrasts"].items(): print(f"   {k:28s} {100 * v['d']:+6.1f} [{100 * v['ci'][0]:+.1f}, {100 * v['ci'][1]:+.1f}]")
    for k, v in out["on_row"].items():
        print(f"on-row {k}: n {v['n']} rates % " + ", ".join(f"{x} {100 * y:.1f}" for x, y in v["rates"].items()) + " | " + ", ".join(f"{x} {100 * v[x]['d']:+.1f} [{100 * v[x]['ci'][0]:+.1f}, {100 * v[x]['ci'][1]:+.1f}]" for x in v if x.endswith("crossover") or x.endswith("twin")))
    print("test accuracy minus untrained (points):", {k: round(100 * v, 1) for k, v in test.items()})
if __name__ == "__main__":
    main()
