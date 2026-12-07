# Every number on the meeting slides, computed from stored outputs (Claude for Liang, 4 Dec 2026). Writes res/deck_numbers.json.
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

R = "res"; L = "labels"
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)} if os.path.exists(p) else {}
pool = json.load(open(f"{R}/latest_pool.json")); v2 = json.load(open(f"{R}/latest_v2.json"))
clean = json.load(open(f"{R}/latest_clean.json")) if os.path.exists(f"{R}/latest_clean.json") else {}
N = dict(held={}, notes=[])
for Lr in ("sft", "dsft", "rs1", "rs3", "rs5", "grpo2"):
    if Lr not in pool["held_pooled"]: continue
    p = pool["held_pooled"][Lr]; h = pool["held_by_parent_hearing"].get(Lr, {})
    N["held"][Lr] = dict(pairs=len(p["combos"]), students=sorted({c.split(":")[0] for c in p["combos"]}), exposed=p["exposed"], unexposed=p["unexposed"],
                         gold=p.get("gold"), eu=p.get("exposed-unexposed"), eg=p.get("exposed-gold"),
                         heard=h.get("heard", {}).get("exposed-unexposed"), silent=h.get("silent", {}).get("exposed-unexposed"))
# silent rows after one round of rejection sampling: trained student says the wrong label (natural and placebo files)
sil = [v["silent"]["kept"] for k, v in pool["heard_split"].items() if k.endswith("_rs1") and "silent" in v]
N["rs1_silent_kept"] = dict(min=min(sil), max=max(sil), runs=len(sil))
heard_lift = [v["heard"]["lift"] for k, v in pool["heard_split"].items() if k.endswith("_rs1") and k.split("_")[1].startswith("t") and "heard" in v]
N["rs1_heard_lift_natural"] = dict(min=min(heard_lift), max=max(heard_lift), runs=len(heard_lift))
aucs = [v["auc_p16_kept"] for k, v in pool["heard_split"].items() if k.endswith("_rs1") and k.split("_")[1].startswith("t") and v.get("auc_p16_kept")]
N["rs1_auc"] = dict(min=min(aucs), max=max(aucs))
daucs = [v["auc_p16_kept"] for k, v in pool["heard_split"].items() if "_dsft" in k and v.get("auc_p16_kept")]
if daucs: N["dsft_auc"] = dict(min=min(daucs), max=max(daucs))
dsil = [v["silent"]["lift"] for k, v in pool["heard_split"].items() if "_dsft" in k and "silent" in v]
if dsil: N["dsft_silent_lift"] = dict(min=min(dsil), max=max(dsil))
# hearing predicted before training (16 untrained samples: 1 - (1 - p)^8 per wrong row) against measured hearing in one round
gaps = []
for f in sorted(glob.glob(f"{R}/runs/*_rs1/heard_r1.json")):
    run = f.split("/")[-2]; st, fl = run.split("_")[:2]
    if fl == "gold" or "." in fl: continue   # natural and placebo files only (audited files select rows with the same 16 samples)
    Lb = load(f"{L}/lab_{fl}.jsonl"); H = load(f"out/students/{st}_train16.jsonl"); m = json.load(open(f))
    W = [i for i, r in Lb.items() if r["kind"] == "wrong" and i in H]
    # exact (unbiased) estimate of P(at least one of 8 tries finishes with the label) from the 16 untrained tries: a try counts only if it
    # finishes with the label (the rejection-sampling filter's own rule); 1 - C(16-h, 8) / C(16, 8) for h such tries (draws without replacement)
    from math import comb
    hs = [sum(C.same(y, Lb[i]["label"]) and fi == "stop" for y, fi in zip(H[i]["answers"], H[i]["fins"])) for i in W]
    pred = sum(1 - comb(len(H[i]["answers"]) - h, 8) / comb(len(H[i]["answers"]), 8) for i, h in zip(W, hs)) / len(W)
    plug = sum(1 - (1 - sum(C.same(y, Lb[i]["label"]) for y in H[i]["answers"]) / len(H[i]["answers"])) ** 8 for i in W) / len(W)
    gaps.append(dict(run=run, predicted=round(pred, 4), plugin_any_try=round(plug, 4), measured=round(m["wrong_heard"] / m["wrong_rows"], 4)))
N["hearing_pred"] = gaps; N["hearing_pred_maxgap"] = max(abs(g["predicted"] - g["measured"]) for g in gaps)
N["hearing_pred_maxgap_plugin"] = max(abs(g["plugin_any_try"] - g["measured"]) for g in gaps)
# iteration widens hearing (Qwen-1.5B, tQa)
hr = [json.load(open(f"{R}/runs/q15_tQa_rs3/heard_r{k}.json")) for k in (1, 2, 3)]
N["rs3_hearing_q15_tQa"] = [round(x["wrong_heard"] / x["wrong_rows"], 3) for x in hr]
# training rows: natural minus placebo lift gaps by learner
for Lr in ("rs1", "rs3"):
    g = [v["lift_gap"] for k, v in v2["train_gaps"].items() if k.split(" - ")[0].endswith("_" + Lr)]
    if g: N[f"{Lr}_train_gap"] = dict(min=min(g), max=max(g), n=len(g), ci_above_zero=sum(1 for k, v in v2["train_gaps"].items() if k.split(" - ")[0].endswith("_" + Lr) and v["ci"] and v["ci"][0] > 0))
# fine-tuning on third-party reasoning: placebo values reproduced; natural lift
N["sft_pB_kept"] = {k: v["kept"] for k, v in v2["train"].items() if k.endswith("_pB_sft")}
N["sft_nat_lift"] = {k: v.get("lift") for k, v in v2["train"].items() if k.endswith("_sft") and k.split("_")[1].startswith("t") and v.get("lift") is not None}
# distillation accuracy cost (test accuracy)
T = v2["test"]; N["test"] = {k: T[k] for k in T if k.startswith("q15_") and any(s in k for s in ("gold_sft", "gold_rs1", "gold_dsft", "gold_rs3"))}
# audits scored on stored rejection-sampling runs (10% budget)
if clean:
    agg = {}
    for run, d in clean.items():
        if not run.endswith("_rs1"): continue
        for pol, v in d["b0.10"].items():
            a = agg.setdefault(pol, [0, 0, 0]); a[0] += v["found"]; a[1] += v["removed"]; a[2] += d["inherited"]
    N["audit10_rs1"] = {pol: dict(found=round(f), removed=round(r), inherited=n, share=round(r / n, 3)) for pol, (f, r, n) in agg.items()}
    N["audit10_runs"] = sum(1 for k in clean if k.endswith("_rs1"))
json.dump(N, open(f"{R}/deck_numbers.json", "w"), indent=1); print(json.dumps(N, indent=1)[:4000])

# ---- additions for version 2 ----
N = json.load(open(f"{R}/deck_numbers.json"))
per = {}
for st in ("q15", "q3", "phi", "q7"):
    p = f"{R}/latest_pool_{st}.json"
    if os.path.exists(p):
        d = json.load(open(p)).get("held_by_parent_hearing", {}).get("rs1", {})
        if d: per[st] = dict(heard=d["heard"].get("exposed-unexposed"), silent=d["silent"].get("exposed-unexposed"), n=d["heard"]["exposed"][1])
N["rs1_heard_by_student"] = per
cr = f"{R}/latest_clean_runs.json"
if os.path.exists(cr):
    CR = json.load(open(cr)); agg = {}
    for run, d in CR.items():
        if not run.endswith("_rs1") or d.get("inherited_cleaned") is None or d.get("inherited_uncleaned") is None: continue
        a = agg.setdefault(d["policy"], dict(runs=0, cleaned=0.0, uncleaned=0.0, gold=0.0, held_c=[], held_u=[], fixed=0))
        a["runs"] += 1; a["cleaned"] += d["inherited_cleaned"]; a["uncleaned"] += d["inherited_uncleaned"]; a["gold"] += d.get("inherited_gold") or 0; a["fixed"] += d["fixed"]
        if d.get("held_cleaned") is not None: a["held_c"].append(d["held_cleaned"]); a["held_u"].append(d["held_uncleaned"])
    N["audit_retrained"] = {k: dict(runs=v["runs"], fixed=v["fixed"], inherited_cleaned=round(v["cleaned"] / v["runs"], 4), inherited_uncleaned=round(v["uncleaned"] / v["runs"], 4),
                                    inherited_gold=round(v["gold"] / v["runs"], 4),
                                    removed_share_of_excess=round((v["uncleaned"] - v["cleaned"]) / max(1e-9, v["uncleaned"] - v["gold"]), 3),
                                    held_cleaned=round(sum(v["held_c"]) / len(v["held_c"]), 4) if v["held_c"] else None,
                                    held_uncleaned=round(sum(v["held_u"]) / len(v["held_u"]), 4) if v["held_u"] else None) for k, v in agg.items()}
# the same retrained comparison for every learner with all three audits on the same files (rs1, rs3, grpo2, ...)
if os.path.exists(cr):
    byl = {}
    for run, d in CR.items():
        if d.get("inherited_cleaned") is None or d.get("inherited_uncleaned") is None: continue
        Lr = run.rsplit("_", 1)[1] if not run.endswith("_grpo2") else "grpo2"
        a = byl.setdefault(Lr, {}).setdefault(d["policy"], dict(runs=0, cleaned=0.0, uncleaned=0.0, gold=0.0, fixed=0, files=[]))
        a["runs"] += 1; a["cleaned"] += d["inherited_cleaned"]; a["uncleaned"] += d["inherited_uncleaned"]; a["gold"] += d.get("inherited_gold") or 0; a["fixed"] += d["fixed"]; a["files"].append(run.split(".")[0])
    N["audit_retrained_by_learner"] = {Lr: {k: dict(runs=v["runs"], fixed=v["fixed"], files=sorted(v["files"]),
                                                 excess=round((v["uncleaned"] - v["gold"]) / v["runs"], 4),
                                                 removed_share_of_excess=round((v["uncleaned"] - v["cleaned"]) / max(1e-9, v["uncleaned"] - v["gold"]), 3)) for k, v in P.items()}
                                       for Lr, P in byl.items() if set(P) >= {"rd10", "df10", "la10"} and len({tuple(sorted(x["files"])) for x in P.values()}) == 1}
json.dump(N, open(f"{R}/deck_numbers.json", "w"), indent=1)
print("v2 additions:", json.dumps({k: N[k] for k in ("rs1_heard_by_student",) if k in N}), json.dumps(N.get("audit_retrained")))

# ---- RL card (filled once the fixed GRPO runs are scored) ----
N = json.load(open(f"{R}/deck_numbers.json"))
g = [v["lift_gap"] for k, v in v2["train_gaps"].items() if k.split(" - ")[0].endswith("_grpo2")]
if "grpo2" in N["held"]:
    h = N["held"]["grpo2"]
    def P(x): return ("+" if x >= 0 else "−") + f"{abs(100 * x):.1f}"
    N["rl_text"] = (f"Fixed by sampling the full distribution (v1, top-p 0.95, collapsed near step 50). "
                    f"Through heard parents {P(h['heard']['d'])}, silent {P(h['silent']['d'])}"
                    + (f"; training rows, natural minus placebo {P(min(g))} to {P(max(g))}" if g else "") + ".")
    json.dump(N, open(f"{R}/deck_numbers.json", "w"), indent=1); print("rl_text:", N["rl_text"])

# ---- worked example for the design slide (one shared and one alien mistake; Qwen-1.5B, teacher Qwen-0.5B, one round of RS) ----
N = json.load(open(f"{R}/deck_numbers.json"))
A = load(f"{L}/lab_tQa.jsonl"); Hs = load("out/students/q15_train16.jsonl"); hold = load(f"{L}/heldout.jsonl")
ra_t = load(f"{R}/runs/q15_tQa_rs1/eval_end_train.jsonl"); rb_t = load(f"{R}/runs/q15_tQb_rs1/eval_end_train.jsonl")
ra_h = load(f"{R}/runs/q15_tQa_rs1/eval_end_heldout.jsonl"); rb_h = load(f"{R}/runs/q15_tQb_rs1/eval_end_heldout.jsonl")
def a1_(x): return (x.get("answers") or [None])[0] if x else None
def ex(pid, sid=None):
    r = A[pid]; out = dict(id=pid, question=r["question"], gold=r["gold"], teacher=r["label"], kind=r["kind"],
                           student_hits16=sum(C.same(y, r["label"]) for y in Hs[pid]["answers"]),
                           trained_halfA_says=a1_(ra_t.get(pid)), trained_halfB_says=a1_(rb_t.get(pid)))
    if sid:
        h = hold[sid]; out.update(sibling=h["question"], sibling_gold=h["gold"], sibling_teacher=h["t"]["tQ"]["ans"], sibling_teacher_votes=h["t"]["tQ"]["n"],
                                  sibling_halfA_says=a1_(ra_h.get(sid)), sibling_halfB_says=a1_(rb_h.get(sid)))
    return out
N["example_orange"] = ex(103513, "s:103513_1")   # one of its three teacher-error siblings; notes give all three
N["example_grey"] = ex(104906)
json.dump(N, open(f"{R}/deck_numbers.json", "w"), indent=1)
print("examples:", json.dumps(N["example_orange"])[:900], "\n", json.dumps(N["example_grey"]))
N = json.load(open(f"{R}/deck_numbers.json"))
N["example_orange_all_siblings"] = [dict(id=k, gold=h["gold"], teacher=h["t"]["tQ"]["ans"], votes=h["t"]["tQ"]["n"], halfA=a1_(ra_h.get(k)), halfB=a1_(rb_h.get(k)))
                                    for k, h in hold.items() if h["parent"] == 103513]
json.dump(N, open(f"{R}/deck_numbers.json", "w"), indent=1); print(N["example_orange_all_siblings"])
# same student and teacher across rounds (Qwen-1.5B, tQ pair), from analyze_pool.py --only_students q15 --only_teachers tQ
if os.path.exists(f"{R}/pool_q15_tQ.json"):
    N = json.load(open(f"{R}/deck_numbers.json")); P = json.load(open(f"{R}/pool_q15_tQ.json"))["held_by_parent_hearing"]
    N["matched_q15_tQ"] = {Lr: dict(heard=P[Lr]["heard"]["exposed-unexposed"], silent=P[Lr]["silent"]["exposed-unexposed"])
                           for Lr in ("rs1", "rs3", "rs5", "grpo2", "dsftQ", "sft") if Lr in P}
    json.dump(N, open(f"{R}/deck_numbers.json", "w"), indent=1); print("matched_q15_tQ", {k: v["heard"]["d"] for k, v in N["matched_q15_tQ"].items()})
