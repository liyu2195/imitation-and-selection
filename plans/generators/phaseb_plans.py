# Code benchmark, phase B plans (Claude for Liang, 5 Dec 2026; forecasts/code_phaseB_forecast_2026-12-05.md):
#  - strong RL, 150 steps, all-or-nothing and partial-credit reward: q15 and q3 on tQa, tQb, tSa, tSb;
#  - strong RL, 150 steps, all-or-nothing, q15 on the coder teacher's files tCa, tCb (evaluated on heldout_C.jsonl);
#  - three rounds of rejection sampling: q15 and q3 on tQa, tQb, tSa, tSb and the all-true file; round 1 reuses the one-round run's
#    adapter when that run is finished (same samples, same filter, same seed), else it is trained here.
# RL plans upload the step-150 and step-100 adapters as soon as training ends and each evaluation file as it is written, so a run cut
# by the machines' time limit keeps what it has. Writes plans/c_*.sh and the queue plans plans/cB_*.sh; prints the names.
import code_plans as CP
def rl(st, f, reward="exact"):
    name, s = CP.code_rl_plan(st, f, tag="frac" if reward == "frac" else "", reward=reward)
    k = " --max_new 1024 "; assert s.count(k) == 1 and "cot_grpo.py" in s   # one training prompt has 2,071 tokens: a 2,048 context stops the run at step 48
    s = s.replace(k, " --max_new 1024 --max_model_len 3200 ")
    k = "mkdir -p $W/grpo; "; assert s.count(k) == 1; s = s.replace(k, "rm -rf $W/grpo $W/eval_*.jsonl; " + k)   # a rerun starts clean (logs are opened for append)
    k = "kill $LIVE 2> /dev/null\n"; assert s.count(k) == 1
    s = s.replace(k, k + "gcloud storage cp -q -r $W/grpo/ck$STEPS $W/grpo/ck$MID $C/code/out/runs/$R/grpo/ > /dev/null 2>&1; "
                      "gcloud storage cp -q $W/grpo/*.jsonl $C/code/out/runs/$R/grpo/ > /dev/null 2>&1; gcloud storage cp -q $W/trainer.log $C/code/out/runs/$R/ > /dev/null 2>&1\n")
    k = "A=$W/grpo/ck$MID\n"; assert s.count(k) == 1
    s = s.replace(k, "gcloud storage cp -q $W/eval_end_*.jsonl $C/code/out/runs/$R/ > /dev/null 2>&1\n" + k)
    if f.startswith("tC"):
        assert s.count("heldout.jsonl") == 4, s.count("heldout.jsonl"); s = s.replace("heldout.jsonl", "heldout_C.jsonl")
    return name, s
def ext(st, f, reward="exact"):
    """steps 151-450 of an RL-150 run, from its step-150 adapter in the bucket (LoRA weights; fresh optimizer; same data order and
    rollout seeds as an uninterrupted run), as the GSM8K runs past 450 steps; rule and go: forecast addendum 3, Liang 16:23 MT 5 Dec"""
    name, s = rl(st, f, reward); base = name[2:]; new = base + "steps450"
    def one(a, b):
        nonlocal s
        assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
    one(f"R={base};", f"R={new};"); one("STEPS=150; MID=100", "STEPS=450; MID=300")
    one(f"# code benchmark run {base}: ", f"# code benchmark run {new} (continues {base} from step 150): ")
    one(", 150 steps (", ", steps 151-450 (")
    one("--steps 150 --ck_steps 25,50,75,100,125,150", "--steps 450 --ck_steps 200,250,300,350,400,450 --start_step 151 --init_adapter $W/init/ck150")
    one("rm -rf $W/grpo $W/eval_*.jsonl; mkdir -p $W/grpo; ",
        f"rm -rf $W/init; mkdir -p $W/init; gcloud storage cp -q -r $C/code/out/runs/{base}/grpo/ck150 $W/init/ > /dev/null 2>&1\n"
        f"[ -s $W/init/ck150/adapter_model.safetensors ] || {{ echo \"missing ck150 of {base}: the continuation cannot start\"; exit 0; }}\n"
        "rm -rf $W/grpo $W/eval_*.jsonl; mkdir -p $W/grpo; ")
    return "c_" + new, s
def rs3(st, f):
    name, s = CP.code_plan(st, f, "rs3")
    k = "timeout 9000 python cot_sft.py --max_len 2048 --micro 2 --student $M --train $W/rs_r1.jsonl --out $W/r1 --seed 0 2>&1 | grep -v -i warn | tail -2\n"
    assert s.count(k) == 1, s.count(k)
    one = f"$C/code/out/runs/{st}_{f}_rs1"
    s = s.replace(k, f"if gcloud storage ls {one}/RUN.done > /dev/null 2>&1 && gcloud storage cp -q -r {one}/r1 $W/ > /dev/null 2>&1 && [ -s $W/r1/adapter/adapter_config.json ]; "
                     f"then echo \"round 1: reused the adapter of {st}_{f}_rs1\"; else rm -rf $W/r1; " + k.rstrip("\n") + "; fi\n")
    return name, s
def queue(qname, what, runs):
    q = (f"# code benchmark phase B, {what} (Claude for Liang, 5 Dec 2026): runs one after another; each sub-plan skips itself when its\n"
         "# RUN.done exists and uploads its own outputs.\n" f"for R in {' '.join(runs)}; do\n"
         "  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo \"$R plan missing\"\ndone\n")
    open(f"plans/{qname}.sh", "w").write(q); return qname
if __name__ == "__main__":
    out = []
    for st in ("q15", "q3"):
        for f in ("tQa", "tQb", "tSa", "tSb"):
            for rw in ("exact", "frac"):
                n, s = rl(st, f, rw); open(f"plans/{n}.sh", "w").write(s); out.append(n)
    for st in ("q15", "q3"):   # coder teacher's files: both students (Liang, 13:19 MT)
        for f in ("tCa", "tCb"):
            n, s = rl(st, f); open(f"plans/{n}.sh", "w").write(s); out.append(n)
    for st in ("q15", "q3"):   # all-true file, one run per reward and student (Liang, 13:19 and 13:56 MT)
        for rw in ("exact", "frac"):
            n, s = rl(st, "gold", rw); open(f"plans/{n}.sh", "w").write(s); out.append(n)
    for f in ("tQa", "tQb", "tSa", "tSb"):   # q15, both rewards, to 450 steps (the extension rule fired at 01:25 UTC 6 Dec)
        for rw in ("exact", "frac"):
            n, s = ext("q15", f, rw); open(f"plans/{n}.sh", "w").write(s); out.append(n)
    R3 = {}
    for st in ("q15", "q3"):
        files = ("tQa", "tQb", "tSa", "tSb", "gold") if st == "q3" else ("tQa", "tQb", "tSa", "tSb")
        for f in files:
            n, s = rs3(st, f); open(f"plans/{n}.sh", "w").write(s); R3[(st, f)] = n
    out += [queue("cB_q15rs3Q", "q15, three rounds, Qwen2.5-0.5B's two crossover files", [R3[("q15", f)] for f in ("tQa", "tQb")]),
            queue("cB_q15rs3S", "q15, three rounds, SmolLM2's files", [R3[("q15", f)] for f in ("tSa", "tSb")]),
            queue("cB_q3rs3Q", "q3, three rounds, Qwen2.5-0.5B's files", [R3[("q3", f)] for f in ("tQa", "tQb")]),
            queue("cB_q3rs3S", "q3, three rounds, SmolLM2's files", [R3[("q3", f)] for f in ("tSa", "tSb")]),
            queue("cB_q3rs3G", "q3, three rounds, the all-true file", [R3[("q3", "gold")]])]
    print(" ".join(out)); print(" ".join(R3.values()))
