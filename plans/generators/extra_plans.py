# Plans for the four follow-up tests Liang approved on 4 Dec 11:59 MT (Claude for Liang, 4 Dec 2026). Each plan is the standard plan of
# gen_plans.py with a named change, so everything else (sampling, training, evaluation, upload) matches the runs it is compared with.
#  trace dose (q7):  q7_gold_dsftQmaj, q7_gold_mixQ10, q7_gold_mixQ30         (labels from code/mk_extra_labels.py)
#  frozen RS (q15):  q15_{tQa,tQb}_rs5ft, q15_{tQa,tQb}_rs5fs              (gen_plans.py learners rs5ft / rs5fs)
#  RL replay (q15):  q15_{tQa,tQb}_grpo2_rep3: lr 1e-4, beta 0, 142 steps on 3,024 rows (every exposed row ~3 times)
#  14B student:      q14_tQa_rs1 (sampling seed 1), q14_tQb_rs1 (seed 2; together the untrained 14B's 16 tries), q14_gold_sft, q14_gold_dsftQ
import gen_plans as g

def fetch(files):
    return "".join(f"gcloud storage cp -q $C/labels/{x} $D/data/ > /dev/null 2>&1\n" for x in files)

def rename(s, old, new):
    return s.replace(f"R={old};", f"R={new};").replace(f"# run {old}:", f"# run {new}:")

def big(s):
    """Qwen2.5-14B on one A100 40GB: vLLM at 0.9 of memory, SFT at micro 2 (micro 1 if that fails), longer timeouts"""
    s = s.replace("python cot_sample.py --model $M", "python cot_sample.py --gpu_mem 0.9 --model $M")
    s = s.replace("timeout 9000 python cot_sample.py", "timeout 21000 python cot_sample.py").replace("timeout 3600 python cot_sample.py", "timeout 7200 python cot_sample.py")
    out = []
    for line in s.splitlines(keepends=True):
        if "python cot_sft.py" in line:
            line = line.replace("timeout 9000 ", "timeout 25000 ").replace("timeout 14000 ", "timeout 25000 ")
            adir = line.split("--out ")[1].split()[0]
            out.append(line.replace(" 2>&1", " --micro 2 2>&1", 1))
            out.append(f"[ -s {adir}/adapter/adapter_config.json ] || " + line.replace(" 2>&1", " --micro 1 2>&1", 1))
        else:
            out.append(line)
    return "".join(out)

def main():
    made = []
    # trace dose on q7
    run, s = g.plan("q7", "gold", "sft")
    for name, data in (("q7_gold_mixQ10", "sft_goldmixQ10"), ("q7_gold_mixQ30", "sft_goldmixQ30")):
        t = rename(s, run, name).replace("$D/data/sft_gold.jsonl", f"$D/data/{data}.jsonl")
        t = t.replace("timeout 14000 python cot_sft.py", fetch([data + ".jsonl"]) + "timeout 14000 python cot_sft.py", 1)
        made.append((name, t))
    run, s = g.plan("q7", "gold", "dsftQ")
    made.append(("q7_gold_dsftQmaj", rename(s, run, "q7_gold_dsftQmaj").replace("dsft_goldtQ.jsonl", "dsft_goldtQmaj.jsonl")))
    # frozen-target rejection sampling on q15
    for f in ("tQa", "tQb"):
        for v in ("rs5ft", "rs5fs"):
            made.append(g.plan("q15", f, v))
    # RL replay on q15: same strong recipe, same number of rollouts as 150 steps on all rows, on the exposed rows plus 900 others
    for f in ("tQa", "tQb"):
        run, s = g.plan("q15", f, "grpo2", "--lr,1e-4,--kl_beta,0,--steps,142")
        name = f"q15_{f}_grpo2_rep3"
        t = rename(s, run, name).replace(" --ck_steps 25,50,75,100,125 ", " --ck_steps 25,50,75,100,125,142 --subset $D/data/sub_tQ_rep3.json ")
        assert "--subset" in t and "STEPS=142; MID=100" in t
        t = t.replace("STEPS=142; MID=100\n", fetch(["sub_tQ_rep3.json"]) + "STEPS=142; MID=100\n")
        made.append((name, t))
    # Qwen2.5-14B student
    for f, seed in (("tQa", 1), ("tQb", 2)):
        run, s = g.plan("q14", f, "rs1")
        if seed != 1:
            assert s.count("--keep_text 1 --seed 1 ") == 1; s = s.replace("--keep_text 1 --seed 1 ", f"--keep_text 1 --seed {seed} ")
        made.append((run, big(s)))
    run, s = g.plan("q14", "gold", "sft")
    base = ("for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done\n"
            "timeout 7200 python cot_sample.py --model $M --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/eval_base_heldout.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1\n"
            "gcloud storage cp -q $W/eval_base_heldout.jsonl $C/out/runs/$R/ > /dev/null 2>&1\n")
    s = s.replace("timeout 14000 python cot_sft.py", base + "timeout 14000 python cot_sft.py", 1)
    made.append((run, big(s)))
    run, s = g.plan("q14", "gold", "dsftQ")
    made.append((run, big(s)))
    for name, t in made:
        open(f"plans/{name}.sh", "w").write(t); print(name)

if __name__ == "__main__":
    main()
