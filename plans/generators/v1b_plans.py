# Extra arXiv-v1 checks (Claude for Liang, 5 Dec 2026 05:20 UTC; Liang 20:58 MT "run more before Monday"):
#  (C) strong RL 150 steps, seeds 3 and 4, q15 tQ pair (run-to-run noise);
#  (D) full fine-tuning instead of LoRA, q15 tQ pair: RS1 on the very samples of the LoRA RS1 runs (same admitted rows), and distillation;
#      cot_sft.py --full 1 (fp32 master weights, bf16 autocast), lr 1e-5, micro 4;
#  (B) RL with advantages r - group mean (no std normalization; Dr. GRPO / RLOO-style), lr 1e-4, beta 0, 450 steps (mid 150, ck 300):
#      q15 and q3 tQ pairs;
#  (F) MATH v2 strong RL 450 steps for Phi, tQ pair (as v1_plans.py for q3).
import gen_plans as G, math2_plans as M
out = []
def w(name, s): open(f"plans/{name}.sh", "w").write(s); out.append(name)
for sd in (3, 4):
    for f in ("tQa", "tQb"):
        w(*G.plan("q15", f, "grpo2", f"--lr,1e-4,--kl_beta,0,--seed,{sd}"))
for f in ("tQa", "tQb"):
    run, s = G.plan("q15", f, "rs1"); new = run + "full"
    s = s.replace(f"R={run};", f"R={new};").replace(f"# run {run}:", f"# run {new} (full fine-tuning, same round-1 samples as {run}):", 1)
    samp = [l for l in s.split("\n") if "python cot_sample.py" in l and "samples_r1" in l]; assert len(samp) == 1
    s = s.replace(samp[0], f"gcloud storage cp -q $C/out/runs/{run}/samples_r1.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo reused samples_r1 of {run} || {{ echo 'missing samples_r1 of {run}'; }}")
    assert s.count("python cot_sft.py ") == 1
    s = s.replace("python cot_sft.py ", "python cot_sft.py --full 1 --lr 1e-5 --micro 4 ")
    w(new, s)
    run, s = G.plan("q15", f, "dsftQ"); new = run + "full"
    s = s.replace(f"R={run};", f"R={new};").replace(f"# run {run}:", f"# run {new} (full fine-tuning):", 1)
    assert s.count("python cot_sft.py ") == 1
    s = s.replace("python cot_sft.py ", "python cot_sft.py --full 1 --lr 1e-5 --micro 4 ")
    w(new, s)
for st in ("q15", "q3"):
    for f in ("tQa", "tQb"):
        run, s = G.plan(st, f, "grpo2", "--lr,1e-4,--kl_beta,0,--adv_norm,none,--steps,450")
        assert "STEPS=450; MID=150" in s and "timeout 34000 python cot_grpo.py" in s
        s = s.replace("timeout 34000 python cot_grpo.py", "timeout 60000 python cot_grpo.py")
        add = ("mkdir -p $W/ck_evals\nfor set in train heldout; do case $set in train) DF=$D/data/lab_%s.jsonl; KT=0;; heldout) DF=$D/data/heldout.jsonl; KT=1;; esac; "
               "[ -s $DF ] && timeout 3600 python cot_sample.py --model $M --lora $W/grpo/ck300 --data $DF --n 1 --temperature 0 "
               "--out $W/ck_evals/eval_ck300_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1; done\n") % f
        i = s.index("gcloud storage cp -q -r $W/* $C/out/runs/$R/"); s = s[:i] + add + "\n" + s[i:]
        w(run, s)
for f in ("tQa", "tQb"):
    name, s = M.math2_plan("phi", f, "grpo2", "--lr,1e-4,--kl_beta,0,--steps,450")
    s = s.replace("timeout 34000 python cot_grpo.py", "timeout 70000 python cot_grpo.py")
    add = ("mkdir -p $W/ck_evals\nfor set in train heldout; do case $set in train) DF=$D/m2data/lab_%s.jsonl; KT=0;; heldout) DF=$D/m2data/heldout.jsonl; KT=1;; esac; "
           "[ -s $DF ] && timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $W/grpo/ck300 --data $DF --n 1 --temperature 0 "
           "--out $W/ck_evals/eval_ck300_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1; done\n") % f
    i = s.index("gcloud storage cp -q -r $W/* $C/math2/out/runs/$R/"); s = s[:i] + add + "\n" + s[i:]
    w(name, s)
print(len(out), " ".join(out))
