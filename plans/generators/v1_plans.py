# Plans for the arXiv v1 runs (Claude for Liang, 5 Dec 2026 03:55 UTC): MATH v2 gold RS1 + matched 10% audits (q3, phi, q7 on tQa / tSa),
# RS3 (q3 x 4 files, q7 tQ pair), uninterrupted 450-step strong RL for q3 (x 4; mid eval at 150 plus a checkpoint eval at 300; trainer
# timeout raised to 70,000 s since MATH steps take ~2 min), and the GSM8K seed-2 strong-RL continuation 450 -> 900 (q15 tQ pair).
import math2_plans as M, cont_plans2 as CP
out = []
def w(name, s):
    open(f"plans/{name}.sh", "w").write(s); out.append(name)
for st in ("q3", "phi", "q7"):
    w(*M.math2_plan(st, "gold", "rs1"))
    for f in ("tQa", "tSa"):
        for a in ("la10", "df10", "rd10"):
            w(*M.math2_plan(st, f"{f}.{a}.{st}", "rs1"))
for st, fs in (("q3", ("tQa", "tQb", "tSa", "tSb")), ("q7", ("tQa", "tQb"))):
    for f in fs:
        w(*M.math2_plan(st, f, "rs3"))
for f in ("tQa", "tQb", "tSa", "tSb"):
    name, s = M.math2_plan("q3", f, "grpo2", "--lr,1e-4,--kl_beta,0,--steps,450")
    assert "timeout 34000 python cot_grpo.py" in s and "STEPS=450; MID=150" in s
    s = s.replace("timeout 34000 python cot_grpo.py", "timeout 70000 python cot_grpo.py")
    add = ("mkdir -p $W/ck_evals\nfor set in train heldout; do case $set in train) DF=$D/m2data/lab_%s.jsonl; KT=0;; heldout) DF=$D/m2data/heldout.jsonl; KT=1;; esac; "
           "[ -s $DF ] && timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $W/grpo/ck300 --data $DF --n 1 --temperature 0 "
           "--out $W/ck_evals/eval_ck300_$set.jsonl --keep_text $KT 2>&1 | grep -v -i warn | tail -1; done\n") % f
    i = s.index("gcloud storage cp -q -r $W/* $C/math2/out/runs/$R/")
    s = s[:i] + add + "\n" + s[i:]
    w(name, s)
for f in ("tQa", "tQb"):
    w(*CP.cont_plan2("q15", f, "--lr,1e-4,--kl_beta,0,--seed,2", 450, 900, mid=675, every=75,
                     src=f"q15_{f}_grpo2_lr1e-4b0s2steps450", ck_evals=(525, 600, 750, 825), mid_test=True))
print(len(out)); print(" ".join(out))
