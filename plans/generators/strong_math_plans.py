# Plans of the strong-teacher study on MATH (Claude for Liang Yue, 6 Dec 2026; forecasts/strong_math_forecast_2026-12-06.md).
# Teachers t7 = Qwen2.5-7B and tF = Phi-4-mini (labels: code/mk_strong_math.py); students q15 = Qwen2.5-1.5B and q3 = Qwen2.5-3B.
# Every run is the MATH plan of the same learner in the paper's MATH table (math2_plans.py: same trainer, settings and evaluations),
# with the new label and distillation files. Per pair: LoRA distillation on files a and b and on the all-true file (the teacher's own
# correct reasoning), one round of rejection sampling on a and b, strong RL (learning rate 1e-4, 150 steps) on a and b. Qwen2.5-1.5B
# also gets its all-true rejection-sampling and RL runs (Qwen2.5-3B has them) and full fine-tuning distillation (every parameter,
# learning rate 2e-5, cosine decay, 3 epochs) on a, b and the all-true file; a whole fine-tuned model is deleted after its evaluations.
# Also writes the sampling plans: mt_s_q15 (untrained Qwen2.5-1.5B: shared round-1 rollouts, 16 tries per training problem, greedy test)
# and m2s_sib_<T> (a teacher's 8 votes on the checked siblings of its wrong rows).
import math2_plans as M2
PAIRS = [("q15", "t7"), ("q3", "t7"), ("q15", "tF")]
TMODEL = {"t7": "Qwen/Qwen2.5-7B-Instruct", "tF": "microsoft/Phi-4-mini-instruct"}
RL = "--lr,1e-4,--kl_beta,0"; FULL = "--full,1,--lr,2e-5,--epochs,3,--cosine,1"
WAIT = "for w in $(seq 1 90); do gcloud storage ls $C/math2/samples/q15_r1.jsonl.gz > /dev/null 2>&1 && break; sleep 60; done   # the shared round-1 rollouts (plan mt_s_q15)\n"
def write(spec):
    name, s = M2.math2_plan(*spec.split(":")); parts = spec.split(":")
    if parts[2] == "rs1" and parts[0] == "q15":
        i = s.index("if gcloud storage cp -q $C/math2/samples/q15_r1.jsonl.gz"); s = s[:i] + WAIT + s[i:]
    if len(parts) > 3 and "--full" in parts[3]:
        a = "gcloud storage cp -q -r $W/* $C/math2/out/runs/$R/"; assert s.count(a) == 1
        s = s.replace(a, "rm -rf $W/sft/adapter   # the whole model is not kept\n" + a)
        b = "timeout 14000 python cot_sft.py "; assert s.count(b) == 1; s = s.replace(b, "export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\n" + b)
    s = s.replace("(Claude for Liang, 4 Dec 2026)", "(Claude for Liang, 6 Dec 2026; strong-teacher study on MATH)")
    open(f"plans/{name}.sh", "w").write(s); return name
out = []
for st, T in PAIRS:
    l = T[1]
    out += [write(f"{st}:{T}{h}:dsft{l}") for h in "ab"] + [write(f"{st}:gold:dsft{l}")]
    out += [write(f"{st}:{T}{h}:rs1") for h in "ab"] + [write(f"{st}:{T}{h}:grpo2:{RL}") for h in "ab"]
    if st == "q15": out += [write(f"{st}:{T}{h}:dsft{l}:{FULL}") for h in "ab"] + [write(f"{st}:gold:dsft{l}:{FULL}")]
out += [write("q15:gold:rs1"), write(f"q15:gold:grpo2:{RL}")]
S = "2>&1 | grep -v -i warn | tail -2"; M = "Qwen/Qwen2.5-1.5B-Instruct"; X = "--max_tokens 1024 --max_model_len 3072"
open("plans/mt_s_q15.sh", "w").write(f"""# MATH untrained student q15 ({M}): shared round-1 rollouts (8 samples, T 0.8, seed 1, with text), 16 samples per training problem, greedy on test (Claude for Liang, 6 Dec 2026)
cd $D/code; for f in math_train.jsonl math_test.jsonl; do gcloud storage cp -q $C/math/data/$f $D/data/ > /dev/null 2>&1; done
mkdir -p $D/out/math; gcloud storage cp -q $C/math2/labels/lab_gold.jsonl $D/data/m2_lab_gold.jsonl > /dev/null 2>&1
timeout 9000 python cot_sample.py {X} --model {M} --data $D/data/m2_lab_gold.jsonl --n 8 --temperature 0.8 --out $D/out/math/q15_r1.jsonl --keep_text 1 --seed 1 {S}
[ -s $D/out/math/q15_r1.jsonl ] && gzip -kf $D/out/math/q15_r1.jsonl && gcloud storage cp -q $D/out/math/q15_r1.jsonl.gz $C/math2/samples/q15_r1.jsonl.gz > /dev/null 2>&1 && echo uploaded q15_r1
timeout 9000 python cot_sample.py --model {M} --data $D/data/math_train.jsonl --n 16 {X} --out $D/out/math/q15_train16.jsonl --keep_text 0 {S}
timeout 3600 python cot_sample.py --model {M} --data $D/data/math_test.jsonl --n 1 --temperature 0 {X} --out $D/out/math/q15_test_greedy.jsonl --keep_text 0 {S}
for f in q15_train16 q15_test_greedy; do [ -s $D/out/math/$f.jsonl ] && gcloud storage cp -q $D/out/math/$f.jsonl $C/math/students/ > /dev/null 2>&1 && echo uploaded $f; done
""")
out.append("mt_s_q15")
for T, m in TMODEL.items():
    open(f"plans/m2s_sib_{T}.sh", "w").write(f"""# MATH strong-teacher study: teacher {T} ({m}), 8 votes on the checked siblings of its wrong rows (Claude for Liang, 6 Dec 2026)
cd $D/code; mkdir -p $D/out/m2strong; gcloud storage cp -q $C/math2/strong/sib_{T}.jsonl $D/data/ > /dev/null 2>&1
timeout 12000 python cot_sample.py --model {m} --data $D/data/sib_{T}.jsonl --n 8 {X} --out $D/out/m2strong/{T}_sib.jsonl --keep_text 0 {S}
[ -s $D/out/m2strong/{T}_sib.jsonl ] && gcloud storage cp -q $D/out/m2strong/{T}_sib.jsonl $C/math2/strong/ > /dev/null 2>&1 && echo uploaded {T}_sib
""")
    out.append(f"m2s_sib_{T}")
print(len(out)); print(" ".join(out))

# Addendum 1 (6 Dec 2026, 21:10 UTC): settings search on the ALL-TRUE file only, for Qwen2.5-1.5B. The filed settings did not raise test
# accuracy for full fine-tuning (2e-5, 3 epochs) on either teacher, nor for LoRA on Phi-4-mini's file. These plans train the all-true
# distillation twin at other settings; the choice among settings uses the all-true test gain only (forecast file, Addendum 1).
SWEEP = ["--full,1,--lr,1e-5,--epochs,1,--cosine,1", "--full,1,--lr,5e-6,--epochs,2,--cosine,1", "--full,1,--lr,2e-5,--epochs,1,--cosine,1", "--epochs,1"]
sw = [write(f"q15:gold:dsft{l}:{x}") for l in "7F" for x in SWEEP]
print(len(sw)); print(" ".join(sw))
