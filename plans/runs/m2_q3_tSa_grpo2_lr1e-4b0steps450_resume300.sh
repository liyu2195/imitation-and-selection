# Resume of MATH v2 run q3_tSa_grpo2_lr1e-4b0steps450 on the same disk (Claude for Liang, 5 Dec 2026). The Flex-start machine stops after 10 hours, near step 330;
# training continues from the step-300 checkpoint (LoRA weights; AdamW restarts from zero moments, as in the GSM8K 450 -> 900 runs), with the
# data order and rollout seeds of steps 301-450 of an uninterrupted run. Logs are cut back to step 300 first. Then the planned evaluations.
cd $D/code; M=Qwen/Qwen2.5-3B-Instruct; R=q3_tSa_grpo2_lr1e-4b0steps450; W=$D/out/m2runs/$R; F=lab_tSa.jsonl
gcloud storage ls $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
[ -f $W/grpo/ck300/adapter_config.json ] || { echo "no ck300 on this disk"; exit 1; }
gcloud storage cp -q $C/math/data/math_test.jsonl $D/m2data/ > /dev/null 2>&1; gcloud storage cp -q $C/math2/labels/$F $D/m2data/ > /dev/null 2>&1
if [ ! -f $W/grpo/ck450/adapter_config.json ]; then
  python - $W/grpo <<'PY'
import json, os, sys, shutil
d = sys.argv[1]
for f in ("samples.jsonl", "train_log.jsonl"):
    p = os.path.join(d, f)
    if os.path.exists(p):
        rows = [l for l in open(p) if l.strip() and json.loads(l).get("step", 0) <= 300]
        open(p, "w").writelines(rows)
for s in range(325, 451, 25):
    shutil.rmtree(os.path.join(d, f"ck{s}"), ignore_errors=True)
PY
  echo "optimizer restarted at step 300 (10-hour machine limit); steps 301-450 resumed $(date -u) on $HOSTNAME" > $W/RESUMED.txt
  ( while sleep 180; do gcloud storage cp -q $W/grpo/train_log.jsonl $C/math2/out/runs/$R/grpo/train_log.jsonl > /dev/null 2>&1; done ) & LIVE=$!
  timeout 30000 python cot_grpo.py --max_new 1024 --student $M --data $D/m2data/$F --out $W/grpo --gen_chunk 128 --micro 4 --lr 1e-4 --kl_beta 0 --steps 450 --temperature 1.0 --top_p 1.0 --tis_cap 2 --init_adapter $W/grpo/ck300 --start_step 301 --ck_steps 325,350,375,400,425,450 2>&1 | tee $W/trainer_resume.log | grep -v -i warn | tail -4
  kill $LIVE 2> /dev/null
fi
[ -f $W/grpo/ck450/adapter_config.json ] || { echo "$R: no ck450 after resume"; exit 1; }
gcloud storage cp -q $C/math2/labels/heldout.jsonl $D/m2data/ > /dev/null 2>&1
ev(){ ck=$1; out=$2; set=$3
  case $set in train) DF=$D/m2data/$F; KT=0;; test) DF=$D/m2data/math_test.jsonl; KT=1;; heldout) DF=$D/m2data/heldout.jsonl; KT=1;; esac
  [ -s $out ] && [ $(wc -l < $out) -ge $(wc -l < $DF) ] && return 0
  timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $W/grpo/ck$ck --data $DF --n 1 --temperature 0 --out $out --keep_text $KT 2>&1 | grep -v -i warn | tail -1; }
mkdir -p $W/ck_evals
for s in train test heldout; do ev 450 $W/eval_end_$s.jsonl $s; done
for s in train heldout; do ev 150 $W/eval_mid_$s.jsonl $s; done
for s in train heldout; do ev 300 $W/ck_evals/eval_ck300_$s.jsonl $s; done
gcloud storage cp -q -r $W/* $C/math2/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/eval_end_train.jsonl ] && [ -s $W/eval_end_test.jsonl ]; then echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/math2/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"; fi
