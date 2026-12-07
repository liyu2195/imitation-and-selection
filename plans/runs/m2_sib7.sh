# MATH v2 held-out siblings, shard 7/8: versions written by Llama-3.1-8B-Instruct (bucket copy) and checked by DeepSeek-R1-Distill-Llama-8B,
# both outside every tested student and teacher family; no student or teacher is involved here (Claude for Liang, 4 Dec 2026)
cd $D/code; mkdir -p $D/m2 $D/models $D/out/m2
gcloud storage ls $C/math2/siblings/msib2_7.jsonl > /dev/null 2>&1 && { echo "msib2_7 already done"; exit 0; }
for f in math_train.jsonl math_train_sol.jsonl; do gcloud storage cp -q $C/math/data/$f $D/m2/ > /dev/null 2>&1; done
if ! gcloud storage cp -q $C/math2/siblings/cand_7.jsonl $D/out/m2/ > /dev/null 2>&1; then
  [ -s $D/models/Llama-3.1-8B-Instruct/config.json ] || gcloud storage cp -q -r $GS/models/meta-llama/Llama-3.1-8B-Instruct $D/models/ > /dev/null 2>&1
  timeout 7200 python cot_sib2.py --model $D/models/Llama-3.1-8B-Instruct --data $D/m2/math_train.jsonl --raw $D/m2/math_train_sol.jsonl --k 8 --shard 7/8 --out $D/out/m2/cand_7.jsonl 2>&1 | grep -v -i warn | tail -2
  [ -s $D/out/m2/cand_7.jsonl ] && gcloud storage cp -q $D/out/m2/cand_7.jsonl $C/math2/siblings/ > /dev/null 2>&1 && echo uploaded cand_7
fi
timeout 25000 python cot_sib_check.py --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B --cands $D/out/m2/cand_7.jsonl --out $D/out/m2/msib2_7.jsonl 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/m2/msib2_7.jsonl ] && gcloud storage cp -q $D/out/m2/msib2_7.jsonl $C/math2/siblings/ > /dev/null 2>&1 && echo uploaded msib2_7
