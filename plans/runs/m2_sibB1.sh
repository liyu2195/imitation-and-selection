# MATH v2 held-out siblings, boosted pass on the teachers' wrong problems (union of Qwen2.5-1.5B, Granite and Yi wrong sets, 2,222 problems),
# shard 1/8: versions written by DeepSeek-R1-Distill-Llama-8B (3 passes x 4 versions), checked by OpenMath2-Llama3.1-8B (4 solves, the
# majority must equal the program's integer); both outside every tested student family; no student or teacher involved (Claude for Liang, 5 Dec 2026)
cd $D/code; mkdir -p $D/m2 $D/out/m2
gcloud storage ls $C/math2/siblings/msib2B_1.jsonl > /dev/null 2>&1 && { echo "msib2B_1 already done"; exit 0; }
gcloud storage cp -q $C/math2/data/m2_wrongpool.jsonl $D/m2/ > /dev/null 2>&1; gcloud storage cp -q $C/math/data/math_train_sol.jsonl $D/m2/ > /dev/null 2>&1
for s in 1 2 3; do
  timeout 7200 python cot_sib2.py --model deepseek-ai/DeepSeek-R1-Distill-Llama-8B --data $D/m2/m2_wrongpool.jsonl --raw $D/m2/math_train_sol.jsonl --k 4 --shard 1/8 --seed $s --tag b$s --temp 0.6 --gen_tokens 8192 --max_model_len 10240 --out $D/out/m2/candB_1_$s.jsonl 2>&1 | grep -v -i warn | tail -1
done
cat $D/out/m2/candB_1_*.jsonl > $D/out/m2/candB_1.jsonl 2>/dev/null; gcloud storage cp -q $D/out/m2/candB_1.jsonl $C/math2/siblings/ > /dev/null 2>&1
timeout 7200 python cot_sib_check.py --model nvidia/OpenMath2-Llama3.1-8B --n 4 --temp 0.7 --max_tokens 2048 --max_model_len 4096 --cands $D/out/m2/candB_1.jsonl --out $D/out/m2/msib2B_1.jsonl 2>&1 | grep -v -i warn | tail -1
[ -s $D/out/m2/msib2B_1.jsonl ] && gcloud storage cp -q $D/out/m2/msib2B_1.jsonl $C/math2/siblings/ > /dev/null 2>&1 && echo uploaded msib2B_1
