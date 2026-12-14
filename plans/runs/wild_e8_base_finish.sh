# run wild_e8_base_finish (Claude for Liang, 13 Dec 2026): the E8 task e8_base, unchanged command of wild/e8_queue_tasks.json (fd0c0c15), run
# outside the queue because its first attempt was cut off when the Flex machine reached its 4-hour limit (10:15 UTC). Same code
# ($C/wild/e7code), same inputs, same seed; time limit 27000 s. Writes the queue's done marker.
export VLLM_USE_FLASHINFER_SAMPLER=0
O=$C/wild/e8; N=e8_base
gcloud storage ls $O/queue/done/${N}__rc0 > /dev/null 2>&1 && { echo "$N already done"; exit 0; }
cd $D; mkdir -p e8f && cd e8f
gcloud storage cp -q "$C/wild/e7code/*" . > /dev/null 2>&1
[ -s wild_gen.py ] || { echo "code wild_gen.py missing"; exit 1; }
pip install -q "math-verify[antlr4_13_2]" datasets openai-harmony 2>&1 | tail -1
python -c "import math_verify, datasets, vllm; print('deps ok; vllm', vllm.__version__)" || exit 1
gcloud storage cp -q $O/e8_items.jsonl . || exit 1
echo "$HOSTNAME: start $N $(date -u +%FT%TZ)"; T0=$(date +%s)
timeout 27000 python wild_gen.py sample --data e8_items.jsonl --shard 0/1 --model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --tag base --n 32 --temperature 0.6 --top_p 0.95 --cap 32768 --seed 1 --keep_text 1 --chunk 40 --out s_e8_base.jsonl > task_$N.log 2>&1; RC=$?
for f in s_e8_base.jsonl s_e8_base.texts.jsonl.gz; do [ -f $f ] && gcloud storage cp -q $f $O/ > /dev/null 2>&1; done
gcloud storage cp -q task_$N.log $O/queue/logs/task_${N}_finish.log > /dev/null 2>&1
echo "$RC $HOSTNAME $(( $(date +%s) - T0 ))s finish-plan" > done.txt; gcloud storage cp -q done.txt $O/queue/done/${N}__rc$RC > /dev/null 2>&1
echo "$N rc $RC in $(( $(date +%s) - T0 ))s"; tail -2 task_$N.log | cut -c1-200
