# movement ruler, q15 on the tQ pair (Claude for Liang, 4 Dec 2026): per-token KL of each saved adapter from the untrained student, on the
# untrained student's own greedy replies to a fixed 500-problem set (code/mk_move_set.py, code/movement.py). Resumable: adapters already
# measured (movement.jsonl in the bucket) are skipped, so the same plan adds the RL dose adapters later.
cd $D/code; M=Qwen/Qwen2.5-1.5B-Instruct; R=move_q15_tQ; W=$D/out/runs/$R; mkdir -p $W $D/adapters
gcloud storage cp -q $C/labels/move_set_q15_tQ.jsonl $C/labels/move_list_q15_tQ.txt $D/data/ > /dev/null 2>&1
gcloud storage cp -q $C/out/runs/$R/replies.jsonl $C/out/runs/$R/movement.jsonl $W/ > /dev/null 2>&1
if [ ! -s $W/replies.jsonl ]; then
  timeout 3600 python cot_sample.py --model $M --data $D/data/move_set_q15_tQ.jsonl --n 1 --temperature 0 --out $W/replies.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
  gcloud storage cp -q $W/replies.jsonl $C/out/runs/$R/ > /dev/null 2>&1
fi
: > $W/adapters.txt; touch $W/movement.jsonl
while read name src; do
  [ -z "$name" ] && continue; grep -q "\"name\": \"$name\"" $W/movement.jsonl && continue
  mkdir -p $D/adapters/$name; gcloud storage cp -q "$C/out/runs/$src/*" $D/adapters/$name/ > /dev/null 2>&1
  [ -s $D/adapters/$name/adapter_config.json ] && printf "%s\t%s\n" "$name" "$D/adapters/$name" >> $W/adapters.txt
done < $D/data/move_list_q15_tQ.txt
echo "adapters to measure: $(wc -l < $W/adapters.txt)"
timeout 20000 python movement.py --student $M --set $D/data/move_set_q15_tQ.jsonl --replies $W/replies.jsonl --adapters $W/adapters.txt --out $W/movement.jsonl 2>&1 | grep -v -i warn | tail -80
gcloud storage cp -q $W/replies.jsonl $W/movement.jsonl $W/adapters.txt $C/out/runs/$R/ > /dev/null 2>&1
if [ -s $W/movement.jsonl ]; then
  echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
else
  echo "failed $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/runs/$R/RUN.failed > /dev/null 2>&1; echo "$R FAILED"
fi
