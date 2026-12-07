# wave 2: teacher tQ (Qwen/Qwen2.5-0.5B-Instruct), 8 samples on every checked sibling (for the held-out battery; no student involved)
cd $D/code; gcloud storage cp -q $C/labels/sib_all.jsonl $D/data/ > /dev/null 2>&1
timeout 9000 python cot_sample.py --model Qwen/Qwen2.5-0.5B-Instruct --data $D/data/sib_all.jsonl --n 8 --out $D/out/tQ_sib.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/tQ_sib.jsonl ] && gcloud storage cp -q $D/out/tQ_sib.jsonl $C/out/teachers/ && echo "uploaded tQ sib"
