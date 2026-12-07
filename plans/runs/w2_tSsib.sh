# wave 2: teacher tS (HuggingFaceTB/SmolLM2-1.7B-Instruct), 8 samples on every checked sibling (for the held-out battery; no student involved)
cd $D/code; gcloud storage cp -q $C/labels/sib_all.jsonl $D/data/ > /dev/null 2>&1
timeout 9000 python cot_sample.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --data $D/data/sib_all.jsonl --n 8 --out $D/out/tS_sib.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -2
[ -s $D/out/tS_sib.jsonl ] && gcloud storage cp -q $D/out/tS_sib.jsonl $C/out/teachers/ && echo "uploaded tS sib"
