# wave 1: teacher tS (HuggingFaceTB/SmolLM2-1.7B-Instruct), 8 samples per problem on GSM8K train and test (Claude for Liang, 4 Dec 2026)
cd $D/code
for s in train test; do
  timeout 5400 python cot_sample.py --model HuggingFaceTB/SmolLM2-1.7B-Instruct --data $D/data/gsm_$s.jsonl --n 8 --out $D/out/tS_$s.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -3
  [ -s $D/out/tS_$s.jsonl ] && gcloud storage cp -q $D/out/tS_$s.jsonl $C/out/teachers/ && echo "uploaded tS_$s"
done
