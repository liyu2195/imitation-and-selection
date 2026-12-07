# wave 1: teacher tQ (Qwen/Qwen2.5-0.5B-Instruct), 8 samples per problem on GSM8K train and test (Claude for Liang, 4 Dec 2026)
cd $D/code
for s in train test; do
  timeout 5400 python cot_sample.py --model Qwen/Qwen2.5-0.5B-Instruct --data $D/data/gsm_$s.jsonl --n 8 --out $D/out/tQ_$s.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -3
  [ -s $D/out/tQ_$s.jsonl ] && gcloud storage cp -q $D/out/tQ_$s.jsonl $C/out/teachers/ && echo "uploaded tQ_$s"
done
