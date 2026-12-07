# wave 1: untrained student q7 (Qwen/Qwen2.5-7B-Instruct): 16 samples per training problem (answers only) and greedy on the test set
cd $D/code
timeout 7200 python cot_sample.py --model Qwen/Qwen2.5-7B-Instruct --data $D/data/gsm_train.jsonl --n 16 --out $D/out/q7_train16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -3
[ -s $D/out/q7_train16.jsonl ] && gcloud storage cp -q $D/out/q7_train16.jsonl $C/out/students/ && echo "uploaded train16"
timeout 3600 python cot_sample.py --model Qwen/Qwen2.5-7B-Instruct --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $D/out/q7_test_greedy.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -3
[ -s $D/out/q7_test_greedy.jsonl ] && gcloud storage cp -q $D/out/q7_test_greedy.jsonl $C/out/students/ && echo "uploaded test greedy"
