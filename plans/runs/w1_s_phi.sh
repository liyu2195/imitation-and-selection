# wave 1: untrained student phi (microsoft/Phi-4-mini-instruct): 16 samples per training problem (answers only) and greedy on the test set
cd $D/code
timeout 7200 python cot_sample.py --model microsoft/Phi-4-mini-instruct --data $D/data/gsm_train.jsonl --n 16 --out $D/out/phi_train16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -3
[ -s $D/out/phi_train16.jsonl ] && gcloud storage cp -q $D/out/phi_train16.jsonl $C/out/students/ && echo "uploaded train16"
timeout 3600 python cot_sample.py --model microsoft/Phi-4-mini-instruct --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $D/out/phi_test_greedy.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -3
[ -s $D/out/phi_test_greedy.jsonl ] && gcloud storage cp -q $D/out/phi_test_greedy.jsonl $C/out/students/ && echo "uploaded test greedy"
