# strong-teacher screen, untrained student q05 (Qwen2.5-0.5B-Instruct): 16 tries on every GSM8K training problem (reachability), greedy on
# test, and its own round-1 rollouts (8 per problem, with text, the settings of every rs1 plan) (Claude for Liang, 6 Dec 2026).
cd $D/code; R=sp0_q05; W=$D/out/strong/q05; mkdir -p $W; M=Qwen/Qwen2.5-0.5B-Instruct
gcloud storage ls $C/out/strong/q05/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
timeout 7200 python cot_sample.py --model $M --data $D/data/gsm_train.jsonl --n 16 --temperature 0.8 --out $W/q05_train16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 1800 python cot_sample.py --model $M --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/q05_test_greedy.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q $W/q05_train16.jsonl $W/q05_test_greedy.jsonl $C/out/strong/q05/ > /dev/null 2>&1
timeout 7200 python cot_sample.py --model $M --data $D/data/gsm_train.jsonl --n 8 --temperature 0.8 --out $W/samples_r1.jsonl --keep_text 1 --seed 1 2>&1 | grep -v -i warn | tail -1
gzip -f $W/samples_r1.jsonl; gcloud storage cp -q -r $W/* $C/out/strong/q05/ > /dev/null 2>&1
[ -s $W/samples_r1.jsonl.gz ] && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/strong/q05/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
