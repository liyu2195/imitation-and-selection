# strong-teacher screen, untrained student smol (SmolLM2-1.7B-Instruct): 16 tries on every GSM8K training problem (reachability), greedy on
# test, and its own round-1 rollouts (8 per problem, with text, the settings of every rs1 plan) (Claude for Liang, 6 Dec 2026).
cd $D/code; R=sp0_smol; W=$D/out/strong/smol; mkdir -p $W; M=HuggingFaceTB/SmolLM2-1.7B-Instruct
gcloud storage ls $C/out/strong/smol/RUN.done > /dev/null 2>&1 && { echo "$R already done"; exit 0; }
timeout 7200 python cot_sample.py --model $M --data $D/data/gsm_train.jsonl --n 16 --temperature 0.8 --out $W/smol_train16.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
timeout 1800 python cot_sample.py --model $M --data $D/data/gsm_test.jsonl --n 1 --temperature 0 --out $W/smol_test_greedy.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q $W/smol_train16.jsonl $W/smol_test_greedy.jsonl $C/out/strong/smol/ > /dev/null 2>&1
timeout 7200 python cot_sample.py --model $M --data $D/data/gsm_train.jsonl --n 8 --temperature 0.8 --out $W/samples_r1.jsonl --keep_text 1 --seed 1 2>&1 | grep -v -i warn | tail -1
gzip -f $W/samples_r1.jsonl; gcloud storage cp -q -r $W/* $C/out/strong/smol/ > /dev/null 2>&1
[ -s $W/samples_r1.jsonl.gz ] && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $C/out/strong/smol/RUN.done > /dev/null 2>&1 && echo "$R uploaded"
