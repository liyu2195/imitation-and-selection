# untrained student phi (microsoft/Phi-4-mini-instruct): greedy answers on every training problem and on the held-out battery (baseline for every run)
cd $D/code; W=$D/out/base_phi; mkdir -p $W
timeout 3600 python cot_sample.py --model microsoft/Phi-4-mini-instruct --data $D/data/gsm_train.jsonl --n 1 --temperature 0 --out $W/train_greedy.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
for w in $(seq 1 60); do gcloud storage cp -q $C/labels/heldout.jsonl $D/data/ > /dev/null 2>&1 && break; sleep 60; done
[ -s $D/data/heldout.jsonl ] && timeout 3600 python cot_sample.py --model microsoft/Phi-4-mini-instruct --data $D/data/heldout.jsonl --n 1 --temperature 0 --out $W/heldout_greedy.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1
[ -s $D/data/heldout.jsonl ] && timeout 3600 python cot_sample.py --model microsoft/Phi-4-mini-instruct --data $D/data/heldout.jsonl --n 8 --temperature 0.8 --out $W/heldout_s8.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
gcloud storage cp -q -r $W $C/out/ && echo "uploaded base phi"
