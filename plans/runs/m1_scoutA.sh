# MATH scouting m1_scoutA (Claude for Liang, 4 Dec 2026): integer-answer MATH subset, then 8 chain-of-thought samples on 1,000 random training
# problems per model, to measure each model's error rate before choosing teachers and students.
cd $D/code; pip install -q datasets 2>&1 | tail -1
python math_prep.py $D/data 2>&1 | tail -2
gcloud storage cp -q $D/data/math_train.jsonl $D/data/math_test.jsonl $D/data/math_meta.json $C/math/data/ > /dev/null 2>&1
python -c "
import json, random
rows = [json.loads(l) for l in open('$D/data/math_train.jsonl')]
for r in random.Random(20261204).sample(rows, 1000): print(json.dumps(r))
" > $D/data/math_scout.jsonl
mkdir -p $D/out/scout
for M in Qwen/Qwen2.5-0.5B-Instruct Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-Math-1.5B-Instruct HuggingFaceTB/SmolLM2-1.7B-Instruct ibm-granite/granite-3.1-2b-instruct; do
  tag=$(echo $M | tr '/' '_')
  timeout 3000 python cot_sample.py --model $M --data $D/data/math_scout.jsonl --n 8 --temperature 0.8 --max_tokens 1024 --max_model_len 3072 --out $D/out/scout/$tag.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
  gcloud storage cp -q $D/out/scout/$tag.jsonl $C/math/scout/ > /dev/null 2>&1
done
echo "scout m1_scoutA done"
