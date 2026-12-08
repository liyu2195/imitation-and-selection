# Prepare the integer-answer MATH train/test sets and the reference solutions for sibling generation.
set -e
cd "$D/code"
python math_prep.py "$D/data"
gcloud storage cp -q "$D/data/math_train.jsonl" "$D/data/math_test.jsonl" \
    "$D/data/math_meta.json" "$D/data/math_train_sol.jsonl" "$C/math/data/"
