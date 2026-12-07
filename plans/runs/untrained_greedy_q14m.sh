# Untrained Qwen2.5-14B decoded greedily on the MATH v2 siblings the crossover analysis uses (teacher-error items, >= 4 of 8 votes, parent in
# half A or B, either teacher), the matched baseline for inheritance and correction (Claude for Liang, 5 Dec 2026). The full held-out pass
# (15,652 items) exceeded its 2-hour limit on one A100. Output: <bucket>/acl_st/cot/greedy0/q14_math_heldout_greedy.jsonl.
cd $D/code; O=$C/greedy0; mkdir -p $D/g0
gcloud storage ls $O/q14_math_heldout_greedy.jsonl > /dev/null 2>&1 && { echo "already done"; exit 0; }
gcloud storage cp -q $C/math2/labels/heldout_q14sub.jsonl $D/g0/math_sub.jsonl > /dev/null 2>&1
[ -s $D/g0/math_sub.jsonl ] || { echo "input missing"; exit 1; }
timeout 9000 python cot_sample.py --gpu_mem 0.9 --max_tokens 1024 --max_model_len 3072 --model Qwen/Qwen2.5-14B-Instruct --data $D/g0/math_sub.jsonl --n 1 --temperature 0 --out $D/g0/q14_math_heldout_greedy.jsonl --keep_text 0 2>&1 | grep -v -i warn | tail -1
[ -s $D/g0/q14_math_heldout_greedy.jsonl ] && gcloud storage cp -q $D/g0/q14_math_heldout_greedy.jsonl $O/ > /dev/null 2>&1 && echo uploaded
