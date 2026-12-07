# Untrained students decoded greedily (temperature 0, as every trained student is evaluated) on the GSM8K and MATH v2 held-out siblings,
# part a (Claude for Liang, 5 Dec 2026): the matched baseline for inheritance / correction. Outputs to <bucket>/acl_st/cot/greedy0/.
cd $D/code; O=$C/greedy0; mkdir -p $D/g0 && cd $D/g0
gcloud storage cp -q $C/labels/heldout.jsonl gsm_heldout.jsonl > /dev/null 2>&1; gcloud storage cp -q $C/math2/labels/heldout.jsonl math_heldout.jsonl > /dev/null 2>&1
cd $D/code; ok=1
for sm in q15:Qwen/Qwen2.5-1.5B-Instruct q3:Qwen/Qwen2.5-3B-Instruct q14:Qwen/Qwen2.5-14B-Instruct; do st=${sm%%:*}; M=${sm#*:}
  for b in gsm math; do f=${st}_${b}_heldout_greedy.jsonl; gcloud storage ls $O/$f > /dev/null 2>&1 && continue
    [ $st = q14 ] && [ $b = gsm ] && continue
    if [ $b = gsm ]; then X="--max_tokens 512 --max_model_len 2048"; else X="--max_tokens 1024 --max_model_len 3072"; fi
    timeout 7200 python cot_sample.py $X --model $M --data $D/g0/${b}_heldout.jsonl --n 1 --temperature 0 --out $D/g0/$f --keep_text 0 2>&1 | grep -v -i warn | tail -1
    [ -s $D/g0/$f ] && gcloud storage cp -q $D/g0/$f $O/ > /dev/null 2>&1 || ok=0
  done
done
[ $ok = 1 ] && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN_a.done > /dev/null 2>&1
