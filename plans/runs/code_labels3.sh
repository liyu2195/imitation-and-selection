# code benchmark, step 1c (Claude for Liang, 5 Dec 2026): the teachers' 8 samples (T 0.8) on the pass-2 siblings, and every student's
# greedy answer (T 0) on all siblings (pass 1 + pass 2) and on the pool, the untrained baseline for inheritance and correction and for
# test pass@1 (greedy-vs-greedy, as on GSM8K and MATH). Outputs: <bucket>/acl_st/cot/code/labels2/.
cd $D; mkdir -p cbl3 && cd cbl3; O=$C/code/labels2
gcloud storage cp -q "$C/code/bench/*.py" . > /dev/null 2>&1
gcloud storage cp -q $C/code/pool_em.jsonl $C/code/sib/sib_em.jsonl $C/code/sib/sib_p2.jsonl . > /dev/null 2>&1
[ -s pool_em.jsonl ] && [ -s sib_em.jsonl ] && [ -s sib_p2.jsonl ] || { echo "inputs missing"; exit 1; }
cat sib_em.jsonl sib_p2.jsonl > sib_all.jsonl
ok=1
for M in Qwen/Qwen2.5-0.5B-Instruct HuggingFaceTB/SmolLM2-1.7B-Instruct; do
  f=t8_sib_p2_$(basename $M).jsonl; gcloud storage ls $O/$f > /dev/null 2>&1 && continue
  timeout 7200 python code_scout.py sample --pool sib_p2.jsonl --model $M --n 8 --temperature 0.8 --keep_code 1 --keep_text 1 --chunk 1000 --out $f 2>&1 | grep -v -i warn | tail -1
  [ -s $f ] && gcloud storage cp -q $f $O/ > /dev/null 2>&1 || ok=0
done
for M in Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct microsoft/Phi-4-mini-instruct Qwen/Qwen2.5-7B-Instruct; do
  for set in sib_all pool_em; do f=g1_${set}_$(basename $M).jsonl; gcloud storage ls $O/$f > /dev/null 2>&1 && continue
    timeout 7200 python code_scout.py sample --pool $set.jsonl --model $M --n 1 --temperature 0 --chunk 1000 --out $f 2>&1 | grep -v -i warn | tail -1
    [ -s $f ] && gcloud storage cp -q $f $O/ > /dev/null 2>&1 || ok=0
  done
done
[ $ok = 1 ] && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN_c.done > /dev/null 2>&1
