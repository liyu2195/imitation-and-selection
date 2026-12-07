# code benchmark, step 1 (retry, part a; Claude for Liang, 5 Dec 2026): curated pool = easy + medium problems (5,764). Teachers: 8 samples
# (T 0.8, replies kept) on the pool and on the pass-1 siblings of those problems; students: 16 untrained tries (T 0.8) on the pool.
# Sampling in chunks of 1,000 problems (the whole-pool call killed the vLLM engine on the first attempt). Outputs: <bucket>/acl_st/cot/code/labels2/.
cd $D; mkdir -p cbl2 && cd cbl2; O=$C/code/labels2
gcloud storage cp -q "$C/code/bench/*.py" . > /dev/null 2>&1; gcloud storage cp -q $C/code/pool_em.jsonl $C/code/sib/sib_em.jsonl . > /dev/null 2>&1
[ -s pool_em.jsonl ] && [ -s sib_em.jsonl ] || { echo "inputs missing"; exit 1; }
ok=1
for M in Qwen/Qwen2.5-0.5B-Instruct HuggingFaceTB/SmolLM2-1.7B-Instruct; do
  for set in pool_em sib_em; do f=t8_${set}_$(basename $M).jsonl; gcloud storage ls $O/$f > /dev/null 2>&1 && continue
    timeout 7200 python code_scout.py sample --pool $set.jsonl --model $M --n 8 --temperature 0.8 --keep_code 1 --keep_text 1 --chunk 1000 --out $f 2>&1 | grep -v -i warn | tail -1
    [ -s $f ] && gcloud storage cp -q $f $O/ > /dev/null 2>&1 || ok=0; done
done
for M in Qwen/Qwen2.5-1.5B-Instruct Qwen/Qwen2.5-3B-Instruct; do
  f=s16_pool_em_$(basename $M).jsonl; gcloud storage ls $O/$f > /dev/null 2>&1 && continue
  timeout 9000 python code_scout.py sample --pool pool_em.jsonl --model $M --n 16 --temperature 0.8 --chunk 1000 --out $f 2>&1 | grep -v -i warn | tail -1
  [ -s $f ] && gcloud storage cp -q $f $O/ > /dev/null 2>&1 || ok=0
done
[ $ok = 1 ] && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN_a.done > /dev/null 2>&1
