# code benchmark, strong coder teacher (Claude for Liang, 5 Dec 2026): Qwen2.5-Coder-7B-Instruct's 8 sampled programs (T 0.8) on every
# pool problem; its majority signature is the label, as for the two weak teachers. Output: <bucket>/acl_st/cot/code/labelsC/.
cd $D; mkdir -p cblC1 && cd cblC1; O=$C/code/labelsC; M=Qwen/Qwen2.5-Coder-7B-Instruct
gcloud storage cp -q "$C/code/bench/*.py" . > /dev/null 2>&1; gcloud storage cp -q $C/code/pool_em.jsonl . > /dev/null 2>&1
[ -s pool_em.jsonl ] || { echo "inputs missing"; exit 1; }
f=t8_pool_em_$(basename $M).jsonl
if ! gcloud storage ls $O/$f > /dev/null 2>&1; then
  timeout 14000 python code_scout.py sample --pool pool_em.jsonl --model $M --n 8 --temperature 0.8 --keep_code 1 --keep_text 1 --chunk 1000 --out $f 2>&1 | grep -v -i warn | tail -1
  [ -s $f ] && gcloud storage cp -q $f $O/ > /dev/null 2>&1 && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN_pool.done > /dev/null 2>&1
fi
