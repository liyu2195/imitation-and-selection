# code benchmark (Claude for Liang, 5 Dec 2026): the untrained student's 16 sampled programs (T 0.8) on every sibling of the three passes,
# for reachability at the level of the sibling (does the untrained student ever give the teacher's wrong behaviour on that sibling).
# Output: <bucket>/acl_st/cot/code/labelsC/s16_sib_all3_<model>.jsonl.
cd $D; mkdir -p cbs16 && cd cbs16; O=$C/code/labelsC; M=Qwen/Qwen2.5-1.5B-Instruct
gcloud storage cp -q "$C/code/bench/*.py" . > /dev/null 2>&1
gcloud storage cp -q $C/code/sib/sib_em.jsonl $C/code/sib/sib_p2.jsonl $C/code/sib/sib_p3.jsonl . > /dev/null 2>&1
[ -s sib_em.jsonl ] && [ -s sib_p2.jsonl ] && [ -s sib_p3.jsonl ] || { echo "inputs missing"; exit 1; }
cat sib_em.jsonl sib_p2.jsonl sib_p3.jsonl > sib_all3.jsonl
f=s16_sib_all3_$(basename $M).jsonl
if ! gcloud storage ls $O/$f > /dev/null 2>&1; then
  timeout 20000 python code_scout.py sample --pool sib_all3.jsonl --model $M --n 16 --temperature 0.8 --chunk 1000 --out $f 2>&1 | grep -v -i warn | tail -1
  [ -s $f ] && gcloud storage cp -q $f $O/ > /dev/null 2>&1 && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN_s16_q15.done > /dev/null 2>&1
fi
