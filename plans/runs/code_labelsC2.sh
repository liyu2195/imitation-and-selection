# code benchmark, strong coder teacher (Claude for Liang, 5 Dec 2026): Qwen2.5-Coder-7B-Instruct's 8 sampled programs (T 0.8) on every
# sibling of the three passes. Output: <bucket>/acl_st/cot/code/labelsC/.
cd $D; mkdir -p cblC2 && cd cblC2; O=$C/code/labelsC; M=Qwen/Qwen2.5-Coder-7B-Instruct
gcloud storage cp -q "$C/code/bench/*.py" . > /dev/null 2>&1
gcloud storage cp -q $C/code/sib/sib_em.jsonl $C/code/sib/sib_p2.jsonl $C/code/sib/sib_p3.jsonl . > /dev/null 2>&1
[ -s sib_em.jsonl ] && [ -s sib_p2.jsonl ] && [ -s sib_p3.jsonl ] || { echo "inputs missing"; exit 1; }
cat sib_em.jsonl sib_p2.jsonl sib_p3.jsonl > sib_all3.jsonl
f=t8_sib_all3_$(basename $M).jsonl
if ! gcloud storage ls $O/$f > /dev/null 2>&1; then
  timeout 20000 python code_scout.py sample --pool sib_all3.jsonl --model $M --n 8 --temperature 0.8 --keep_code 1 --keep_text 1 --chunk 1000 --out $f 2>&1 | grep -v -i warn | tail -1
  [ -s $f ] && gcloud storage cp -q $f $O/ > /dev/null 2>&1 && echo "done $(date -u) on $HOSTNAME" | gcloud storage cp - $O/RUN_sib.done > /dev/null 2>&1
fi
