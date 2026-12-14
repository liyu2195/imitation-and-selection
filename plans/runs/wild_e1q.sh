# run wild_e1q (Claude for Liang, 12 Dec 2026): single-GPU workers of the E1 / E4 bucket queue:
# one worker per GPU; each takes the next ready one-GPU or CPU task of acl_st/cot/wild/e1/queue/tasks.json (wild_queue2.py).
export VLLM_USE_FLASHINFER_SAMPLER=0
O=$C/wild/e1
cd $D; mkdir -p e1q && cd e1q
gcloud storage cp -q "$C/wild/e1code/*" . > /dev/null 2>&1
for f in wild_gen.py wild_queue2.py wild_merge.py eqfilter.py e1_data.py e1_ids.py e4_count.py e1_checker.sh; do [ -s $f ] || { echo "code $f missing"; exit 1; }; done
pip install -q "math-verify[antlr4_13_2]" datasets openai-harmony 2>&1 | tail -1
python -c "import math_verify, datasets, openai_harmony, vllm; print('deps ok; vllm', vllm.__version__)" || exit 1
G=$(nvidia-smi -L | wc -l); echo "$HOSTNAME: $G GPUs"
for g in $(seq 0 $((G - 1))); do
  mkdir -p g$g; cp *.py *.sh g$g/
  ( cd g$g && CUDA_VISIBLE_DEVICES=$g python wild_queue2.py --root $O --gpus 1 --idle_max 5400 > queue.log 2>&1; gcloud storage cp -q queue.log $O/queue/logs/${HOSTNAME}_g$g.queue.log > /dev/null 2>&1 ) &
  sleep 20
done
wait
