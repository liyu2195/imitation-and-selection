# run wild_e6q (Claude for Liang, 13 Dec 2026): single-GPU workers of the E6 bucket queue:
# BroRL and JustRL on E1's verified keys and controls; DAPO overlap; classification. One worker per GPU (wild_queue2.py).
export VLLM_USE_FLASHINFER_SAMPLER=0
O=$C/wild/e6
cd $D; mkdir -p e6q && cd e6q
gcloud storage cp -q "$C/wild/e1code/*" . > /dev/null 2>&1
for f in wild_gen.py wild_queue2.py wild_merge.py e6_dapo.py; do [ -s $f ] || { echo "code $f missing"; exit 1; }; done
pip install -q "math-verify[antlr4_13_2]" datasets openai-harmony 2>&1 | tail -1
python -c "import math_verify, datasets, vllm; print('deps ok; vllm', vllm.__version__)" || exit 1
G=$(nvidia-smi -L | wc -l); echo "$HOSTNAME: $G GPUs"
for g in $(seq 0 $((G - 1))); do
  mkdir -p g$g; cp *.py *.sh g$g/ 2>/dev/null
  ( cd g$g && CUDA_VISIBLE_DEVICES=$g python wild_queue2.py --root $O --gpus 1 --idle_max 1800 > queue.log 2>&1; gcloud storage cp -q queue.log $O/queue/logs/${HOSTNAME}_g$g.queue.log > /dev/null 2>&1 ) &
  sleep 20
done
wait
