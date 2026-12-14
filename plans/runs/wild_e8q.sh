# run wild_e8q (Claude for Liang, 13 Dec 2026): single-GPU workers of the E8 bucket queue:
# seven models on the multiple-choice items with and without their options. One worker per GPU (wild_queue2.py).
export VLLM_USE_FLASHINFER_SAMPLER=0
O=$C/wild/e8
cd $D; mkdir -p e8q && cd e8q
gcloud storage cp -q "$C/wild/e7code/*" . > /dev/null 2>&1
for f in wild_gen.py wild_queue2.py; do [ -s $f ] || { echo "code $f missing"; exit 1; }; done
pip install -q "math-verify[antlr4_13_2]" datasets openai-harmony 2>&1 | tail -1
python -c "import math_verify, datasets, vllm; print('deps ok; vllm', vllm.__version__)" || exit 1
G=$(nvidia-smi -L | wc -l); echo "$HOSTNAME: $G GPUs"
for g in $(seq 0 $((G - 1))); do
  mkdir -p g$g; cp *.py *.sh g$g/ 2>/dev/null
  ( cd g$g && CUDA_VISIBLE_DEVICES=$g python wild_queue2.py --root $O --gpus 1 --idle_max 900 > queue.log 2>&1; gcloud storage cp -q queue.log $O/queue/logs/${HOSTNAME}_g$g.queue.log > /dev/null 2>&1 ) &
  sleep 20
done
wait
