# Extra arXiv-v1 checks (Claude for Liang, 5 Dec 2026 05:20 UTC; Liang 20:58 MT "run more before Monday"):
#  (C) strong RL 150 steps, seeds 3 and 4, q15 tQ pair (run-to-run noise);
#  (D) full fine-tuning instead of LoRA, q15 tQ pair: RS1 on the very samples of the LoRA RS1 runs (same admitted rows), and distillation;
#      cot_sft.py --full 1 (fp32 master weights, bf16 autocast), lr 1e-5, micro 4;
import gen_plans as G
out = []
def w(name, s): open(f"plans/{name}.sh", "w").write(s); out.append(name)
for sd in (3, 4):
    for f in ("tQa", "tQb"):
        w(*G.plan("q15", f, "grpo2", f"--lr,1e-4,--kl_beta,0,--seed,{sd}"))
for f in ("tQa", "tQb"):
    run, s = G.plan("q15", f, "rs1"); new = run + "full"
    s = s.replace(f"R={run};", f"R={new};").replace(f"# run {run}:", f"# run {new} (full fine-tuning, same round-1 samples as {run}):", 1)
    samp = [l for l in s.split("\n") if "python cot_sample.py" in l and "samples_r1" in l]; assert len(samp) == 1
    s = s.replace(samp[0], f"gcloud storage cp -q $C/out/runs/{run}/samples_r1.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo reused samples_r1 of {run} || {{ echo 'missing samples_r1 of {run}'; }}")
    assert s.count("python cot_sft.py ") == 1
    s = s.replace("python cot_sft.py ", "python cot_sft.py --full 1 --lr 1e-5 --micro 4 ")
    w(new, s)
    run, s = G.plan("q15", f, "dsftQ"); new = run + "full"
    s = s.replace(f"R={run};", f"R={new};").replace(f"# run {run}:", f"# run {new} (full fine-tuning):", 1)
    assert s.count("python cot_sft.py ") == 1
    s = s.replace("python cot_sft.py ", "python cot_sft.py --full 1 --lr 1e-5 --micro 4 ")
    w(new, s)
print(len(out), " ".join(out))
