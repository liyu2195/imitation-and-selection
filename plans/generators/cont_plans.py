# Continuation plans for RL (Claude for Liang, 4 Dec 2026). A 450-step run does not fit the 10-hour limit of the Flex A100s
# (about 81 s per step for Qwen-1.5B), so <run>_steps450 continues <run>_steps300 from its step-300 adapter: same data order and rollout
# seeds as an uninterrupted run (cot_grpo.py --start_step replays the order); only AdamW's moments restart from zero.
# Usage: python cont_plans.py q15:tQa q15:tQb q15:gold q15:pB   -> plans/<st>_<f>_grpo2_steps450.sh
import sys
import gen_plans as G

def cont_plan(st, f, frm=300, to=450, every=25):
    run, s = G.plan(st, f, "grpo2", f"--steps,{to}")
    src = f"{st}_{f}_grpo2_steps{frm}"
    s = s.replace(f"STEPS={to}; MID=150", f"STEPS={to}; MID={frm}")
    old_ck = "--ck_steps " + ",".join(str(x) for x in range(25, to + 1, 25))
    assert old_ck in s, "unexpected checkpoint list"
    s = s.replace(old_ck, f"--ck_steps {','.join(str(x) for x in range(frm + every, to + 1, every))} --start_step {frm + 1} --init_adapter $W/grpo/ck{frm}")
    get = (f"mkdir -p $W/grpo; gcloud storage cp -q -r $C/out/runs/{src}/grpo/ck{frm} $W/grpo/ > /dev/null 2>&1\n"
           f"[ -s $W/grpo/ck{frm}/adapter_model.safetensors ] || echo \"missing ck{frm} of {src}: the continuation cannot start\"\n")
    i = s.index("mkdir -p $W/grpo; ( while sleep")
    s = s[:i] + get + s[i:]
    s = s.replace(f"# run {run}:", f"# run {run} (continues {src} from step {frm}):", 1)
    assert "--start_step" in s and f"ck{frm}" in s
    return run, s

if __name__ == "__main__":
    for spec in sys.argv[1:]:
        run, s = cont_plan(*spec.split(":")); open(f"plans/{run}.sh", "w").write(s); print(run)
