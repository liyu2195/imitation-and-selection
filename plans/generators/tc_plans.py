# Plans for the strong coder teacher's files tCa / tCb on the code benchmark (Claude for Liang, 5 Dec 2026): one round of rejection
# sampling and distillation of the teacher's own programs (dsftC), for q15 and q3; evaluated on heldout_C.jsonl (every sibling on which
# the coder teacher's majority is wrong with >= 2 of 8 votes) instead of the weak teachers' heldout.jsonl. Writes plans/c_<st>_tC<h>_*.sh
# and one queue plan per student and half (cC_<st><h>.sh: rs1 then dsftC).
import code_plans as CP
def tc(st, h, learner):
    if learner == "rs1": name, s = CP.code_plan(st, f"tC{h}", "rs1")
    else:
        name, s = CP.code_plan(st, f"tQ{h}", "dsftQ"); assert "dsft_tQ" + h in s
        s = s.replace(f"tQ{h}", f"tC{h}").replace("dsftQ", "dsftC"); name = f"c_{st}_tC{h}_dsftC"
    assert s.count("heldout.jsonl") == 2, s.count("heldout.jsonl")
    s = s.replace("heldout.jsonl", "heldout_C.jsonl"); assert "tQ" not in s and "dsftQ" not in s and f"R={st}_tC{h}_{learner}" in s
    return name, s
if __name__ == "__main__":
    for st in ("q15", "q3"):
        for h in "ab":
            parts = []
            for learner in ("rs1", "dsftC"):
                name, s = tc(st, h, learner); open(f"plans/{name}.sh", "w").write(s); parts.append(name)
            if st == "q15":
                description = ("one round of rejection sampling, then\n"
                               "# distillation of the teacher's programs")
            else:
                description = ("distillation of the teacher's programs, then one round of\n"
                               "# rejection sampling (after the shared round-1 samples exist)")
            q = (f"# code benchmark, strong coder teacher, {st} on file tC{h} (Claude for Liang, 5 Dec 2026): "
                 f"{description}; runs one after another; each sub-plan skips itself when its RUN.done exists.\n"
                 f"for R in {' '.join(parts if st == 'q15' else parts[::-1])}; do\n"
                 "  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo \"$R plan missing\"\ndone\n")
            open(f"plans/cC_{st}{h}.sh", "w").write(q); print(f"cC_{st}{h}", parts)
