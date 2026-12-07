#!/bin/bash
# Recompute every pooled analysis the paper uses (Claude for Liang Yue, 5 Dec 2026). Inheritance and correction are measured against the
# untrained student decoded greedily on the same siblings (res/greedy0/), as every trained student is; differences do not depend on it.
# Run from the repository root: bash paper/rebuild_stats.sh
set -e
S="python3 code/paper_stats.py --B 1000 --untrained greedy"
$S --bench gsm --specs paper/specs/gsm_main.json --out paper/res/gsm_main.json > /tmp/rs_gsm_main.log
$S --bench gsm --specs paper/specs/gsm_q15tQ.json --out paper/res/gsm_rl_dose.json > /tmp/rs_gsm_dose.log
$S --bench gsm --specs paper/specs/gsm_frozen.json --out paper/res/gsm_frozen.json > /tmp/rs_gsm_frozen.log
$S --bench gsm --specs paper/specs/gsm_q15tQ_seed1.json --out paper/res/gsm_q15tQ_seed1.json > /tmp/rs_gsm_seed1.log
$S --bench gsm --specs paper/specs/gsm_seeds34.json --out paper/res/gsm_seeds34.json > /tmp/rs_gsm_seeds34.log
$S --bench gsm --specs paper/specs/gsm_full.json --out paper/res/gsm_full.json > /tmp/rs_gsm_full.log
$S --bench gsm --specs paper/specs/gsm_nostd.json --out paper/res/gsm_nostd.json > /tmp/rs_gsm_nostd.log
$S --bench gsm --specs paper/specs/gsm_dsft_author.json --out paper/res/gsm_dsft_author.json > /tmp/rs_gsm_dsft_author.log
$S --bench math2 --heldout heldout_t.jsonl --specs paper/specs/m2_full.json --out paper/res/m2_full.json > /tmp/rs_m2_full.log
echo "pooled analyses rebuilt"
