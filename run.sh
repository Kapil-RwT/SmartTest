#!/bin/bash
# Run full experiment + generate HTML/MD report + open in browser.
#
# Usage:
#   ./run.sh                      # default: 1 seed, RRF fusion, all streams
#   ./run.sh --quick              # smoke test (80 cycles per dataset)
#   ./run.sh --seeds 10           # 10-seed run with Wilcoxon p-values
#   ./run.sh --fusion weighted    # ablation: legacy weighted-sum fusion
#   ./run.sh --no-rl              # ablation: 3-stream (drop RL)
#   ./run.sh --no-lightgbm        # ablation: RF+MLP only in stream 1
#   ./run.sh --datasets rtci:io rtci:lang
set -e

cd "$(dirname "$0")"

if [ ! -d "venv" ]; then
    echo "venv missing. Run ./setup.sh first."
    exit 1
fi

# shellcheck disable=SC1091
source venv/bin/activate

echo "=============================================="
echo "  SmartTest: running experiments"
echo "=============================================="

python experiments/run_experiment.py "$@"

echo ""
echo "=============================================="
echo "  Generating report + figures"
echo "=============================================="
python experiments/generate_report.py

REPORT="$(pwd)/results/SmartTest_Report.html"
echo ""
echo "Done."
echo ""
echo "Report: $REPORT"
echo ""

# Try to open the report (macOS/Linux)
if command -v open >/dev/null 2>&1; then
    open "$REPORT" 2>/dev/null || true
fi
