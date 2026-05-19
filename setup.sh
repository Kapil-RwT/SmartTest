#!/bin/bash
# SmartTest one-shot setup: venv + dependencies + dataset preparation.
set -e

cd "$(dirname "$0")"

echo "=============================================="
echo "  SmartTest Setup"
echo "=============================================="

# 1. Virtual environment
if [ ! -d "venv" ]; then
    echo "[1/3] Creating virtual environment..."
    python3 -m venv venv
else
    echo "[1/3] Virtual environment already exists."
fi

# 2. Dependencies
echo "[2/3] Installing Python dependencies..."
# shellcheck disable=SC1091
source venv/bin/activate
pip install --upgrade pip >/dev/null
pip install -r requirements.txt

# 3. Datasets
echo "[3/3] Preparing datasets..."
python data/prepare_data.py

echo ""
echo "✅  Setup complete."
echo ""
echo "Next steps:"
echo "  ./run.sh            # run full experiment + generate report"
echo "  ./run.sh --quick    # faster smoke test (80 cycles per dataset)"
echo ""
