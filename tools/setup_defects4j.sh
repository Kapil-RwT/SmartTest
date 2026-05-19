#!/bin/bash
# One-shot Defects4J data extraction.
#
# Clones Defects4J (~50 MB, just metadata — no Java install or test
# execution required) and converts the static trigger-test data into
# CSVs that SmartTest can ingest.
#
# Usage:
#   ./tools/setup_defects4j.sh                        # default projects
#   ./tools/setup_defects4j.sh Lang Math Time         # custom projects
#
# After this finishes, run:
#   ./run.sh --datasets defects4j:Lang defects4j:Math defects4j:Time
#
# To run on ALL standard datasets (RT-CI + RETECS + Defects4J):
#   ./run.sh --seeds 10
set -e

cd "$(dirname "$0")/.."

# Default project set — chosen for diversity:
#   Lang  : 65 bugs, mid-size (~2k tests)
#   Math  : 106 bugs, larger (~5k tests)
#   Time  : 27 bugs, smaller (~4k tests)
#   Cli   : 40 bugs, small (~400 tests, fast)
#   Csv   : 16 bugs, smallest (~100 tests, fastest)
DEFAULT_PROJECTS=(Lang Math Time Cli Csv)

PROJECTS=("$@")
if [ ${#PROJECTS[@]} -eq 0 ]; then
    PROJECTS=("${DEFAULT_PROJECTS[@]}")
fi

D4J_DIR="${SMARTTEST_D4J_PATH:-$(pwd)/external/defects4j}"

echo "=============================================="
echo "  Defects4J data extraction"
echo "  Projects: ${PROJECTS[*]}"
echo "=============================================="

# 1. Clone Defects4J if needed (shallow — only the metadata)
if [ ! -d "$D4J_DIR/framework/projects" ]; then
    echo "[1/2] Cloning Defects4J (shallow, ~50 MB)..."
    mkdir -p "$(dirname "$D4J_DIR")"
    git clone --depth 1 https://github.com/rjust/defects4j.git "$D4J_DIR"
else
    echo "[1/2] Defects4J already cloned at $D4J_DIR — skipping."
fi

# 2. Activate venv if it exists, then run the extractor
if [ -d "venv" ]; then
    # shellcheck disable=SC1091
    source venv/bin/activate
fi

echo ""
echo "[2/2] Extracting trigger-test data into data/datasets/..."
python tools/defects4j_to_csv.py \
    --d4j-path "$D4J_DIR" \
    --projects "${PROJECTS[@]}" \
    --output-dir data/datasets/

echo ""
echo "Done."
echo ""
echo "Run SmartTest on Defects4J only:"
DS_FLAGS=""
for p in "${PROJECTS[@]}"; do
    DS_FLAGS="$DS_FLAGS defects4j:$p"
done
echo "  ./run.sh --seeds 1 --datasets$DS_FLAGS"
echo ""
echo "Or run on ALL datasets (RT-CI + RETECS + Defects4J):"
echo "  ./run.sh --seeds 10"
echo ""
