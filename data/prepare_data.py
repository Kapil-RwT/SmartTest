"""
Copy the raw CSV datasets from the already-reproduced paper repos into
SmartTest/data/datasets/ so the experiment can find them.

This is idempotent — running it multiple times is safe.
"""

import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DEST = REPO / 'data' / 'datasets'
DEST.mkdir(parents=True, exist_ok=True)

# Resolve absolute paths to the sibling project dirs
PERSONAL = REPO.parent  # /Users/.../Personal
RTCI = PERSONAL / 'RT-CI' / 'datasets'
RETECS = PERSONAL / 'RETECS' / 'DATA'


RTCI_FILES = ['Commons_codec.csv', 'Commons_compress.csv', 'Commons_imaging.csv',
              'Commons_io.csv', 'Commons_lang.csv', 'Commons_math.csv']
RETECS_FILES = ['paintcontrol.csv', 'iofrol.csv']


def copy_if_missing(src, dst):
    if not src.exists():
        return f"  ✗ missing source: {src}"
    if dst.exists() and dst.stat().st_size == src.stat().st_size:
        return f"  ✓ already in place: {dst.name}"
    shutil.copy2(src, dst)
    return f"  ✓ copied: {src.name}  ({src.stat().st_size // 1024} KB)"


def main():
    print(f"Source (RT-CI):  {RTCI}")
    print(f"Source (RETECS): {RETECS}")
    print(f"Destination:     {DEST}")
    print()

    print("[RT-CI / Apache Commons]")
    for f in RTCI_FILES:
        print(copy_if_missing(RTCI / f, DEST / f))

    print("\n[RETECS]")
    for f in RETECS_FILES:
        print(copy_if_missing(RETECS / f, DEST / f))

    datasets = sorted(p.name for p in DEST.glob('*.csv'))
    print(f"\nFinal contents of {DEST}:")
    for d in datasets:
        size_kb = (DEST / d).stat().st_size // 1024
        print(f"  • {d}  ({size_kb} KB)")

    if not datasets:
        print("\n❌  No datasets copied. Make sure RT-CI and RETECS are present next to SmartTest/.")
        sys.exit(1)

    print(f"\n✅  {len(datasets)} dataset files ready.")


if __name__ == '__main__':
    main()
