#!/usr/bin/env python3
"""
Extract Defects4J trigger-test metadata into a CSV that SmartTest can ingest.

Defects4J (https://github.com/rjust/defects4j) ships static metadata
about which tests trigger each bug — we DON'T need to install Defects4J
or run any Java/JUnit. We just clone the repo (~50 MB) and read flat
text files at:

    framework/projects/<Project>/trigger_tests/<bug_id>
    framework/projects/<Project>/relevant_tests/<bug_id>   (optional)

Each trigger_tests/<bug_id> file lists the tests that fail on the buggy
version of bug <bug_id>, e.g.:

    --- org.apache.commons.lang3.StringUtilsTest::testIsAllUpperCase
    --- org.apache.commons.lang3.StringUtilsTest::testIsAllLowerCase

For TCP evaluation we treat each bug as one CI cycle. The test pool for
that cycle is the union of (a) all triggering tests across all bugs in
the project and (b) all relevant tests if a relevant_tests/ directory
exists. A test in the cycle has verdict = 1 if it triggers the current
bug, 0 otherwise.

Output CSV columns: project, bug_id, test_name, verdict, duration

Usage:
    # Full project
    python tools/defects4j_to_csv.py \\
        --d4j-path /path/to/defects4j \\
        --project Lang \\
        --output data/datasets/defects4j_Lang.csv

    # Multiple projects at once
    python tools/defects4j_to_csv.py \\
        --d4j-path /path/to/defects4j \\
        --projects Lang Math Time \\
        --output-dir data/datasets/

If you have not cloned Defects4J yet, run:
    git clone --depth 1 https://github.com/rjust/defects4j.git
"""

import argparse
import csv
import sys
from pathlib import Path


def parse_test_list(path):
    """Read a Defects4J trigger_tests / relevant_tests file.

    Returns a list of test names. Lines may be prefixed with `---`.
    """
    if not path.exists():
        return []
    out = []
    with open(path, encoding='utf-8', errors='replace') as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith('#'):
                continue
            # Defects4J prefixes triggering tests with `--- `
            if line.startswith('---'):
                line = line[3:].strip()
            if line:
                out.append(line)
    return out


def collect_bug_ids(trigger_dir):
    """All bug IDs (numeric filenames) in trigger_tests/."""
    bug_ids = []
    for p in trigger_dir.iterdir():
        if p.is_file() and p.name.isdigit():
            bug_ids.append(int(p.name))
    return sorted(bug_ids)


def extract_project(d4j_path, project, output_path):
    """Extract one project's bug × test verdict matrix into a CSV."""
    proj_dir = Path(d4j_path) / 'framework' / 'projects' / project
    trigger_dir = proj_dir / 'trigger_tests'
    relevant_dir = proj_dir / 'relevant_tests'

    if not trigger_dir.exists():
        print(f"[error] trigger_tests not found at {trigger_dir}",
              file=sys.stderr)
        print(f"        Did you point --d4j-path at a valid Defects4J checkout?",
              file=sys.stderr)
        return False

    bug_ids = collect_bug_ids(trigger_dir)
    if not bug_ids:
        print(f"[error] no numeric bug IDs found in {trigger_dir}",
              file=sys.stderr)
        return False

    # Pass 1: collect triggering tests per bug + the global test pool
    bug_triggers = {}
    test_pool = set()

    for bid in bug_ids:
        triggers = parse_test_list(trigger_dir / str(bid))
        bug_triggers[bid] = set(triggers)
        test_pool.update(triggers)

        # Optionally include relevant_tests so the pool is realistic
        if relevant_dir.exists():
            relevant = parse_test_list(relevant_dir / str(bid))
            test_pool.update(relevant)

    test_pool = sorted(test_pool)

    print(f"[{project}] bugs={len(bug_ids)}  test_pool={len(test_pool)}  "
          f"avg_triggers/bug={sum(len(t) for t in bug_triggers.values())/len(bug_ids):.1f}")

    # Pass 2: write CSV
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rows_written = 0
    with open(output_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['project', 'bug_id', 'test_name', 'verdict', 'duration'])
        for bid in bug_ids:
            triggers = bug_triggers[bid]
            for t in test_pool:
                verdict = 1 if t in triggers else 0
                writer.writerow([project, bid, t, verdict, 0.1])
                rows_written += 1

    print(f"           wrote {rows_written:,} rows -> {output_path}")
    return True


def main():
    ap = argparse.ArgumentParser(
        description="Extract Defects4J trigger-test data into SmartTest CSV format.")
    ap.add_argument('--d4j-path', required=True,
                    help='Path to a Defects4J checkout '
                         '(git clone --depth 1 https://github.com/rjust/defects4j.git)')
    ap.add_argument('--project', help='Single project name (Lang, Math, ...)')
    ap.add_argument('--projects', nargs='+',
                    help='Multiple project names (Lang Math Time ...)')
    ap.add_argument('--output', help='Output CSV path (single-project mode)')
    ap.add_argument('--output-dir', default='data/datasets',
                    help='Output directory (multi-project mode). '
                         'Files written as defects4j_<Project>.csv. '
                         'Default: data/datasets')
    args = ap.parse_args()

    if not args.project and not args.projects:
        ap.error('provide --project NAME or --projects A B C ...')

    success = True
    if args.project:
        out = args.output or (Path(args.output_dir) /
                               f"defects4j_{args.project}.csv")
        ok = extract_project(args.d4j_path, args.project, out)
        success = success and ok

    if args.projects:
        outdir = Path(args.output_dir)
        outdir.mkdir(parents=True, exist_ok=True)
        for proj in args.projects:
            out = outdir / f"defects4j_{proj}.csv"
            ok = extract_project(args.d4j_path, proj, out)
            success = success and ok

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
