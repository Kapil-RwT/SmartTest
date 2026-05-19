"""
Unified dataset loader — handles RT-CI (Apache Commons), RETECS, and
Defects4J formats.

Produces an ordered list of per-cycle DataFrames with columns:
  - test_id       : stable unique id for the test
  - test_name     : human-readable name (used for semantic stream)
  - verdict       : 0 = pass, 1 = fail
  - duration      : optional, float
  - cycle         : cycle index
  - ... plus any raw columns useful as features
"""

import os
import ast
import pandas as pd


# ----------------------------------------------------------------------
# RT-CI (Apache Commons)
# ----------------------------------------------------------------------
RTCI_FEATURE_COLS = [
    'tests', 'failures_0', 'failures_1', 'failures_2', 'failures_3',
    'failures_%', 'time_0', 'time', 'time_since',
    'AvgCyclomatic', 'AvgLineCode', 'CountDeclMethod',
    'CountLineCode', 'MaxCyclomatic', 'SumCyclomatic',
]


def load_rtci_dataset(csv_path):
    df = pd.read_csv(csv_path)
    df = df.rename(columns={
        'test_class_name': 'test_name',
        'cycle_id': 'cycle_hash',
        'current_failures': 'verdict',
    })

    df['test_id'] = df['test_name'].astype(str)
    df['verdict'] = (df['verdict'] > 0).astype(int)
    df['duration'] = pd.to_numeric(df.get('time', 0), errors='coerce').fillna(0.0)

    cycle_order = {h: i + 1 for i, h in enumerate(df['cycle_hash'].drop_duplicates())}
    df['cycle'] = df['cycle_hash'].map(cycle_order)

    feature_cols = [c for c in RTCI_FEATURE_COLS if c in df.columns]

    cycles = []
    for c in sorted(df['cycle'].unique()):
        cdf = df[df['cycle'] == c].reset_index(drop=True).copy()
        cycles.append(cdf)
    return cycles, feature_cols


# ----------------------------------------------------------------------
# RETECS (paintcontrol, iofrol)
# ----------------------------------------------------------------------
def _parse_last_results(x):
    try:
        if isinstance(x, str):
            return ast.literal_eval(x)
        return []
    except Exception:
        return []


def load_retecs_dataset(csv_path):
    df = pd.read_csv(csv_path, sep=';')
    df = df.rename(columns={
        'Name': 'test_name',
        'Duration': 'duration',
        'Verdict': 'verdict',
        'Cycle': 'cycle',
    })
    df['test_id'] = df['test_name'].astype(str)
    df['verdict'] = df['verdict'].astype(int)
    df['duration'] = pd.to_numeric(df['duration'], errors='coerce').fillna(0.0)

    if 'LastResults' in df.columns:
        parsed = df['LastResults'].apply(_parse_last_results)
        df['recent_fail_rate'] = parsed.apply(lambda L: (sum(L) / len(L)) if L else 0.0)
        df['recent_history_len'] = parsed.apply(len)

    feature_cols = [c for c in ['duration', 'CalcPrio', 'recent_fail_rate', 'recent_history_len']
                    if c in df.columns]

    cycles = []
    for c in sorted(df['cycle'].unique()):
        cdf = df[df['cycle'] == c].reset_index(drop=True).copy()
        cycles.append(cdf)
    return cycles, feature_cols


# ----------------------------------------------------------------------
# Defects4J
# ----------------------------------------------------------------------
# We expect a CSV with the following columns (case-sensitive):
#   project   - e.g. Lang, Math, Time, Closure, ...
#   bug_id    - integer; one bug = one "cycle"
#   test_name - JUnit test (class.method or class)
#   verdict   - 0 = passes on the buggy version, 1 = fails (catches bug)
#   duration  - optional, seconds
#
# Each bug_id is treated as one CI cycle, in numeric order.
# This is the format produced by `defects4j export -p tests.relevant`
# combined with `tests.trigger`. A small helper script
# (tools/defects4j_to_csv.sh) is documented in the README.
DEFECTS4J_FEATURE_COLS = ['duration', 'changed_files_count', 'changed_lines',
                          'recent_fail_rate']


def load_defects4j_dataset(csv_path):
    df = pd.read_csv(csv_path)

    # Normalise required columns
    rename = {}
    for src, dst in [('Test', 'test_name'), ('test', 'test_name'),
                      ('Bug', 'bug_id'), ('bug', 'bug_id'),
                      ('Verdict', 'verdict'), ('Result', 'verdict'),
                      ('Duration', 'duration')]:
        if src in df.columns and dst not in df.columns:
            rename[src] = dst
    df = df.rename(columns=rename)

    required = {'test_name', 'bug_id', 'verdict'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Defects4J CSV is missing columns: {missing}. "
            f"Expected at least: test_name, bug_id, verdict"
        )

    df['test_id'] = df['test_name'].astype(str)
    df['verdict'] = (df['verdict'].astype(int) > 0).astype(int)
    if 'duration' in df.columns:
        df['duration'] = pd.to_numeric(df['duration'], errors='coerce').fillna(0.0)
    else:
        df['duration'] = 0.0

    # bug_id is the cycle key — keep integer order
    df['bug_id'] = pd.to_numeric(df['bug_id'], errors='coerce').fillna(-1).astype(int)
    df = df[df['bug_id'] >= 0]
    bug_order = {b: i + 1 for i, b in enumerate(sorted(df['bug_id'].unique()))}
    df['cycle'] = df['bug_id'].map(bug_order)

    feature_cols = [c for c in DEFECTS4J_FEATURE_COLS if c in df.columns]

    cycles = []
    for c in sorted(df['cycle'].unique()):
        cdf = df[df['cycle'] == c].reset_index(drop=True).copy()
        cycles.append(cdf)
    return cycles, feature_cols


# ----------------------------------------------------------------------
# Unified
# ----------------------------------------------------------------------
def load_dataset(name, data_dir):
    """
    name options (maps to file in data_dir):
      - rtci:<project>      → Commons_<project>.csv
      - retecs:<project>    → paintcontrol / iofrol
      - defects4j:<project> → defects4j_<project>.csv
    """
    if ':' not in name:
        raise ValueError(f"Dataset name must be 'kind:project', got '{name}'")
    kind, proj = name.split(':', 1)
    if kind == 'rtci':
        path = os.path.join(data_dir, f'Commons_{proj}.csv')
        return load_rtci_dataset(path)
    elif kind == 'retecs':
        path = os.path.join(data_dir, f'{proj}.csv')
        return load_retecs_dataset(path)
    elif kind == 'defects4j':
        path = os.path.join(data_dir, f'defects4j_{proj}.csv')
        return load_defects4j_dataset(path)
    else:
        raise ValueError(f"Unknown dataset kind '{kind}'")


AVAILABLE_DATASETS = [
    'rtci:codec', 'rtci:compress', 'rtci:imaging',
    'rtci:io', 'rtci:lang', 'rtci:math',
    'retecs:paintcontrol', 'retecs:iofrol',
    # Defects4J — populated dynamically by `discover_datasets()` below.
    # The default extraction script (tools/setup_defects4j.sh) creates
    # Lang, Math, Time, Cli, Csv — but discover_datasets will pick up
    # whatever defects4j_*.csv files actually exist on disk.
    'defects4j:Lang', 'defects4j:Math', 'defects4j:Time',
    'defects4j:Cli', 'defects4j:Csv',
    'defects4j:Closure', 'defects4j:Chart',
]


def discover_datasets(data_dir):
    """Return the list of dataset identifiers whose CSVs actually exist
    in `data_dir`. Auto-discovers any defects4j_*.csv files even if their
    project names aren't in AVAILABLE_DATASETS — so users can add new
    Defects4J projects (or other custom CSVs) without editing this file.
    """
    import re
    data_dir = os.fspath(data_dir)
    found = []

    for name in AVAILABLE_DATASETS:
        kind, proj = name.split(':', 1)
        if kind == 'rtci':
            path = os.path.join(data_dir, f'Commons_{proj}.csv')
        elif kind == 'retecs':
            path = os.path.join(data_dir, f'{proj}.csv')
        elif kind == 'defects4j':
            path = os.path.join(data_dir, f'defects4j_{proj}.csv')
        else:
            continue
        if os.path.exists(path):
            found.append(name)

    # Auto-discover any additional defects4j_*.csv files that aren't
    # already in AVAILABLE_DATASETS — covers user-added projects.
    if os.path.isdir(data_dir):
        for entry in sorted(os.listdir(data_dir)):
            m = re.fullmatch(r'defects4j_(.+)\.csv', entry)
            if m:
                proj = m.group(1)
                name = f'defects4j:{proj}'
                if name not in found:
                    found.append(name)

    return found
