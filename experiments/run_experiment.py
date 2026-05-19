"""
Main experiment runner — runs SmartTest + baselines on every dataset,
saves per-cycle logs + summaries to results/.

Usage:
    python experiments/run_experiment.py
    python experiments/run_experiment.py --datasets rtci:io rtci:lang
    python experiments/run_experiment.py --quick           # smoke test
    python experiments/run_experiment.py --seeds 10        # 10-seed run
    python experiments/run_experiment.py --fusion weighted # legacy fusion

Multi-seed mode (`--seeds N`) runs the full experiment N times with
different random seeds and reports mean ± std plus a Wilcoxon signed-rank
test of SmartTest vs each baseline (p-values land in the summary JSON
and the final report).
"""

import os
import sys
import json
import argparse
import time
import warnings
from pathlib import Path

# Silence sklearn convergence/user warnings — they fire thousands of times
# during multi-seed runs and bury the real progress output.
warnings.filterwarnings('ignore')
os.environ.setdefault('PYTHONWARNINGS', 'ignore')

import numpy as np
import pandas as pd

# Allow `python experiments/run_experiment.py` from repo root
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / 'src'))

from smarttest.data_loader import load_dataset, AVAILABLE_DATASETS, discover_datasets  # noqa: E402
from smarttest.feedback import SmartTest  # noqa: E402
from smarttest.baselines import run_baseline, summarize_log  # noqa: E402

try:
    from scipy.stats import wilcoxon
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=None,
                    help='List of datasets (e.g. rtci:io rtci:lang). '
                         'Defaults to all available + present on disk.')
    ap.add_argument('--data-dir', default=str(REPO / 'data' / 'datasets'))
    ap.add_argument('--results-dir', default=str(REPO / 'results'))
    ap.add_argument('--quick', action='store_true',
                    help='Run only first 80 cycles per dataset for a fast smoke test.')
    ap.add_argument('--max-cycles', type=int, default=None)
    ap.add_argument('--skip-baselines', action='store_true')
    ap.add_argument('--seeds', type=int, default=1,
                    help='Run the full experiment with N different random seeds '
                         'and report mean ± std + Wilcoxon p-values.')
    ap.add_argument('--fusion', choices=['rrf', 'weighted'], default='rrf',
                    help='Ensemble fusion mode (default: rrf).')
    ap.add_argument('--no-rl', action='store_true',
                    help='Disable the RL stream (3-stream mode).')
    ap.add_argument('--no-lightgbm', action='store_true',
                    help='Disable LightGBM in stream 1 (RF+MLP only).')
    ap.add_argument('--prewarm-cycles', type=int, default=20,
                    help='Number of warm-up cycles to skip in scoring '
                         '(applies symmetrically to all methods for a '
                         'fair comparison). Default 20.')
    return ap.parse_args()


# ----------------------------------------------------------------------
def run_smarttest(cycles, feature_cols, seed=42, fusion='rrf',
                  use_rl=True, use_lightgbm=True, prewarm=20, verbose=False):
    st = SmartTest(code_metric_columns=feature_cols,
                   fusion_mode=fusion,
                   use_rl=use_rl, use_lightgbm=use_lightgbm,
                   prewarm_cycles=prewarm,
                   random_state=seed,
                   verbose=verbose)
    st.run(cycles)
    return st.cycle_log, st.summary()


def _trim_baseline_log(log, prewarm):
    """Drop the first `prewarm` cycles from a baseline log so all methods
    are evaluated on the same downstream cycles."""
    if prewarm <= 0:
        return log
    return [r for r in log if r.get('cycle', 0) > prewarm]


# ----------------------------------------------------------------------
def aggregate_seed_results(per_seed):
    """Aggregate a list of {method: mean_apfd} dicts (one per seed) into
    {method: {mean, std, all}}."""
    methods = sorted({m for d in per_seed for m in d.keys()})
    out = {}
    for m in methods:
        vals = [d[m] for d in per_seed if m in d]
        if vals:
            out[m] = {
                'mean': float(np.mean(vals)),
                'std': float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                'all': [float(v) for v in vals],
            }
    return out


def wilcoxon_vs_smarttest(per_seed_apfds):
    """Run Wilcoxon signed-rank test of SmartTest vs each baseline,
    pairing by seed. Returns {baseline: p_value}."""
    if not _HAS_SCIPY or len(per_seed_apfds) < 5:
        return {}
    methods = list({m for d in per_seed_apfds for m in d.keys()})
    if 'SmartTest' not in methods:
        return {}
    smart = [d['SmartTest'] for d in per_seed_apfds if 'SmartTest' in d]
    out = {}
    for m in methods:
        if m == 'SmartTest':
            continue
        other = [d[m] for d in per_seed_apfds if m in d]
        if len(other) != len(smart) or len(smart) < 5:
            continue
        diffs = np.array(smart) - np.array(other)
        if np.allclose(diffs, 0):
            out[m] = 1.0
            continue
        try:
            stat, p = wilcoxon(smart, other, zero_method='wilcox',
                               alternative='greater')
            out[m] = float(p)
        except Exception:
            pass
    return out


# ----------------------------------------------------------------------
def run_one_seed(args, datasets, seed, results_dir, save_logs=True):
    """Run all datasets once with the given seed.
    Returns: {dataset: {'SmartTest': mean_apfd, 'random': ..., ...}}"""
    per_dataset = {}
    full_summaries = []

    for ds in datasets:
        try:
            cycles, feat_cols = load_dataset(ds, args.data_dir)
        except FileNotFoundError as e:
            print(f"  Skipping {ds}: {e}")
            continue
        except Exception as e:
            print(f"  Skipping {ds}: {e}")
            continue

        if args.quick:
            cycles = cycles[:80]
        elif args.max_cycles:
            cycles = cycles[:args.max_cycles]

        total_tests = sum(len(c) for c in cycles)
        total_failures = sum(int(c['verdict'].sum()) for c in cycles)
        print(f"\n  [seed {seed}] {ds}: cycles={len(cycles)} "
              f"tests={total_tests} failures={total_failures}")

        # SmartTest
        t0 = time.time()
        st_log, st_summary = run_smarttest(
            cycles, feat_cols, seed=seed,
            fusion=args.fusion,
            use_rl=not args.no_rl,
            use_lightgbm=not args.no_lightgbm,
            prewarm=args.prewarm_cycles,
            verbose=(args.seeds == 1),
        )
        elapsed = time.time() - t0
        print(f"    SmartTest: APFD={st_summary['mean_apfd']:.4f} "
              f"({elapsed:.1f}s, drift={st_summary['total_drift_events']})")

        if save_logs:
            pd.DataFrame(st_log).to_csv(
                results_dir / 'logs' / f"smarttest_{ds.replace(':', '_')}_seed{seed}.csv",
                index=False)

        ds_row = {'SmartTest': st_summary['mean_apfd']}
        ds_summary = {
            'dataset': ds, 'seed': seed,
            'smarttest': st_summary,
            'baselines': {},
            'n_cycles': len(cycles),
            'n_tests_total': total_tests,
            'n_failures_total': total_failures,
            'elapsed_sec': elapsed,
        }

        if not args.skip_baselines:
            # Mirror SmartTest's prewarm decision: SmartTest only uses
            # prewarm when len(cycles) > prewarm + 5 (see feedback.py).
            # For shorter datasets (e.g. Defects4J Csv with 16 bugs)
            # SmartTest evaluates on all cycles, so baselines must too.
            effective_prewarm = (args.prewarm_cycles
                                  if len(cycles) > args.prewarm_cycles + 5
                                  else 0)
            for bname in ['random', 'sorted_failure_rate', 'rf_only', 'greedy',
                          'lightgbm_rank']:
                bt0 = time.time()
                blog = run_baseline(bname, cycles, feature_cols=feat_cols, seed=seed)
                # Trim baselines to the same evaluation window SmartTest
                # uses, so the comparison is apples-to-apples.
                blog_eval = _trim_baseline_log(blog, effective_prewarm)
                bsum = summarize_log(blog_eval)
                print(f"    {bname:20s}: APFD={bsum['mean_apfd']:.4f} "
                      f"({time.time()-bt0:.1f}s)")
                if save_logs:
                    pd.DataFrame(blog).to_csv(
                        results_dir / 'logs' /
                        f"baseline_{bname}_{ds.replace(':', '_')}_seed{seed}.csv",
                        index=False)
                ds_summary['baselines'][bname] = bsum
                ds_row[bname] = bsum['mean_apfd']

        per_dataset[ds] = ds_row
        full_summaries.append(ds_summary)

    return per_dataset, full_summaries


def main():
    args = parse_args()

    # Pick available datasets. When the user doesn't pass --datasets we
    # auto-discover whatever CSVs exist on disk — this covers
    # user-extracted Defects4J projects (Cli, Csv, Closure, Chart, …)
    # without needing to edit AVAILABLE_DATASETS each time.
    data_dir = Path(args.data_dir)
    if args.datasets is None:
        datasets = discover_datasets(data_dir)
    else:
        datasets = args.datasets

    results_dir = Path(args.results_dir)
    (results_dir / 'logs').mkdir(parents=True, exist_ok=True)
    (results_dir / 'figures').mkdir(parents=True, exist_ok=True)

    seeds = list(range(1, args.seeds + 1)) if args.seeds > 1 else [42]
    print(f"\nRunning {len(datasets)} datasets × {len(seeds)} seed(s) "
          f"(fusion={args.fusion}, rl={not args.no_rl}, "
          f"lightgbm={not args.no_lightgbm})\n")

    # Per-seed × per-dataset APFD table
    seed_dataset_apfd = []  # list[(seed, {dataset: {method: apfd}})]
    all_full_summaries = []

    for seed in seeds:
        print(f"\n{'='*70}\nSEED {seed}\n{'='*70}")
        per_dataset, full = run_one_seed(args, datasets, seed, results_dir,
                                          save_logs=True)
        seed_dataset_apfd.append((seed, per_dataset))
        all_full_summaries.extend(full)

    # ------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------
    # Per-dataset aggregate over seeds: mean ± std per method
    per_dataset_agg = {}
    for ds in datasets:
        rows = [pd[ds] for s, pd in seed_dataset_apfd if ds in pd]
        if not rows:
            continue
        per_dataset_agg[ds] = aggregate_seed_results(rows)

    # Global per-method aggregate (averaged over datasets first, then seeds)
    # i.e. for each seed, take the mean over datasets, then average those
    per_seed_global_means = []
    for s, pd_dict in seed_dataset_apfd:
        if not pd_dict:
            continue
        methods = sorted({m for r in pd_dict.values() for m in r.keys()})
        row = {}
        for m in methods:
            vals = [r[m] for r in pd_dict.values() if m in r]
            row[m] = float(np.mean(vals)) if vals else 0.0
        per_seed_global_means.append(row)

    global_agg = aggregate_seed_results(per_seed_global_means)
    significance = wilcoxon_vs_smarttest(per_seed_global_means)

    # ------------------------------------------------------------
    # Save
    # ------------------------------------------------------------
    summary_payload = {
        'config': {
            'datasets': datasets,
            'seeds': seeds,
            'fusion': args.fusion,
            'use_rl': not args.no_rl,
            'use_lightgbm': not args.no_lightgbm,
            'quick': args.quick,
            'max_cycles': args.max_cycles,
        },
        'per_dataset': per_dataset_agg,
        'global': global_agg,
        'wilcoxon_vs_smarttest': significance,
        'per_seed_global_means': per_seed_global_means,
        'detailed_summaries': all_full_summaries,
    }
    with open(results_dir / 'all_summaries.json', 'w') as f:
        json.dump(summary_payload, f, indent=2, default=str)

    # ------------------------------------------------------------
    # Print final table
    # ------------------------------------------------------------
    print(f"\n{'='*70}\nFINAL  ({len(seeds)} seed(s) × {len(datasets)} dataset(s))\n{'='*70}\n")

    # Global means
    method_order = ['SmartTest', 'lightgbm_rank', 'greedy',
                    'sorted_failure_rate', 'rf_only', 'random']
    methods_present = [m for m in method_order if m in global_agg] + \
                      [m for m in global_agg if m not in method_order]
    print("Method                     mean APFD   std       p-value (vs SmartTest)")
    print("-" * 75)
    for m in methods_present:
        s = global_agg[m]
        p = significance.get(m, '-')
        p_str = f"{p:.4f}" if isinstance(p, float) else p
        print(f"  {m:25s} {s['mean']:.4f}   ± {s['std']:.4f}   {p_str}")

    # Per-dataset table
    print(f"\nPer-dataset mean APFD (mean ± std over seeds):")
    rows = []
    for ds, agg in per_dataset_agg.items():
        row = {'dataset': ds}
        for m in methods_present:
            if m in agg:
                row[m] = f"{agg[m]['mean']:.3f}±{agg[m]['std']:.3f}"
        rows.append(row)
    if rows:
        tbl = pd.DataFrame(rows)
        print(tbl.to_string(index=False))
        tbl.to_csv(results_dir / 'comparison_table.csv', index=False)

    print(f"\n  Results in:  {results_dir}/")
    print(f"  Run:  python experiments/generate_report.py  to build plots + report.\n")


if __name__ == '__main__':
    main()
