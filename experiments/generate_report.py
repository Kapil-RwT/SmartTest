"""
Generate visualizations + HTML/MD report from experiment results.

Reads results/all_summaries.json (the multi-seed-aware schema) and
results/logs/, writes:
  - results/figures/*.png
  - results/SmartTest_Report.html
  - results/SmartTest_Report.md
"""

import sys
import json
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / 'results'
FIGS = RESULTS / 'figures'
LOGS = RESULTS / 'logs'
FIGS.mkdir(parents=True, exist_ok=True)


def load_summaries():
    path = RESULTS / 'all_summaries.json'
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run run_experiment.py first.")
    with open(path) as f:
        return json.load(f)


# ----------------------------------------------------------------------
def plot_comparison_bars(payload):
    per_ds = payload['per_dataset']
    rows = []
    for ds, agg in per_ds.items():
        row = {'dataset': ds.replace('rtci:', '').replace('retecs:', '')
                            .replace('defects4j:', 'd4j:')}
        for m, s in agg.items():
            row[m] = s['mean']
        rows.append(row)
    if not rows:
        return None
    df = pd.DataFrame(rows).set_index('dataset')

    ordered_cols = ['random', 'sorted_failure_rate', 'greedy', 'rf_only',
                    'lightgbm_rank', 'SmartTest']
    cols_present = [c for c in ordered_cols if c in df.columns]
    df = df[cols_present]

    fig, ax = plt.subplots(figsize=(max(8, len(df) * 1.5), 5.5))
    palette = {
        'random': '#d0d0d0', 'sorted_failure_rate': '#ffb84d',
        'greedy': '#7fb3ff', 'rf_only': '#8eddba',
        'lightgbm_rank': '#f5a3c7', 'SmartTest': '#6b4ef0',
    }
    colors = [palette.get(c, '#888') for c in df.columns]
    df.plot(kind='bar', ax=ax, color=colors, edgecolor='white', width=0.82)
    ax.set_ylabel('Mean APFD', fontsize=12)
    ax.set_title('SmartTest vs Baselines — Mean APFD per Dataset',
                 fontsize=13, fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color='grey', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.legend(loc='lower right', fontsize=9)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=25, ha='right')
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f"{h:.3f}", (p.get_x() + p.get_width() / 2, h),
                        ha='center', va='bottom', fontsize=7)
    plt.tight_layout()
    out = FIGS / 'comparison_bars.png'
    plt.savefig(out, dpi=150)
    plt.close()
    return out


# ----------------------------------------------------------------------
def plot_learning_curves(payload):
    """Plot SmartTest's per-cycle APFD curves from logs (averaged over seeds
    if multi-seed)."""
    per_ds = payload['per_dataset']
    seeds = payload['config']['seeds']
    n = len(per_ds)
    if n == 0:
        return None
    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows), squeeze=False)

    for ax, ds in zip(axes.flat, per_ds.keys()):
        safe = ds.replace(':', '_')

        # Collect SmartTest curves across all seeds
        curves = []
        for seed in seeds:
            p = LOGS / f"smarttest_{safe}_seed{seed}.csv"
            if p.exists():
                df = pd.read_csv(p)
                curves.append(df['apfd'].rolling(10, min_periods=1).mean().values)

        if not curves:
            ax.set_title(f"{ds} (no data)")
            continue

        # Pad to same length
        maxlen = max(len(c) for c in curves)
        padded = np.full((len(curves), maxlen), np.nan)
        for i, c in enumerate(curves):
            padded[i, :len(c)] = c
        mean_curve = np.nanmean(padded, axis=0)
        std_curve = np.nanstd(padded, axis=0)
        cycles = np.arange(1, maxlen + 1)
        ax.plot(cycles, mean_curve, color='#6b4ef0', linewidth=2, label='SmartTest')
        if len(curves) > 1:
            ax.fill_between(cycles, mean_curve - std_curve, mean_curve + std_curve,
                            color='#6b4ef0', alpha=0.15)

        # Baseline curves (just the first seed for clarity)
        first_seed = seeds[0]
        for bn, color in [('random', '#d0d0d0'),
                          ('greedy', '#7fb3ff'),
                          ('lightgbm_rank', '#f5a3c7')]:
            p = LOGS / f"baseline_{bn}_{safe}_seed{first_seed}.csv"
            if p.exists():
                b = pd.read_csv(p)
                ax.plot(b['cycle'], b['apfd'].rolling(10, min_periods=1).mean(),
                        linewidth=1.2, alpha=0.7, label=bn, color=color)

        # Drift markers from first seed
        st_path = LOGS / f"smarttest_{safe}_seed{first_seed}.csv"
        if st_path.exists():
            st = pd.read_csv(st_path)
            drift_cycles = st[st['drift'].astype(str).str.lower() == 'true']['cycle'].tolist()
            for d in drift_cycles:
                ax.axvline(d, color='red', linestyle=':', linewidth=0.8, alpha=0.6)

        ax.set_title(ds, fontsize=11)
        ax.set_xlabel('CI Cycle', fontsize=9)
        ax.set_ylabel('APFD (rolling-10)', fontsize=9)
        ax.set_ylim(0, 1.02)
        ax.legend(fontsize=7, loc='lower right')
        ax.grid(alpha=0.25)

    for ax in axes.flat[len(per_ds):]:
        ax.axis('off')

    fig.suptitle(f'Learning Curves — SmartTest vs Baselines (mean over {len(seeds)} seed(s))',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    out = FIGS / 'learning_curves.png'
    plt.savefig(out, dpi=150)
    plt.close()
    return out


# ----------------------------------------------------------------------
def plot_weight_evolution(payload):
    fig, ax = plt.subplots(figsize=(10, 4))
    palette = {'ml': '#6b4ef0', 'semantic': '#e26aa7',
               'greedy': '#00b894', 'rl': '#f39c12'}
    seeds = payload['config']['seeds']
    plotted = False

    for ds in payload['per_dataset'].keys():
        safe = ds.replace(':', '_')
        p = LOGS / f"smarttest_{safe}_seed{seeds[0]}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        try:
            weights = df['weights'].apply(ast.literal_eval)
        except Exception:
            continue
        for stream, color in palette.items():
            if not weights.iloc[0] or stream not in weights.iloc[0]:
                continue
            vals = weights.apply(lambda d: d.get(stream, np.nan))
            ax.plot(df['cycle'], vals, color=color, alpha=0.4, linewidth=1)
            plotted = True

    if plotted:
        for name, col in palette.items():
            ax.plot([], [], color=col, label=name)
        ax.set_title('Adaptive Ensemble Weights Over Cycles (all datasets, seed 1)',
                     fontsize=12, fontweight='bold')
        ax.set_xlabel('CI Cycle')
        ax.set_ylabel('Weight')
        ax.set_ylim(0, 1)
        ax.legend()
        ax.grid(alpha=0.3)
    plt.tight_layout()
    out = FIGS / 'weight_evolution.png'
    plt.savefig(out, dpi=150)
    plt.close()
    return out


# ----------------------------------------------------------------------
def plot_seed_distribution(payload):
    """Box-plot of per-seed global mean APFD per method (multi-seed only)."""
    seed_means = payload.get('per_seed_global_means', [])
    if len(seed_means) < 2:
        return None
    methods = sorted({m for r in seed_means for m in r.keys()},
                     key=lambda m: -np.mean([r.get(m, 0) for r in seed_means]))
    data = [[r[m] for r in seed_means if m in r] for m in methods]

    fig, ax = plt.subplots(figsize=(max(7, len(methods) * 1.2), 4.5))
    bp = ax.boxplot(data, labels=methods, patch_artist=True)
    palette = {'SmartTest': '#6b4ef0', 'lightgbm_rank': '#f5a3c7',
               'greedy': '#7fb3ff', 'rf_only': '#8eddba',
               'sorted_failure_rate': '#ffb84d', 'random': '#d0d0d0'}
    for patch, m in zip(bp['boxes'], methods):
        patch.set_facecolor(palette.get(m, '#bbb'))
    ax.set_ylabel('Mean APFD (per seed)')
    ax.set_title(f'Per-Seed APFD Distribution ({len(seed_means)} seeds)',
                 fontsize=12, fontweight='bold')
    ax.grid(alpha=0.3, axis='y')
    plt.setp(ax.get_xticklabels(), rotation=20, ha='right')
    plt.tight_layout()
    out = FIGS / 'seed_distribution.png'
    plt.savefig(out, dpi=150)
    plt.close()
    return out


# ----------------------------------------------------------------------
def generate_report(payload):
    cfg = payload['config']
    glob = payload['global']
    sig = payload.get('wilcoxon_vs_smarttest', {})
    n_seeds = len(cfg['seeds'])
    # Dynamically count active streams: 3 base (ml + semantic + greedy)
    # + 1 if RL on + 1 always for history stream (added in v2.2).
    n_streams = 4 + (1 if cfg.get('use_rl', True) else 0)

    # Method ranking
    methods_sorted = sorted(glob.items(), key=lambda kv: -kv[1]['mean'])
    best = methods_sorted[0][0] if methods_sorted else 'n/a'

    # Build per-dataset table
    per_ds = payload['per_dataset']
    rows = []
    method_order = ['SmartTest', 'lightgbm_rank', 'greedy',
                    'sorted_failure_rate', 'rf_only', 'random']
    for ds, agg in per_ds.items():
        row = {'dataset': ds}
        for m in method_order:
            if m in agg:
                if n_seeds > 1:
                    row[m] = f"{agg[m]['mean']:.3f}±{agg[m]['std']:.3f}"
                else:
                    row[m] = f"{agg[m]['mean']:.4f}"
        rows.append(row)
    tbl = pd.DataFrame(rows)

    # Wins per method
    wins = {m: 0 for m, _ in methods_sorted}
    for ds, agg in per_ds.items():
        if not agg:
            continue
        best_m = max(agg.keys(), key=lambda m: agg[m]['mean'])
        wins[best_m] = wins.get(best_m, 0) + 1

    # Markdown
    md = []
    md.append("# SmartTest Experimental Report\n")
    md.append(f"*Generated automatically from `results/`. "
              f"Hybrid {n_streams}-stream TCP — {n_seeds} seed(s), "
              f"fusion = `{cfg['fusion']}`, "
              f"RL = {cfg['use_rl']}, LightGBM = {cfg['use_lightgbm']}.*\n")

    md.append("## Aggregate performance\n")
    md.append(tbl.to_markdown(index=False))
    md.append("\n### Mean APFD across datasets (mean over seeds)\n")
    for m, s in methods_sorted:
        line = f"- **{m}**: {s['mean']:.4f}"
        if n_seeds > 1:
            line += f" ± {s['std']:.4f}"
        if m in sig:
            line += f"  (p = {sig[m]:.4f} vs SmartTest)"
        md.append(line)
    md.append(f"\n**Best method on average:** `{best}`")
    md.append(f"\n**Wins per method:** {wins}\n")

    if sig and n_seeds >= 5:
        md.append("\n### Statistical significance (Wilcoxon signed-rank, "
                  "paired by seed)\n")
        md.append("H0: SmartTest mean ≤ baseline mean. "
                  "p < 0.05 means SmartTest is significantly better.\n")
        for m, p in sorted(sig.items(), key=lambda kv: kv[1]):
            sig_str = "✓ significant" if p < 0.05 else "n.s."
            md.append(f"- vs **{m}**: p = {p:.4f}  [{sig_str}]")

    md.append("\n## Figures\n")
    md.append("![Comparison](figures/comparison_bars.png)\n")
    md.append("![Learning curves](figures/learning_curves.png)\n")
    md.append("![Weight evolution](figures/weight_evolution.png)\n")
    if n_seeds > 1:
        md.append("![Seed distribution](figures/seed_distribution.png)\n")

    md_path = RESULTS / 'SmartTest_Report.md'
    md_path.write_text('\n'.join(md))

    # HTML
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>SmartTest Report</title>
<style>
body {{ font-family: -apple-system, sans-serif; max-width: 1100px; margin: 30px auto; padding: 0 20px; color: #222; }}
h1 {{ color: #6b4ef0; border-bottom: 3px solid #6b4ef0; padding-bottom: 6px; }}
h2 {{ color: #3a3a3a; margin-top: 28px; }}
table {{ border-collapse: collapse; width: 100%; margin: 12px 0; }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: center; }}
th {{ background: #6b4ef0; color: white; }}
tr:nth-child(even) {{ background: #f7f6ff; }}
img {{ max-width: 100%; border: 1px solid #ddd; border-radius: 6px; margin: 10px 0; }}
.highlight {{ background: #fff1b8; padding: 2px 6px; border-radius: 3px; font-weight: bold; }}
.cfg {{ font-size: 0.9em; color: #555; }}
</style></head><body>
<h1>SmartTest Experimental Report</h1>
<p class="cfg">Hybrid {n_streams}-stream TCP — fusion: <b>{cfg['fusion']}</b>,
RL: {cfg['use_rl']}, LightGBM: {cfg['use_lightgbm']},
seeds: {n_seeds}, datasets: {len(per_ds)}</p>

<h2>Aggregate Performance</h2>
{tbl.to_html(index=False, classes='', border=0)}

<h2>Average APFD Across Datasets</h2>
<ul>
""" + ''.join(
        f"<li><b>{m}</b>: {s['mean']:.4f}" +
        (f" ± {s['std']:.4f}" if n_seeds > 1 else '') +
        (f" (p={sig[m]:.4f})" if m in sig else '') +
        "</li>"
        for m, s in methods_sorted
    ) + f"""
</ul>
<p>Best method: <span class="highlight">{best}</span></p>

<h2>Bar Chart</h2>
<img src="figures/comparison_bars.png" alt="bars">

<h2>Learning Curves</h2>
<img src="figures/learning_curves.png" alt="curves">

<h2>Adaptive Weight Evolution</h2>
<img src="figures/weight_evolution.png" alt="weights">

""" + (f'<h2>Per-Seed Distribution</h2><img src="figures/seed_distribution.png">'
       if n_seeds > 1 else '') + """
</body></html>"""
    html_path = RESULTS / 'SmartTest_Report.html'
    html_path.write_text(html)

    return md_path, html_path


def main():
    payload = load_summaries()
    n_seeds = len(payload['config']['seeds'])
    print(f"Loaded summary: {len(payload['per_dataset'])} datasets, {n_seeds} seed(s).")

    p1 = plot_comparison_bars(payload)
    if p1: print(f"  ok {p1}")
    p2 = plot_learning_curves(payload)
    if p2: print(f"  ok {p2}")
    p3 = plot_weight_evolution(payload)
    if p3: print(f"  ok {p3}")
    if n_seeds > 1:
        p4 = plot_seed_distribution(payload)
        if p4: print(f"  ok {p4}")

    md, html = generate_report(payload)
    print(f"\nReport generated:")
    print(f"  {md}")
    print(f"  {html}")


if __name__ == '__main__':
    main()
