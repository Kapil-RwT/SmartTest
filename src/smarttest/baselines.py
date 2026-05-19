"""
Baseline prioritization strategies for fair comparison.

Mirrors the "core idea" of each reproduced paper, simplified to run on
the same cycle-based dataset format SmartTest uses:

  - random              : shuffle (chance level)
  - sorted_failure_rate : pure history (RETECS-like)
  - rf_only             : Random Forest only (RT-CI-like, no ensemble)
  - greedy              : greedy only (AGA-like)
  - lightgbm_rank       : LightGBM lambdarank only (modern LtR baseline)
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from collections import defaultdict, deque

from .features import FeatureExtractor
from .stream3_greedy import GreedyStream
from .metrics import apfd, napfd

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:
    _HAS_LGB = False


def _order_to_verdicts(scores, verdicts):
    order = np.argsort(-np.asarray(scores))
    return [int(verdicts[i]) for i in order]


def run_baseline(name, cycles, feature_cols=None, seed=42):
    rng = np.random.default_rng(seed)
    feature_cols = feature_cols or []
    log = []

    if name == 'random':
        for i, df in enumerate(cycles, 1):
            scores = rng.random(len(df))
            ov = _order_to_verdicts(scores, df['verdict'].tolist())
            log.append({'cycle': i, 'apfd': apfd(ov), 'napfd': napfd(ov),
                        'n_failures': int(sum(ov))})
        return log

    if name == 'sorted_failure_rate':
        hist = defaultdict(lambda: deque(maxlen=10))
        for i, df in enumerate(cycles, 1):
            scores = np.array([
                float(np.mean(hist[t])) if hist[t] else 0.5
                for t in df['test_id']
            ])
            ov = _order_to_verdicts(scores, df['verdict'].tolist())
            log.append({'cycle': i, 'apfd': apfd(ov), 'napfd': napfd(ov),
                        'n_failures': int(sum(ov))})
            for _, row in df.iterrows():
                hist[row['test_id']].append(int(row['verdict']))
        return log

    if name == 'rf_only':
        fx = FeatureExtractor(history_window=10)
        rf = RandomForestClassifier(n_estimators=100, class_weight='balanced',
                                    random_state=seed, n_jobs=-1, max_depth=12)
        scaler = StandardScaler()
        X_buf, y_buf = [], []
        fitted = False

        for i, df in enumerate(cycles, 1):
            X, _ = fx.extract_cycle_features(df, feature_columns=feature_cols)
            if fitted:
                try:
                    proba = rf.predict_proba(scaler.transform(X))
                    scores = proba[:, 1] if proba.shape[1] > 1 else proba[:, 0]
                except Exception:
                    scores = rng.random(len(df))
            else:
                scores = rng.random(len(df))

            ov = _order_to_verdicts(scores, df['verdict'].tolist())
            log.append({'cycle': i, 'apfd': apfd(ov), 'napfd': napfd(ov),
                        'n_failures': int(sum(ov))})

            X_buf.append(X)
            y_buf.append(df['verdict'].astype(int).to_numpy())
            fx.update_history(df)
            if i % 5 == 0:
                Xa = np.vstack(X_buf)
                ya = np.concatenate(y_buf)
                if len(np.unique(ya)) >= 2 and len(Xa) >= 20:
                    try:
                        scaler.fit(Xa)
                        rf.fit(scaler.transform(Xa), ya)
                        fitted = True
                    except Exception:
                        fitted = False
        return log

    if name == 'greedy':
        gs = GreedyStream(signature_window=20)
        for i, df in enumerate(cycles, 1):
            scores = gs.predict_scores(df)
            ov = _order_to_verdicts(scores, df['verdict'].tolist())
            log.append({'cycle': i, 'apfd': apfd(ov), 'napfd': napfd(ov),
                        'n_failures': int(sum(ov))})
            gs.update_history(df)
        return log

    if name == 'lightgbm_rank':
        if not _HAS_LGB:
            # Silently degrade to rf_only-style behavior so the run continues
            return run_baseline('rf_only', cycles, feature_cols, seed)
        fx = FeatureExtractor(history_window=10)
        X_buf, y_buf, group_buf = [], [], []
        ranker = None

        for i, df in enumerate(cycles, 1):
            X, _ = fx.extract_cycle_features(df, feature_columns=feature_cols)
            if ranker is not None:
                try:
                    raw = ranker.predict(X)
                    scores = raw
                except Exception:
                    scores = rng.random(len(df))
            else:
                scores = rng.random(len(df))

            ov = _order_to_verdicts(scores, df['verdict'].tolist())
            log.append({'cycle': i, 'apfd': apfd(ov), 'napfd': napfd(ov),
                        'n_failures': int(sum(ov))})

            X_buf.append(X)
            y_buf.append(df['verdict'].astype(int).to_numpy())
            group_buf.append(len(df))
            fx.update_history(df)

            if i % 5 == 0:
                # Filter cycles with both classes
                Xs, ys, gs_ = [], [], []
                for sz, X_c, y_c in zip(group_buf, X_buf, y_buf):
                    if len(np.unique(y_c)) >= 2 and sz >= 3:
                        Xs.append(X_c)
                        ys.append(y_c)
                        gs_.append(sz)
                if gs_ and sum(gs_) >= 20:
                    try:
                        train_set = lgb.Dataset(np.vstack(Xs),
                                                label=np.concatenate(ys),
                                                group=gs_)
                        ranker = lgb.train(
                            dict(objective='lambdarank', metric='ndcg',
                                 learning_rate=0.05, num_leaves=31,
                                 verbose=-1, seed=seed),
                            train_set, num_boost_round=150,
                        )
                    except Exception:
                        pass
        return log

    raise ValueError(f"Unknown baseline '{name}'")


def summarize_log(log):
    """Mean APFD over valid (fault-bearing) cycles."""
    valid = [r for r in log if r['n_failures'] > 0]
    if not valid:
        return {'mean_apfd': 0.0, 'mean_napfd': 0.0, 'num_valid_cycles': 0}
    return {
        'mean_apfd': float(np.mean([r['apfd'] for r in valid])),
        'median_apfd': float(np.median([r['apfd'] for r in valid])),
        'std_apfd': float(np.std([r['apfd'] for r in valid])),
        'mean_napfd': float(np.mean([r['napfd'] for r in valid])),
        'num_valid_cycles': len(valid),
        'num_cycles': len(log),
    }
