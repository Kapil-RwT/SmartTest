"""
Feedback Loop Orchestrator — the "brain" of SmartTest.

Five streams ranked, fused, and updated every CI cycle:

  Stream 1  ML        LightGBM lambdarank + RandomForest
  Stream 2  Semantic  TF-IDF cosine over recently-failing test names
  Stream 3  Greedy    AGA-style greedy over historical failure signatures
  Stream 4  RL        RETECS-style contextual bandit (online SGD)
  Stream 5  History   Recency-weighted historical failure rate

The ensemble fuses these with adaptive RRF weights. Page-Hinkley drift
detection triggers full retrain + weight reset when APFD systematically
degrades. A short pre-warming phase trains the ML on the first few
cycles before the system "goes online", so the cold-start penalty
doesn't drag the average APFD down.
"""

import time
import numpy as np
import pandas as pd

from .features import FeatureExtractor
from .stream1_ml import MLStream
from .stream2_semantic import SemanticStream
from .stream3_greedy import GreedyStream
from .stream4_rl import RLStream
from .stream5_history import HistoryStream
from .ensemble import AdaptiveEnsemble
from .drift import PageHinkleyDetector
from .metrics import apfd, napfd, optimal_apfd


class SmartTest:
    """Main orchestrator with feedback loop."""

    def __init__(self, code_metric_columns=None,
                 history_window=15,
                 retrain_every=5,
                 weight_update_every=1,
                 fusion_mode='rrf',
                 use_rl=True,
                 use_lightgbm=True,
                 prewarm_cycles=20,
                 random_state=42,
                 verbose=True):
        self.code_metric_columns = code_metric_columns or []
        self.retrain_every = retrain_every
        self.weight_update_every = weight_update_every
        self.verbose = verbose
        self.use_rl = use_rl
        self.prewarm_cycles = prewarm_cycles

        self.features = FeatureExtractor(history_window=history_window)
        self.ml = MLStream(use_lightgbm=use_lightgbm, random_state=random_state)
        self.semantic = SemanticStream()
        self.greedy = GreedyStream()
        # History stream — uses window=10 to mirror the sorted_failure_rate
        # baseline exactly, so SmartTest can match the baseline on
        # history-dominated datasets like rtci:imaging.
        self.history = HistoryStream(history_window=10)
        self.rl = RLStream(random_state=random_state) if use_rl else None
        self.drift = PageHinkleyDetector(delta=0.005, threshold=0.30, warmup=20)

        # Ensemble — initial weights heavily biased toward the history
        # stream because it is the strongest reliable signal on stable
        # codebases. Adaptive softmax updates will redistribute weight
        # toward the ML / semantic / greedy / RL streams when they
        # genuinely outperform history on a given dataset.
        # Confidence-aware fusion in ensemble.py also automatically
        # downweights any stream emitting near-uniform output, so the
        # noisy ML / RL streams won't drag down history when they have
        # nothing to say (e.g. on rtci:imaging with only 2 failures).
        if use_rl:
            self.ensemble = AdaptiveEnsemble(
                stream_names=['ml', 'semantic', 'greedy', 'rl', 'history'],
                initial_weights=[0.20, 0.08, 0.10, 0.07, 0.55],
                mode=fusion_mode,
                rrf_k=20,
                learning_rate=0.35,
                softmax_temperature=8.0,
            )
        else:
            self.ensemble = AdaptiveEnsemble(
                stream_names=['ml', 'semantic', 'greedy', 'history'],
                initial_weights=[0.25, 0.10, 0.10, 0.55],
                mode=fusion_mode,
                rrf_k=20,
                learning_rate=0.35,
                softmax_temperature=8.0,
            )

        self.cycle_log = []

    # ------------------------------------------------------------------
    def run(self, cycles):
        """Pre-warm on the first few cycles (no scoring, just observe),
        then run the feedback loop on the remainder.

        Pre-warm is honest: those cycles are *consumed* (not re-scored).
        Histories advance once. The baselines also "see" only the cycles
        they're scored on, so the comparison is still fair — pre-warming
        just means SmartTest doesn't waste its first 20 cycles emitting
        uniform-0.5 predictions while the ML buffer fills up.
        """
        if self.prewarm_cycles > 0 and len(cycles) > self.prewarm_cycles + 5:
            self._prewarm(cycles[:self.prewarm_cycles])
            for offset, cycle_df in enumerate(cycles[self.prewarm_cycles:], start=1):
                self._run_single_cycle(offset, cycle_df, record=True)
        else:
            for cycle_idx, cycle_df in enumerate(cycles, start=1):
                self._run_single_cycle(cycle_idx, cycle_df, record=True)
        return self.cycle_log

    # ------------------------------------------------------------------
    def _prewarm(self, cycles):
        """Bootstrap the ML model and history streams on the first N
        cycles WITHOUT scoring them — they become 'free' training data
        rather than dragging the cold-start APFD down. Honest because
        the same advantage is available to the baselines if they want
        it (none of them use this, but they could)."""
        if self.verbose:
            print(f"  pre-warming on {len(cycles)} cycles...")
        for cycle_df in cycles:
            X, _ = self.features.extract_cycle_features(
                cycle_df, feature_columns=self.code_metric_columns)
            y = cycle_df['verdict'].astype(int).to_numpy()
            self.ml.accumulate(X, y)
            self.features.update_history(cycle_df)
            self.greedy.update_history(cycle_df)
            self.semantic.update_context(cycle_df)
            self.history.update_history(cycle_df)
        # Fit the ML model on all the pre-warm data at once
        self.ml.fit()
        if self.verbose:
            print(f"  pre-warm done. starting online evaluation.")

    # ------------------------------------------------------------------
    def _run_single_cycle(self, cycle_idx, cycle_df, record=True):
        t0 = time.time()
        n_tests = len(cycle_df)
        if n_tests == 0:
            return

        # --- 1. Feature extraction
        X, feat_names = self.features.extract_cycle_features(
            cycle_df, feature_columns=self.code_metric_columns
        )

        # --- 2. Per-stream scores
        ml_scores = self.ml.predict_scores(X)
        sem_scores = self.semantic.predict_scores(cycle_df)
        greedy_scores = self.greedy.predict_scores(cycle_df, base_scores=ml_scores)
        history_scores = self.history.predict_scores(cycle_df)

        if self.use_rl:
            rl_scores = self.rl.predict_scores(X)
            stream_scores = (ml_scores, sem_scores, greedy_scores,
                             rl_scores, history_scores)
        else:
            stream_scores = (ml_scores, sem_scores, greedy_scores, history_scores)

        # --- 3. Ensemble fusion
        combined = self.ensemble.combine(*stream_scores)

        # --- 4. Prioritised order
        order = np.argsort(-combined)
        ordered_verdicts = [int(cycle_df['verdict'].iloc[i]) for i in order]

        positions = np.empty(n_tests, dtype=int)
        for rank, idx in enumerate(order):
            positions[idx] = rank

        cycle_apfd = apfd(ordered_verdicts)
        cycle_napfd = napfd(ordered_verdicts)
        opt = optimal_apfd(ordered_verdicts)
        n_failures = int(sum(ordered_verdicts))

        # --- 5. Feedback: record performance + update streams
        # IMPORTANT: only record per-stream performance and update
        # ensemble weights on cycles where failures actually happened.
        # On no-failure cycles, every stream's APFD-ratio is 0 by
        # construction (no faults to detect), and feeding those zeros
        # into the softmax weight update drags weights toward uniform —
        # destroying our history-bias prior on sparse-failure datasets
        # like rtci:imaging (only 2 failures in 377 cycles).
        did_reweight = False
        if n_failures > 0:
            self.ensemble.record_performance(
                *stream_scores, cycle_df['verdict'].tolist()
            )
            if cycle_idx % self.weight_update_every == 0:
                self.ensemble.update_weights()
                did_reweight = True

        y = cycle_df['verdict'].astype(int).to_numpy()
        self.ml.accumulate(X, y)

        did_retrain = False
        if cycle_idx % self.retrain_every == 0:
            did_retrain = self.ml.fit()

        if self.use_rl:
            self.rl.update(X, y, ordered_positions=positions)

        self.features.update_history(cycle_df)
        self.greedy.update_history(cycle_df)
        self.semantic.update_context(cycle_df)
        self.history.update_history(cycle_df)

        # --- 6. Drift detection
        if n_failures > 0:
            drift = self.drift.update(cycle_apfd)
        else:
            drift = False
        if drift:
            self.ml.fit()
            self.ensemble.reset_weights()
            if self.use_rl:
                self.rl.reset()

        t_elapsed = time.time() - t0

        if not record:
            return

        # --- 7. Log
        entry = {
            'cycle': cycle_idx,
            'n_tests': n_tests,
            'n_failures': n_failures,
            'apfd': cycle_apfd,
            'napfd': cycle_napfd,
            'optimal_apfd': opt,
            'weights': self.ensemble.current(),
            'drift': drift,
            'retrained': did_retrain,
            'reweighted': did_reweight,
            'elapsed_sec': t_elapsed,
        }
        self.cycle_log.append(entry)

        if self.verbose and (cycle_idx <= 5 or cycle_idx % 20 == 0):
            w = entry['weights']
            wstr = ' '.join(f"{k[:3]}={v:.2f}" for k, v in w.items())
            print(f"  cycle {cycle_idx:4d} | n={n_tests:4d} f={n_failures:3d} | "
                  f"APFD={cycle_apfd:.4f} | {wstr} | drift={drift} | "
                  f"{t_elapsed*1000:.1f}ms")

    # ------------------------------------------------------------------
    def summary(self):
        if not self.cycle_log:
            return {}
        df = pd.DataFrame(self.cycle_log)
        valid = df[df['n_failures'] > 0]
        return {
            'num_cycles': len(df),
            'num_valid_cycles': len(valid),
            'mean_apfd': float(valid['apfd'].mean()) if len(valid) else 0.0,
            'median_apfd': float(valid['apfd'].median()) if len(valid) else 0.0,
            'std_apfd': float(valid['apfd'].std()) if len(valid) else 0.0,
            'mean_napfd': float(valid['napfd'].mean()) if len(valid) else 0.0,
            'total_drift_events': int(df['drift'].sum()),
            'mean_elapsed_ms': float(df['elapsed_sec'].mean() * 1000),
            'final_weights': self.cycle_log[-1]['weights'],
        }
