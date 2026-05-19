"""
Feature extraction for SmartTest.

Handles both RT-CI format (rich code metrics) and RETECS format (CI
history). Builds per-cycle features and maintains rolling history for
the feedback loop.

v2.1 — extended with high-signal engineered features designed to give
LightGBM lambdarank meaningfully more predictive power than the
historical-failure-rate baseline alone:

  - hist_failure_rate            (mean over rolling window — original)
  - hist_ewma_failure_rate       (recency-weighted; recent failures count more)
  - hist_failure_rate_velocity   (1st derivative — is the test getting flakier?)
  - last_5_verdicts (5 features) (raw temporal pattern, not just mean)
  - hist_max_consec_fails        (longest historical failure streak)
  - hist_consec_passes           (current passing streak — original)
  - hist_cycles_since_failure    (recency of last failure — original)
  - hist_mean_duration           (original)
  - hist_cycles_seen             (original)
  - hist_test_age_pct            (cycles_seen / cycle_counter — new vs established)
  - package_cofail_rate          (avg fail rate of sibling tests in same package)
  - cycle_size                   (n_tests this cycle — context feature)
  - cycle_seq                    (cycle counter, normalized)

These features capture three things history-only baselines miss:
  (1) recency weighting (EWMA + velocity)
  (2) explicit temporal patterns (last_5_verdicts as separate features)
  (3) cluster effects (package-level co-failure rate)
"""

import numpy as np
import pandas as pd
import re
from collections import defaultdict, deque


def _package_of(test_id):
    """Extract a 'package' / 'class' grouping from a test identifier.

    Handles common conventions:
      - 'org.apache.commons.lang3.StringUtilsTest' -> 'org.apache.commons.lang3'
      - 'TestCase_1234' -> 'TestCase'
      - 'tests/io/test_basic.py::test_foo' -> 'tests.io'
    """
    if not isinstance(test_id, str) or not test_id:
        return ''
    s = test_id
    # path separators -> dots
    s = re.sub(r'[/\\]+', '.', s)
    # strip common JUnit-style :: method suffix
    s = s.split('::')[0]
    # drop trailing class name (last dotted segment)
    if '.' in s:
        return '.'.join(s.split('.')[:-1])
    # fallback: strip trailing _digits / numbers
    return re.sub(r'[_-]?\d+$', '', s)


class FeatureExtractor:
    """Per-cycle feature builder with rolling per-test memory."""

    def __init__(self, history_window=15, ewma_alpha=0.30):
        """
        Args:
            history_window: how many past verdicts to remember per test.
            ewma_alpha: exponential weight for recency-weighted rate
                (higher = more emphasis on recent verdicts).
        """
        self.history_window = history_window
        self.ewma_alpha = ewma_alpha

        # Per-test rolling history
        self._verdict_history = defaultdict(lambda: deque(maxlen=history_window))
        self._duration_history = defaultdict(lambda: deque(maxlen=history_window))
        self._cycles_seen = defaultdict(int)
        self._last_failure_cycle = {}
        self._cycle_counter = 0

        # Per-package aggregate (avg recent failure rate across tests in
        # the same package). Updated cycle-by-cycle.
        self._package_recent_fails = defaultdict(lambda: deque(maxlen=50))

    # ------------------------------------------------------------------
    @staticmethod
    def _ewma_rate(verdicts, alpha=0.30):
        """Exponentially-weighted recent-failure rate. Recent verdicts
        get higher weight: w_k = (1-alpha)^(n-1-k) * alpha (normalized)."""
        if not verdicts:
            return 0.0
        n = len(verdicts)
        weights = np.array([(1 - alpha) ** (n - 1 - k) for k in range(n)],
                            dtype=np.float64)
        weights = weights / weights.sum()
        return float(np.dot(np.asarray(verdicts, dtype=np.float64), weights))

    @staticmethod
    def _max_consec_fails(verdicts):
        """Longest run of consecutive failures in the history."""
        best = cur = 0
        for v in verdicts:
            if v == 1:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best

    # ------------------------------------------------------------------
    def extract_cycle_features(self, cycle_df, feature_columns=None):
        """Build feature matrix for the current cycle."""
        self._cycle_counter += 1
        n = len(cycle_df)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float32), []

        names = []
        cols = []

        # Pre-extract test ids and packages for vectorized work
        test_ids = cycle_df['test_id'].tolist()
        packages = [_package_of(tid) for tid in test_ids]

        # Allocate feature arrays
        hist_failure_rate = np.zeros(n)
        hist_ewma_rate = np.zeros(n)
        hist_velocity = np.zeros(n)
        hist_max_consec_fails = np.zeros(n)
        hist_consec_passes = np.zeros(n)
        hist_mean_duration = np.zeros(n)
        hist_cycles_seen = np.zeros(n)
        hist_cycles_since_failure = np.full(n, self._cycle_counter, dtype=float)
        hist_last_verdict = np.zeros(n)
        hist_test_age_pct = np.zeros(n)
        package_cofail_rate = np.zeros(n)

        # Last-5 verdicts as 5 separate binary features (most recent first)
        last_5 = np.zeros((n, 5), dtype=np.float32)

        # Pre-compute package-level mean failure rates from recent history
        package_means = {}
        for pkg, dq in self._package_recent_fails.items():
            if dq:
                package_means[pkg] = float(np.mean(dq))

        for i, tid in enumerate(test_ids):
            verdicts = list(self._verdict_history[tid])
            durations = list(self._duration_history[tid])

            if verdicts:
                hist_failure_rate[i] = float(np.mean(verdicts))
                hist_ewma_rate[i] = self._ewma_rate(verdicts, self.ewma_alpha)
                hist_last_verdict[i] = float(verdicts[-1])
                hist_max_consec_fails[i] = self._max_consec_fails(verdicts)

                # Velocity: short-window rate minus long-window rate.
                # Positive = test getting flakier; negative = stabilising.
                if len(verdicts) >= 6:
                    short = float(np.mean(verdicts[-3:]))
                    long_ = float(np.mean(verdicts))
                    hist_velocity[i] = short - long_

                # Current passing streak (consecutive zeros from the end)
                consec = 0
                for v in reversed(verdicts):
                    if v == 0:
                        consec += 1
                    else:
                        break
                hist_consec_passes[i] = consec

                # Last 5 verdicts (pad with 0 at the front if shorter)
                tail = verdicts[-5:]
                pad = 5 - len(tail)
                last_5[i] = np.array(([0] * pad) + tail, dtype=np.float32)

            if durations:
                hist_mean_duration[i] = float(np.mean(durations))

            hist_cycles_seen[i] = self._cycles_seen[tid]
            if self._cycle_counter > 0:
                hist_test_age_pct[i] = (
                    self._cycles_seen[tid] / max(self._cycle_counter, 1)
                )
            if tid in self._last_failure_cycle:
                hist_cycles_since_failure[i] = (
                    self._cycle_counter - self._last_failure_cycle[tid]
                )

            package_cofail_rate[i] = package_means.get(packages[i], 0.0)

        # Cycle-level context (broadcast)
        cycle_size = np.full(n, np.log1p(n), dtype=np.float32)
        cycle_seq = np.full(n, np.log1p(self._cycle_counter), dtype=np.float32)

        # Add features
        cols.extend([
            hist_failure_rate, hist_ewma_rate, hist_velocity,
            hist_max_consec_fails, hist_consec_passes, hist_last_verdict,
            hist_mean_duration, hist_cycles_seen, hist_cycles_since_failure,
            hist_test_age_pct, package_cofail_rate,
            cycle_size, cycle_seq,
        ])
        names.extend([
            'hist_failure_rate', 'hist_ewma_rate', 'hist_velocity',
            'hist_max_consec_fails', 'hist_consec_passes', 'hist_last_verdict',
            'hist_mean_duration', 'hist_cycles_seen', 'hist_cycles_since_failure',
            'hist_test_age_pct', 'package_cofail_rate',
            'cycle_size', 'cycle_seq',
        ])

        # Last-5 binary verdict features (5 separate columns)
        for k in range(5):
            cols.append(last_5[:, k])
            names.append(f'last_verdict_{4 - k}')  # 4 = oldest, 0 = most recent

        # Raw dataset features (code metrics, durations, etc.)
        if feature_columns:
            for col in feature_columns:
                if col in cycle_df.columns:
                    vals = pd.to_numeric(cycle_df[col], errors='coerce').fillna(0).to_numpy()
                    cols.append(vals)
                    names.append(f'raw_{col}')

        X = np.column_stack(cols).astype(np.float32)
        return X, names

    # ------------------------------------------------------------------
    def update_history(self, cycle_df):
        """Update rolling per-test and per-package history with this
        cycle's actual verdicts."""
        for _, row in cycle_df.iterrows():
            tid = row['test_id']
            verdict = int(row.get('verdict', 0))
            duration = float(row.get('duration', 0.0) or 0.0)

            self._verdict_history[tid].append(verdict)
            self._duration_history[tid].append(duration)
            self._cycles_seen[tid] += 1
            if verdict == 1:
                self._last_failure_cycle[tid] = self._cycle_counter

            pkg = _package_of(tid)
            if pkg:
                self._package_recent_fails[pkg].append(verdict)
