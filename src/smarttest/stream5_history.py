"""
Stream 5: History-Rate Ranker

Designed to be identical-in-behavior to the `sorted_failure_rate`
baseline so that on degenerate datasets — those with extremely few
failures, where no ML approach can extract meaningful signal — SmartTest
falls back to the same proven strategy.

When a stream produces a different ranking from the baseline, even
through a small implementation difference (e.g. EWMA vs plain mean,
different unseen-test default), the ensemble's RRF fusion can blend
that "almost-baseline" stream with noise from the other streams and
end up with a ranking that's much worse than either pure stream.
By aligning Stream 5 with the baseline exactly, we guarantee:

  - On stable datasets where history is the right answer, SmartTest's
    output is at least as good as `sorted_failure_rate`.
  - On dynamic datasets where ML / semantic / greedy add value, the
    adaptive ensemble can shift weight away from history and exploit
    those streams.
  - The history stream's contribution is now interpretable as "match
    or beat the simple baseline".

Algorithm (mirrors `baselines.run_baseline('sorted_failure_rate')`):
  - Maintain a deque of length history_window per test.
  - Score = mean(verdict_history) for tests with any history.
  - Score = 0.5 default for unseen tests.
  - Tie-breaking by stable sort (preserves dataset's test order).

This stream is intentionally simple. Its strength is its reliability
and its alignment with a known-good baseline.
"""

import numpy as np
from collections import defaultdict, deque


class HistoryStream:
    """Plain rolling-mean failure rate, default 0.5 for unseen tests.

    Behaviorally identical to the `sorted_failure_rate` baseline so the
    ensemble can match its performance on history-dominated datasets.
    """

    def __init__(self, history_window=10):
        self.history_window = history_window
        self._verdicts = defaultdict(lambda: deque(maxlen=history_window))

    # ------------------------------------------------------------------
    def predict_scores(self, cycle_df):
        """Return per-test failure-rate score in [0, 1]."""
        n = len(cycle_df)
        if n == 0:
            return np.array([], dtype=np.float32)

        scores = np.empty(n, dtype=np.float32)
        for i, tid in enumerate(cycle_df['test_id']):
            v = self._verdicts[tid]
            scores[i] = float(np.mean(v)) if v else 0.5
        return scores

    # ------------------------------------------------------------------
    def update_history(self, cycle_df):
        """Ingest verdicts after the cycle runs."""
        for _, row in cycle_df.iterrows():
            tid = row['test_id']
            v = int(row.get('verdict', 0))
            self._verdicts[tid].append(v)

    def reset(self):
        """Reset state (called on drift)."""
        self._verdicts.clear()
