"""
Stream 3: Greedy Optimization (AGA-inspired)

Since our CI datasets don't have statement coverage matrices, we use a
*historical co-failure greedy*:
  - Maintain a "failure signature" for each test (rolling window of verdicts).
  - Iteratively pick the test whose historical failure pattern least overlaps
    with already-picked tests — encouraging coverage diversity of failure modes.

This mirrors AGA's philosophy (greedy additional coverage) adapted to
historical failure space instead of statement space. Very fast (~ms).
"""

import numpy as np
from collections import defaultdict, deque


class GreedyStream:
    """Greedy additional selection over historical failure signatures."""

    def __init__(self, signature_window=20):
        self.signature_window = signature_window
        self._signatures = defaultdict(lambda: deque(maxlen=signature_window))

    def update_history(self, cycle_df):
        """After each cycle, update failure signatures."""
        for _, row in cycle_df.iterrows():
            tid = row['test_id']
            v = int(row.get('verdict', 0))
            self._signatures[tid].append(v)

    def _signature_vector(self, tid):
        sig = list(self._signatures[tid])
        # Pad left with zeros so all vectors are same length
        pad = self.signature_window - len(sig)
        return np.array([0] * pad + sig, dtype=np.float32)

    def predict_scores(self, cycle_df, base_scores=None):
        """
        Returns priority scores using greedy-additional selection in
        historical failure space. Tests are ranked; we convert rank to a
        score in [0, 1] (rank 0 = highest = 1.0).

        `base_scores` (optional): initial score from other streams used as
        a weighting for the greedy fitness function.
        """
        n = len(cycle_df)
        if n == 0:
            return np.array([], dtype=np.float32)

        test_ids = cycle_df['test_id'].tolist()
        sigs = np.stack([self._signature_vector(tid) for tid in test_ids])

        # Failure propensity = recent mean of signature
        propensity = sigs.mean(axis=1)

        if base_scores is not None and len(base_scores) == n:
            base = np.asarray(base_scores, dtype=np.float32)
        else:
            base = np.zeros(n, dtype=np.float32)

        # Track which signature slots are "covered" by already-picked tests
        covered = np.zeros(self.signature_window, dtype=np.float32)
        picked = np.zeros(n, dtype=bool)
        order = []

        for _ in range(n):
            # Uncovered = slots where we haven't yet selected a test that failed there
            uncovered = 1.0 - covered
            # Fitness: new failure coverage + propensity + base hint
            new_cov = (sigs * uncovered).sum(axis=1)
            fitness = new_cov + propensity + 0.5 * base
            fitness[picked] = -np.inf

            idx = int(np.argmax(fitness))
            order.append(idx)
            picked[idx] = True
            covered = np.maximum(covered, sigs[idx])

            # If everything is covered, reset (so remaining tests still get ranked by propensity)
            if covered.sum() >= self.signature_window * 0.95:
                covered = np.zeros(self.signature_window, dtype=np.float32)

        # Convert order → scores (1.0 for best, 0.0 for worst)
        scores = np.zeros(n, dtype=np.float32)
        for rank, idx in enumerate(order):
            scores[idx] = 1.0 - (rank / max(n - 1, 1))
        return scores
