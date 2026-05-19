"""
Stream 4: Reinforcement Learning (RETECS-inspired contextual bandit)

The original RETECS paper (Spieker et al., ICST 2017) frames TCP as an
RL problem where an agent learns to map test-features -> priority via
trial-and-error from CI-cycle feedback. We implement a lightweight
**linear contextual bandit** (LinUCB-style with squared-loss SGD update)
that:

  - takes the same feature vector as Stream 1 (features.py output)
  - emits a priority score per test
  - after the cycle, observes verdicts as reward and updates its weights
    with stochastic gradient descent

Why a contextual bandit and not deep Q-learning?
  - Per-cycle batches are tiny; a deep Q-net overfits and thrashes.
  - The bandit gets the conceptual point across (online RL, exploration,
    reward feedback) without needing a replay buffer or target network.
  - It runs in <1 ms per cycle, keeping SmartTest end-to-end fast.

Reward signal:
  reward(test) = +1 if test failed, 0 if it passed, with a discount based
                 on the position the test was placed at by the agent
                 (so the agent is rewarded for ranking failures EARLY).

This is an honest, reproducible nod to RETECS without claiming a full
deep-RL stack we don't actually run.
"""

import numpy as np


class RLStream:
    """Linear contextual bandit with epsilon-greedy exploration."""

    def __init__(self, n_features=None, lr=0.05, epsilon=0.10,
                 epsilon_decay=0.995, min_epsilon=0.02, random_state=42):
        self.lr = lr
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.min_epsilon = min_epsilon
        self.rng = np.random.default_rng(random_state)

        # Linear weights: P(failure | features) ~ sigmoid(w . x + b)
        self.w = None  # initialised lazily on first call (we don't know n yet)
        self.b = 0.0
        self.n_features = n_features
        self._cycles_seen = 0

    # ------------------------------------------------------------------
    def _ensure_weights(self, d):
        if self.w is None or len(self.w) != d:
            # Small random init breaks symmetry but stays close to zero
            self.w = self.rng.normal(0.0, 0.01, size=d).astype(np.float32)
            self.b = 0.0
            self.n_features = d

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-z))

    # ------------------------------------------------------------------
    def predict_scores(self, X):
        """Return failure-probability score in [0, 1] per test.

        With probability `epsilon`, mix in uniform noise — this is the
        exploration behaviour (mild Thompson-style perturbation) that
        keeps the agent from collapsing to a degenerate ranking.
        """
        n = len(X)
        if n == 0:
            return np.array([], dtype=np.float32)
        d = X.shape[1] if X.ndim == 2 else 1
        self._ensure_weights(d)

        try:
            logits = X @ self.w + self.b
            p = self._sigmoid(logits)
        except Exception:
            return np.full(n, 0.5, dtype=np.float32)

        if self.epsilon > 0:
            noise = self.rng.uniform(-self.epsilon, self.epsilon, size=n)
            p = np.clip(p + noise, 0.0, 1.0)
        return p.astype(np.float32)

    # ------------------------------------------------------------------
    def update(self, X, verdicts, ordered_positions=None):
        """Online SGD update after observing the cycle's verdicts.

        Args:
            X: same feature matrix passed to `predict_scores`
            verdicts: 0/1 array, 1 = test failed
            ordered_positions: optional rank of each test in the priority
                order returned by the ensemble (0 = highest priority).
                When provided, failures placed late get a stronger error
                signal — this is what nudges the agent toward early
                ranking of failures, mimicking the APFD-shaped reward
                in RETECS.
        """
        n = len(X)
        if n == 0 or self.w is None:
            return
        y = np.asarray(verdicts, dtype=np.float32)

        # Position-aware reward weighting
        if ordered_positions is not None and len(ordered_positions) == n:
            # Failures at the FRONT get small loss, failures at the BACK
            # get amplified loss (the agent should have ranked them earlier).
            pos = np.asarray(ordered_positions, dtype=np.float32)
            pos_norm = pos / max(n - 1, 1)
            sample_w = np.where(y > 0.5, 1.0 + 2.0 * pos_norm, 1.0)
        else:
            sample_w = np.ones(n, dtype=np.float32)

        # Logistic-regression SGD step
        logits = X @ self.w + self.b
        p = self._sigmoid(logits)
        err = (p - y) * sample_w  # gradient of log-loss

        # Mean-batch update
        grad_w = (X.T @ err) / max(n, 1)
        grad_b = float(err.mean())

        self.w -= self.lr * grad_w.astype(np.float32)
        self.b -= self.lr * grad_b

        # Decay exploration over time
        self._cycles_seen += 1
        if self.epsilon > self.min_epsilon:
            self.epsilon = max(self.min_epsilon,
                               self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    def reset(self):
        """Reset the bandit (called on drift)."""
        if self.w is not None:
            self.w = self.rng.normal(0.0, 0.01, size=len(self.w)).astype(np.float32)
        self.b = 0.0
        self.epsilon = max(self.min_epsilon, self.epsilon * 2.0)
