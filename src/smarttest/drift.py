"""
Concept Drift Detection via Page-Hinkley Test.

Monitors per-cycle APFD. When the accumulated loss (drop from the running
mean) exceeds a threshold, we flag drift and trigger retraining + weight
reset in the orchestrator.
"""

import numpy as np


class PageHinkleyDetector:
    def __init__(self, delta=0.005, threshold=0.15, warmup=10):
        """
        Args:
            delta: small tolerance; prevents false alarms on small fluctuations.
            threshold: cumulative-drop threshold that triggers drift.
            warmup: number of cycles to observe before detection is active.
        """
        self.delta = delta
        self.threshold = threshold
        self.warmup = warmup

        self._values = []
        self._mean = 0.0
        self._cum = 0.0
        self._min_cum = 0.0
        self._drift_events = []

    def update(self, value):
        """
        Feed a new APFD value. Returns True if drift detected at this step.
        """
        self._values.append(value)
        n = len(self._values)
        self._mean += (value - self._mean) / n

        # Drop relative to mean
        drop = self._mean - value
        self._cum += (drop - self._delta_adaptive(drop))
        self._min_cum = min(self._min_cum, self._cum)

        if n < self.warmup:
            return False

        ph = self._cum - self._min_cum
        if ph > self.threshold:
            self._drift_events.append(n)
            self.reset(keep_history=True)
            return True
        return False

    def _delta_adaptive(self, drop):
        # Adaptive delta — ignore gains, gently penalize drops
        return self.delta if drop > 0 else -self.delta

    def reset(self, keep_history=False):
        self._cum = 0.0
        self._min_cum = 0.0
        if not keep_history:
            self._values = []
            self._mean = 0.0

    @property
    def drift_events(self):
        return list(self._drift_events)
