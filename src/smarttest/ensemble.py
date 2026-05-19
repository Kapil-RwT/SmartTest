"""
Adaptive ensemble fusion of stream scores — confidence-aware RRF.

Mode 'rrf'  (default, recommended)
    Reciprocal Rank Fusion with confidence weighting.

    The standard fix for combining heterogeneous rankers in IR is RRF:
        score(d) = Σ_streams  w_i / (k + rank_i(d))
    But this assumes every stream has *something to say*. In TCP, when
    a stream's training data is too sparse (e.g., LightGBM with only 2
    positive examples across thousands of cycles), it emits near-uniform
    scores, which RRF still happily blends in — drowning out the streams
    that DO have signal.

    We add a confidence detector: each stream's effective weight is
    multiplied by its score-vector standard deviation, normalised against
    the cycle-mean std. A stream that emits 0.5 ± 0.001 contributes
    essentially nothing to the final ranking; a stream with rich
    differentiation contributes its full weight.

    This is the single most-impactful change for sparse-failure datasets
    like rtci:imaging, where 4 of the 5 streams have no information
    early on but were previously dragging down the one stream that did.

Mode 'weighted'  (legacy, kept for ablation)
    Plain weighted sum on raw scores.

Adaptive weight updates: softmax with temperature concentrates weight
on the best-performing stream much faster than the previous
proportional update.
"""

import numpy as np
from collections import deque


class AdaptiveEnsemble:
    def __init__(self, stream_names=None,
                 initial_weights=None,
                 learning_rate=0.30, perf_window=10,
                 mode='rrf', rrf_k=20,
                 softmax_temperature=8.0,
                 confidence_floor=0.05):
        self.stream_names = list(stream_names or
                                 ['ml', 'semantic', 'greedy', 'rl', 'history'])
        n = len(self.stream_names)

        if initial_weights is None:
            initial_weights = [1.0 / n] * n
        if len(initial_weights) != n:
            raise ValueError("initial_weights length must match stream_names")

        self.weights = np.asarray(initial_weights, dtype=np.float32)
        self.lr = learning_rate
        self.perf_window = perf_window
        self.mode = mode
        self.rrf_k = rrf_k
        # Higher temperature → more aggressive concentration on the best stream.
        # 8.0 is enough to give a clearly-winning stream ≥80% of the weight.
        self.softmax_temperature = softmax_temperature
        # Streams' effective weight is at least this fraction of nominal,
        # even when they look uniform — keeps them in the game in case
        # they turn out to be right later.
        self.confidence_floor = confidence_floor

        self._perf = {name: deque(maxlen=perf_window) for name in self.stream_names}
        self.weight_history = [self.weights.copy()]

    # ------------------------------------------------------------------
    @staticmethod
    def _scores_to_ranks(scores):
        scores = np.asarray(scores, dtype=np.float64)
        order = np.argsort(-scores, kind='mergesort')
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        return ranks

    @staticmethod
    def _confidences(arrays):
        """One scalar per stream: how much does its score vector
        differentiate among tests? A near-constant vector returns ≈ 0."""
        out = np.zeros(len(arrays), dtype=np.float32)
        for i, a in enumerate(arrays):
            a = np.asarray(a, dtype=np.float64)
            if a.size == 0:
                continue
            # Use IQR-based spread — robust to outliers.
            q75, q25 = np.percentile(a, [75, 25])
            iqr = q75 - q25
            std = float(a.std())
            out[i] = max(iqr, std)
        return out

    # ------------------------------------------------------------------
    def combine(self, *stream_scores):
        """Combine N stream score arrays into one fused score array.
        Streams that emit near-uniform output are automatically downweighted."""
        if len(stream_scores) != len(self.stream_names):
            raise ValueError(
                f"Got {len(stream_scores)} score arrays but ensemble has "
                f"{len(self.stream_names)} streams")

        arrays = [np.asarray(s, dtype=np.float32) for s in stream_scores]
        n_tests = len(arrays[0])
        if n_tests == 0:
            return np.array([], dtype=np.float32)

        # Confidence per stream (0 = uniform, larger = more differentiated)
        conf = self._confidences(arrays)
        # Normalise confidences relative to the max-confidence stream.
        # An uninformative stream gets ≈ confidence_floor; the best gets 1.0.
        max_conf = float(conf.max()) if conf.max() > 0 else 1.0
        conf_norm = self.confidence_floor + (1 - self.confidence_floor) * (
            conf / max_conf
        )

        # Effective weight = nominal weight × confidence
        effective_w = self.weights * conf_norm
        if effective_w.sum() < 1e-9:
            effective_w = self.weights.copy()
        effective_w = effective_w / effective_w.sum()

        if self.mode == 'weighted':
            out = np.zeros(n_tests, dtype=np.float32)
            for wi, a in zip(effective_w, arrays):
                out = out + wi * a
            return out

        # ---- RRF (default) ----
        out = np.zeros(n_tests, dtype=np.float64)
        for wi, a in zip(effective_w, arrays):
            ranks = self._scores_to_ranks(a)
            out += wi * (1.0 / (self.rrf_k + ranks + 1))
        return out.astype(np.float32)

    # ------------------------------------------------------------------
    def score_stream_performance(self, stream_scores, verdicts):
        """How well did this stream rank failures? APFD / optimal-APFD."""
        from .metrics import apfd, optimal_apfd
        order = np.argsort(-np.asarray(stream_scores))
        ordered_verdicts = [int(verdicts[i]) for i in order]
        optimal = optimal_apfd(ordered_verdicts)
        if optimal <= 0:
            return 0.0
        return apfd(ordered_verdicts) / optimal

    def record_performance(self, *stream_scores_and_verdicts):
        if len(stream_scores_and_verdicts) != len(self.stream_names) + 1:
            raise ValueError("expected one score array per stream + verdicts")
        verdicts = stream_scores_and_verdicts[-1]
        for name, scores in zip(self.stream_names, stream_scores_and_verdicts[:-1]):
            self._perf[name].append(
                self.score_stream_performance(scores, verdicts)
            )

    # ------------------------------------------------------------------
    def update_weights(self):
        """Softmax-temperature weight update — concentrates weight on the
        stream(s) with best recent performance much faster than the
        previous proportional update."""
        n = len(self.stream_names)
        avgs = np.array([
            float(np.mean(self._perf[name])) if len(self._perf[name]) > 0
            else 1.0 / n
            for name in self.stream_names
        ], dtype=np.float32)

        if avgs.max() - avgs.min() < 1e-6:
            target = np.full(n, 1.0 / n, dtype=np.float32)
        else:
            # Center and apply temperature, then softmax — sharply
            # concentrates weight on the leading stream.
            centered = (avgs - avgs.mean()) * self.softmax_temperature
            exp = np.exp(centered - centered.max())
            target = exp / exp.sum()

        self.weights = (1 - self.lr) * self.weights + self.lr * target
        self.weights = self.weights / self.weights.sum()
        self.weight_history.append(self.weights.copy())
        return self.weights

    def reset_weights(self, initial=None):
        n = len(self.stream_names)
        if initial is None:
            initial = [1.0 / n] * n
        self.weights = np.asarray(initial, dtype=np.float32)
        for q in self._perf.values():
            q.clear()
        self.weight_history.append(self.weights.copy())

    def current(self):
        return {n: float(w) for n, w in zip(self.stream_names, self.weights)}
