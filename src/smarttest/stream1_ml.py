"""
Stream 1: Historical Learning via ML Ensemble

Primary ranker: LightGBM with the `lambdarank` objective — directly
optimises the same kind of NDCG/APFD ranking metric we evaluate on,
which is the right inductive bias for TCP.

Backup ranker: Random Forest classifier — used both as a fallback if
LightGBM is not installed and as a calibrated probabilistic second
opinion blended with the LightGBM ranker.

(MLPClassifier was removed in v2.1: it was the weakest sub-model on
tabular features, slow to fit, and routinely failed to converge in 200
iterations — flooding logs with ConvergenceWarning. RF + LightGBM is a
strictly better pair on this kind of data.)
"""

import warnings
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.exceptions import NotFittedError, ConvergenceWarning

# Keep the package quiet — sklearn fits a lot of small models inside the
# feedback loop, any of which can emit deprecation / convergence chatter.
warnings.filterwarnings('ignore', category=ConvergenceWarning)
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')

try:
    import lightgbm as lgb
    _HAS_LGB = True
except Exception:  # pragma: no cover - depends on env
    _HAS_LGB = False


class MLStream:
    """LightGBM lambdarank (primary) + RandomForest (backup) ensemble."""

    def __init__(self, rf_weight=0.30, lgb_weight=0.70,
                 random_state=42, use_lightgbm=True):
        self.random_state = random_state
        self.use_lightgbm = use_lightgbm and _HAS_LGB

        # Backup classifier: RandomForest
        self.rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=12,
            min_samples_leaf=2,
            n_jobs=-1,
            class_weight='balanced',
            random_state=random_state,
        )
        self.scaler = StandardScaler()

        # Primary ranker: LightGBM lambdarank
        # Tuned for TCP's signature pattern: very sparse positives
        # (few failing tests per cycle), moderate-size feature vector.
        self.lgb_ranker = None
        self.lgb_params = dict(
            objective='lambdarank',
            metric='ndcg',
            ndcg_eval_at=[5, 10, 20],   # care most about top-of-rank quality
            learning_rate=0.04,
            num_leaves=63,              # bigger trees, more interactions
            min_data_in_leaf=3,         # allow narrow leaves for rare patterns
            feature_fraction=0.85,
            bagging_fraction=0.85,
            bagging_freq=5,
            lambda_l1=0.10,             # gentle regularisation
            lambda_l2=0.10,
            label_gain=[0, 3],          # boost weight on the (rare) positive class
            max_position=20,            # focus optimisation on top-20 ranking
            verbose=-1,
            seed=random_state,
        )

        # Re-normalise blending weights to whatever is actually available
        if self.use_lightgbm:
            total = rf_weight + lgb_weight
            self.rf_weight = rf_weight / total
            self.lgb_weight = lgb_weight / total
        else:
            self.rf_weight = 1.0
            self.lgb_weight = 0.0

        # Buffers
        self._X_buffer = []
        self._y_buffer = []
        self._group_sizes = []

        self._fitted_classifiers = False
        self._fitted_ranker = False
        self._min_samples = 20

    # ------------------------------------------------------------------
    # Training / update
    # ------------------------------------------------------------------
    def accumulate(self, X, y):
        """Append new training examples to the rolling buffers."""
        if len(X) == 0:
            return
        y_arr = np.asarray(y, dtype=int)
        self._X_buffer.append(np.asarray(X))
        self._y_buffer.append(y_arr)
        self._group_sizes.append(len(y_arr))

    def fit(self):
        """(Re)train both rankers on the accumulated buffer."""
        if not self._X_buffer:
            return False

        X = np.vstack(self._X_buffer)
        y = np.concatenate(self._y_buffer)

        if len(X) < self._min_samples:
            return False
        if len(np.unique(y)) < 2:
            return False

        # Train RF on flat data
        try:
            X_scaled = self.scaler.fit_transform(X)
            self.rf.fit(X_scaled, y)
            self._fitted_classifiers = True
        except Exception:
            self._fitted_classifiers = False

        # Train LightGBM ranker with cycle-as-query-group
        if self.use_lightgbm:
            try:
                groups = []
                Xs, ys = [], []
                for sz, X_c, y_c in zip(self._group_sizes,
                                         self._X_buffer, self._y_buffer):
                    if len(np.unique(y_c)) >= 2 and sz >= 3:
                        Xs.append(X_c)
                        ys.append(y_c)
                        groups.append(sz)
                if groups and sum(groups) >= self._min_samples:
                    X_train = np.vstack(Xs)
                    y_train = np.concatenate(ys)
                    train_set = lgb.Dataset(X_train, label=y_train, group=groups)
                    # 400 rounds with mild lr — enough for the model to
                    # converge on the available signal without overfit.
                    self.lgb_ranker = lgb.train(
                        self.lgb_params, train_set,
                        num_boost_round=400,
                    )
                    self._fitted_ranker = True
            except Exception:
                self._fitted_ranker = False

        return self._fitted_classifiers or self._fitted_ranker

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def predict_scores(self, X):
        """Returns per-test priority score in [0, 1]. Higher = run earlier."""
        n = len(X)
        if n == 0:
            return np.array([], dtype=np.float32)
        if not (self._fitted_classifiers or self._fitted_ranker):
            return np.full(n, 0.5, dtype=np.float32)

        scores = np.zeros(n, dtype=np.float32)

        # ---- Classifier component (RF)
        if self._fitted_classifiers:
            try:
                X_scaled = self.scaler.transform(X)
                rf_proba = self.rf.predict_proba(X_scaled)
                rf_fail = rf_proba[:, 1] if rf_proba.shape[1] > 1 else rf_proba[:, 0]
                scores += (self.rf_weight * rf_fail).astype(np.float32)
            except (NotFittedError, Exception):
                pass

        # ---- Ranker component (LightGBM lambdarank)
        if self._fitted_ranker and self.lgb_ranker is not None:
            try:
                raw = self.lgb_ranker.predict(X)
                rmin, rmax = float(raw.min()), float(raw.max())
                if rmax - rmin > 1e-9:
                    raw_n = (raw - rmin) / (rmax - rmin)
                else:
                    raw_n = np.full(n, 0.5)
                scores += (self.lgb_weight * raw_n).astype(np.float32)
            except Exception:
                pass

        # If only one component fired, scale up so output is comparable
        if not self._fitted_ranker and self._fitted_classifiers:
            denom = self.rf_weight
            if denom > 1e-9:
                scores = scores / denom
        elif self._fitted_ranker and not self._fitted_classifiers:
            denom = self.lgb_weight
            if denom > 1e-9:
                scores = scores / denom

        return np.clip(scores, 0.0, 1.0).astype(np.float32)

    def feature_importance(self):
        """Best-available feature importance (LightGBM > RF > None)."""
        if self._fitted_ranker and self.lgb_ranker is not None:
            try:
                return self.lgb_ranker.feature_importance(importance_type='gain')
            except Exception:
                pass
        if self._fitted_classifiers:
            return self.rf.feature_importances_
        return None

    @property
    def _fitted(self):
        return self._fitted_classifiers or self._fitted_ranker
