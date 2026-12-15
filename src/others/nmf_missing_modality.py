"""Joint nonnegative matrix factorization baseline for missing modalities.

Fits on *training* donors across all modalities. Test sample factors are
inferred solely from observed modalities by multiplicative updates with fixed
NMF components. We never transform a held-out full multi-view sample.

IMPORTANT: Input here is z-scored, so every feature is shifted using its
TRAIN-set minimum to obtain nonnegative training data. Held-out values below
that minimum must be clipped to 0 in the shifted space. Report this caveat.
"""
from __future__ import annotations

from typing import Mapping, Sequence
import numpy as np
import pandas as pd
from sklearn.decomposition import MiniBatchNMF, NMF


class JointNMFImputer:
    def __init__(self, *, n_components: int = 64, max_iter: int = 200,
                 transform_iter: int = 150, solver: str = "minibatch",
                 equal_modality_weight: bool = True, seed: int = 42,
                 batch_size: int = 256):
        if n_components < 1 or transform_iter < 1:
            raise ValueError("n_components and transform_iter must be positive")
        if solver not in {"minibatch", "cd"}:
            raise ValueError("solver must be minibatch or cd")
        self.n_components = n_components
        self.max_iter = max_iter
        self.transform_iter = transform_iter
        self.solver = solver
        self.equal_modality_weight = equal_modality_weight
        self.seed = seed
        self.batch_size = batch_size

    def fit(self, multi_omic_data: Mapping[str, pd.DataFrame],
            train_samples: Sequence[str]) -> "JointNMFImputer":
        self.modalities = list(multi_omic_data)
        self.feature_names, self.train_means, self.shifts = {}, {}, {}
        self.scales, self.slices = {}, {}
        blocks = []
        start = 0
        train_samples = list(train_samples)
        for m, df in multi_omic_data.items():
            train_df = df.loc[train_samples]
            means = train_df.mean(axis=0).fillna(0.0)
            filled = train_df.fillna(means).to_numpy(dtype=np.float32)
            shift = np.minimum(filled.min(axis=0), 0.0).astype(np.float32)
            scale = 1.0 / np.sqrt(filled.shape[1]) if self.equal_modality_weight else 1.0
            block = np.maximum(filled - shift, 0.0) * scale
            end = start + block.shape[1]
            self.feature_names[m] = train_df.columns
            self.train_means[m] = means
            self.shifts[m] = shift
            self.scales[m] = scale
            self.slices[m] = slice(start, end)
            start = end
            blocks.append(block)
        X_train = np.concatenate(blocks, axis=1)
        if self.n_components > min(X_train.shape):
            raise ValueError("n_components exceeds minimum training matrix dimension")
        kwargs = dict(n_components=self.n_components, init="nndsvda",
                      random_state=self.seed, max_iter=self.max_iter)
        if self.solver == "minibatch":
            self.model = MiniBatchNMF(batch_size=self.batch_size, **kwargs)
        else:
            self.model = NMF(solver="cd", **kwargs)
        self.model.fit(X_train)
        self.components_ = self.model.components_.astype(np.float32, copy=True)
        return self

    def _observed_block(self, m: str, frame: pd.DataFrame,
                        samples: Sequence[str]) -> np.ndarray:
        feats = self.feature_names[m]
        if not set(samples).issubset(frame.index) or not set(feats).issubset(frame.columns):
            raise ValueError(f"Missing expected sample/feature in observed modality {m}")
        X = frame.loc[list(samples), feats].fillna(self.train_means[m]).to_numpy(dtype=np.float32)
        return np.maximum(X - self.shifts[m], 0.0) * self.scales[m]

    def impute_for_scenario(self, scenario_payload: dict) -> pd.DataFrame:
        if not hasattr(self, "components_"):
            raise RuntimeError("Call .fit() before imputation")
        present = list(scenario_payload["modalities_present"])
        target = scenario_payload["missing_modality"]
        samples = list(scenario_payload["samples"])
        if not present or target in present:
            raise ValueError("Need at least one observed modality and no target input")
        X_obs = np.concatenate([
            self._observed_block(m, scenario_payload["data"][m], samples)
            for m in present
        ], axis=1)
        H_obs = np.concatenate([self.components_[:, self.slices[m]] for m in present], axis=1)
        # Nonnegative least-squares approximation using multiplicative updates.
        # Components are FIXED, ensuring that hidden target measurements aren't used.
        numerator = np.maximum(X_obs @ H_obs.T, 0.0)
        gram = H_obs @ H_obs.T
        W = np.maximum(numerator / (gram.diagonal()[None, :] + 1e-7), 1e-6)
        for _ in range(self.transform_iter):
            W *= numerator / (W @ gram + 1e-7)
        Y = W @ self.components_[:, self.slices[target]]
        Y = Y / self.scales[target] + self.shifts[target]
        return pd.DataFrame(Y, index=samples, columns=self.feature_names[target])
