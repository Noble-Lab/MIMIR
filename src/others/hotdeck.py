"""Single-donor hot-deck imputation for MIMIR missing-modality scenarios.

All donors come from the training split. A prediction is one observed donor
profile, *not* a weighted average of neighboring donors (unlike TOBMI*).
"""
from __future__ import annotations

from typing import Mapping, Sequence
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


class HotDeckImputer:
    def __init__(self, multi_omic_data: Mapping[str, pd.DataFrame],
                 train_samples: Sequence[str], *, top_k: int = 1,
                 metric: str = "cosine", equal_modality_weight: bool = True,
                 seed: int = 42):
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.train_samples = list(train_samples)
        if len(set(self.train_samples)) != len(self.train_samples):
            raise ValueError("Duplicate training sample IDs")
        self.donors = {}
        self.feature_means = {}
        for m, df in multi_omic_data.items():
            if not set(self.train_samples).issubset(df.index):
                raise ValueError(f"Training samples missing from {m}")
            mat = df.loc[self.train_samples].copy()
            means = mat.mean(axis=0).fillna(0.0)
            self.feature_means[m] = means
            self.donors[m] = mat.fillna(means)
        self.top_k = top_k
        self.metric = metric
        self.equal_modality_weight = equal_modality_weight
        self.rng = np.random.default_rng(seed)

    def impute_for_scenario(self, scenario_payload: dict) -> pd.DataFrame:
        present = scenario_payload["modalities_present"]
        target = scenario_payload["missing_modality"]
        samples = list(scenario_payload["samples"])
        if not present or target in present:
            raise ValueError("Need at least one observed view, excluding target")

        train_parts, test_parts = [], []
        for m in present:
            donor = self.donors[m]
            new = scenario_payload["data"][m]
            if not set(samples).issubset(new.index) or not set(donor.columns).issubset(new.columns):
                raise ValueError(f"Scenario does not contain expected samples/features for {m}")
            new = new.loc[samples, donor.columns].fillna(self.feature_means[m])
            weight = (1.0 / np.sqrt(donor.shape[1])) if self.equal_modality_weight else 1.0
            train_parts.append(donor.to_numpy(dtype=np.float32) * weight)
            test_parts.append(new.to_numpy(dtype=np.float32) * weight)

        X_train = np.concatenate(train_parts, axis=1)
        X_new = np.concatenate(test_parts, axis=1)
        nn = NearestNeighbors(n_neighbors=min(self.top_k, len(self.train_samples)),
                              metric=self.metric, n_jobs=-1).fit(X_train)
        neighbors = nn.kneighbors(X_new, return_distance=False)
        # For top_k=1 this is deterministic nearest-donor hot deck; for top_k>1
        # select one neighbor randomly (seeded), still copying a real donor.
        positions = self.rng.integers(neighbors.shape[1], size=len(samples))
        donor_rows = neighbors[np.arange(len(samples)), positions]
        out = self.donors[target].iloc[donor_rows].copy()
        out.index = samples
        return out
