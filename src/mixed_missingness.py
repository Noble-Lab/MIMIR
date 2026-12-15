"""
Mixed missingness: whole modalities missing AND missing values in the modalities
that are present.

A scenario is (missing_modalities, p, seed):
  - every modality in missing_modalities is absent and is imputed from the others
    (scored over all of its entries: missing-modality accuracy);
  - every present modality has a fraction p of its entries masked (MCAR) and those
    entries are imputed (scored over the masked entries: missing-value accuracy).

Masks are drawn exactly like src.impute.mask_and_predict (masking_policy="random"):
one rng = np.random.default_rng(seed), one uniform draw per modality in the order of
multi_omic_data, entry masked if draw < p (natural NaNs never masked). Hence
  - seed=1, p=0.3 reproduces the notebook-5 MCAR test masks, and
  - masks are nested across p for a given seed (20% subset of 30% subset of 40%).
Masks are drawn for every modality, including the ones that are then dropped as
missing, so a modality's mask does not depend on which other modality is missing.
"""
import itertools
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from .translation import impute_missing_modalities_for_scenario
from .impute import impute_missing_values
from .evaluation import evaluate_imputations, evaluate_values_imputation


def make_value_masks(
    multi_omic_data: Dict[str, pd.DataFrame],
    samples: List[str],
    fractions: Sequence[float],
    seed: int,
) -> Dict[float, Dict[str, pd.DataFrame]]:
    """{p: {mod: bool DataFrame [samples x features]}}, True = artificially masked."""
    rng = np.random.default_rng(seed)
    masks = {p: {} for p in fractions}
    for mod, df in multi_omic_data.items():
        X = df.loc[samples].values.astype(float)
        u = rng.random(X.shape)
        eligible = ~np.isnan(X)
        for p in fractions:
            masks[p][mod] = pd.DataFrame((u < p) & eligible, index=samples, columns=df.columns)
    return masks


def corrupt_present(
    multi_omic_data: Dict[str, pd.DataFrame],
    samples: List[str],
    masks: Dict[str, pd.DataFrame],
    missing_modalities: Sequence[str],
) -> Dict[str, pd.DataFrame]:
    """Present modalities only, restricted to samples, with masked entries set to NaN."""
    out = {}
    for mod, df in multi_omic_data.items():
        if mod in missing_modalities:
            continue
        X = df.loc[samples].values.astype(float, copy=True)
        X[masks[mod].values] = np.nan
        out[mod] = pd.DataFrame(X, index=samples, columns=df.columns)
    return out


def missing_sets(modalities: Sequence[str], max_missing: Optional[int] = None) -> List[Tuple[str, ...]]:
    """All sets of missing modalities that leave at least one modality present
    (including the empty set), in a fixed order."""
    k_max = len(modalities) - 1 if max_missing is None else min(max_missing, len(modalities) - 1)
    return [tuple(c) for k in range(k_max + 1) for c in itertools.combinations(modalities, k)]


def mimir_predict(
    model,
    mask_values: Dict[str, float],
    corrupted: Dict[str, pd.DataFrame],
    missing_modalities: Sequence[str],
    multi_omic_data: Dict[str, pd.DataFrame],
    device: torch.device,
    self_weight: float = 10.0,
    batch_size: int = 256,
) -> Dict[str, pd.DataFrame]:
    """MIMIR with the existing inference code, unchanged:
      - missing modalities: mean of the present modalities' shared embeddings
        (impute_missing_modalities_for_scenario; NaNs -> sentinel);
      - present modalities: self-weighted mean over the present modalities
        (impute_missing_values, self_weight for the modality itself, 1 for the others).
    Returns full reconstructions {mod: DataFrame} for every modality."""
    preds = {}
    if missing_modalities:
        raw = impute_missing_modalities_for_scenario(
            model=model, mask_values=mask_values, data_present=corrupted,
            target_modalities=list(missing_modalities), batch_size=batch_size, device=device)
        for mod, (X, order) in raw.items():
            preds[mod] = pd.DataFrame(X.numpy(), index=order, columns=multi_omic_data[mod].columns)
    raw = impute_missing_values(
        model=model, mask_values=mask_values, data_corrupted=corrupted,
        batch_size=batch_size, device=device, self_weight=self_weight)
    for mod, (X, order) in raw.items():
        preds[mod] = pd.DataFrame(X.numpy(), index=order, columns=multi_omic_data[mod].columns)
    return preds


def mofa_predict(
    mofa_imputer,
    corrupted: Dict[str, pd.DataFrame],
    missing_modalities: Sequence[str],
    samples: List[str],
) -> Dict[str, pd.DataFrame]:
    """MOFA+ (inductive MOFAGlobalImputer, as in notebooks 4 and 6): factors are
    projected from the CORRUPTED present modalities (its usual projection, NaNs -> 0),
    then every modality is reconstructed as Z W^T. For the present modalities this
    equals MOFAGlobalImputer.transform(..., only_na=False) on the masked entries.
    (impute_for_scenario is not used: it projects from the clean multi_omic_data.)"""
    present = [m for m in mofa_imputer.views_order if m in corrupted]
    Z = mofa_imputer._get_Z_from_data(data_dict=corrupted, samples=samples, modalities_present=present)
    return {mod: mofa_imputer._reconstruct_view(Z_new=Z, target_mod=mod, samples=samples)
            for mod in list(missing_modalities) + present}


def score_scenario(
    preds: Dict[str, pd.DataFrame],
    multi_omic_data: Dict[str, pd.DataFrame],
    masks: Dict[str, pd.DataFrame],
    missing_modalities: Sequence[str],
) -> List[dict]:
    """Missing modalities: Pearson etc. over all entries (evaluate_imputations).
    Present modalities: over the masked entries (evaluate_values_imputation)."""
    present = [m for m in multi_omic_data if m not in missing_modalities]
    rows = []
    for mod in missing_modalities:
        key = (tuple(sorted(present)), mod)
        d = evaluate_imputations({key: preds[mod]}, multi_omic_data, plot_scatter=False)[key]
        rows.append(dict(modality=mod, task="missing modality", **{k: d[k] for k in ("pearson", "spearman", "mse", "n_points")}))
    scored = [m for m in present if masks[m].values.any()]
    if scored:
        m_vals = evaluate_values_imputation(
            pred_dfs={m: preds[m] for m in scored}, mask_dfs={m: masks[m] for m in scored},
            multi_omic_data=multi_omic_data, evaluate_on="masked", plot_scatter=False)
        for mod, d in m_vals.items():
            rows.append(dict(modality=mod, task="missing values", **{k: d[k] for k in ("pearson", "spearman", "mse", "n_points")}))
    return rows


def run_grid(
    methods: Dict[str, Callable[[Dict[str, pd.DataFrame], Tuple[str, ...]], Dict[str, pd.DataFrame]]],
    multi_omic_data: Dict[str, pd.DataFrame],
    samples: List[str],
    scenarios: Sequence[Tuple[Tuple[str, ...], float]],
    seeds: Sequence[int],
    verbose: bool = True,
) -> pd.DataFrame:
    """Evaluate every method on every (missing_modalities, p) scenario and mask seed.

    methods: {name: f(corrupted_present_data, missing_modalities) -> {mod: DataFrame}}
    Scenarios with p == 0 have no random component and are run for the first seed only.
    Returns one row per (method, seed, p, missing set, scored modality)."""
    fractions = sorted({p for _, p in scenarios})
    rows = []
    for seed in seeds:
        masks_by_p = make_value_masks(multi_omic_data, samples, fractions, seed)
        for missing, p in scenarios:
            if p == 0 and seed != seeds[0]:
                continue
            masks = masks_by_p[p]
            corrupted = corrupt_present(multi_omic_data, samples, masks, missing)
            for name, predict in methods.items():
                preds = predict(corrupted, missing)
                for r in score_scenario(preds, multi_omic_data, masks, missing):
                    rows.append(dict(method=name, seed=seed, p=p, missing=";".join(missing),
                                     present=";".join(m for m in multi_omic_data if m not in missing), **r))
            if verbose:
                print(f"seed {seed} | p={p:.2f} | missing={list(missing) or '-'} done")
    return pd.DataFrame(rows)
