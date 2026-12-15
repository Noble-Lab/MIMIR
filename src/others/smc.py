"""Structured Matrix Completion (SMC) baseline for MIMIR missing-modality imputation.

Python port of ``smc.FUN`` from the authors' R package
(https://github.com/celehs/StructureMC, R/StructureMC.R), i.e. the estimator of
Cai, Cai & Zhang (2016), "Structured Matrix Completion with Applications to
Genomic Data Integration", JASA (arXiv:1504.01823).

Block layout (rows = samples, columns = features)::

                  observed cols   missing cols
    train rows        A11             A12
    held-out rows     A21             A22 (unknown; estimated)

Algorithm (``smc.FUN``, defaults c_T = 2, col_thresh = TRUE):

1. Economy SVDs: [A11; A21] = U1 S1 V1'   and   [A11, A12] = U2 S2 V2'.
2. Z11 = U2' A11 V1,   Z12 = U2' A12,   Z21 = A21 V1.
3. Rank selection: scanning s = min(m1, m2), ..., 1, r_hat is the FIRST
   (largest) s with Z11[1:s, 1:s] non-singular (|det| >= 1e-8,
   matrixcalc::is.singular.matrix) and
      col_thresh: || Z21[, 1:s] ginv(Z11[1:s, 1:s]) ||_2 <= c_T sqrt(p1 / m1)
      otherwise : || ginv(Z11[1:s, 1:s]) Z12[1:s, ] ||_2 <= c_T sqrt(p2 / m2)
   with ginv = MASS::ginv (SVD, singular values <= sqrt(eps) * d_max dropped).
   r_hat = 0 if no s qualifies.
4. A22_hat = Z21[, 1:r] ginv(Z11[1:r, 1:r]) Z12[1:r, ]   (zero matrix if r = 0).

``smc_reference`` is a literal transcription (one SVD-pseudoinverse per s:
O(m^4), only usable on small matrices). ``structured_matrix_completion`` returns
the same r_hat and A22_hat but avoids most per-s SVDs: every s is rejected only
when its criterion provably exceeds the threshold (see ``_select_rank``), and the
accepted s is always confirmed with the literal R computation. No rank cap,
truncated SVD, or tuning is used.

In MIMIR the held-out samples' OBSERVED modalities enter the SVD of [A11; A21]
(SMC is transductive, as in Cai, Cai & Zhang, 2016). Held-out TARGET values are never read.

``inductive=True`` is a MODIFICATION, not the published estimator: V1 comes from
the SVD of A11 alone and the rank uses the row criterion (col_thresh = FALSE),
so everything is fitted on training samples and A22_hat = A21 @ B with
B = V1[, 1:r] ginv(Z11[1:r, 1:r]) Z12[1:r, ] applied to each sample independently.
"""
from __future__ import annotations

import math
import time
from typing import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.linalg import lapack

DEFAULT_C_T = 2.0            # smc.FUN: if (missing("c_T")) c_T = 2
DEFAULT_COL_THRESH = True    # smc.FUN: if (missing("col_thresh")) col_thresh = TRUE
R_SINGULAR_TOL = 1e-8        # matrixcalc::is.singular.matrix(x, tol = 1e-8)
R_GINV_TOL = math.sqrt(np.finfo(np.float64).eps)  # MASS::ginv(X, tol = sqrt(.Machine$double.eps))
_REL_MARGIN = 1e-6           # criteria this close to the threshold use the literal R computation


# --------------------------------------------------------------------------
# Literal R semantics (NumPy)
# --------------------------------------------------------------------------
def r_ginv(X):
    """MASS::ginv: SVD pseudoinverse keeping singular values d > tol * d[1]."""
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    U, d, Vt = np.linalg.svd(X, full_matrices=False)
    keep = d > max(R_GINV_TOL * d[0], 0.0) if d.size else np.zeros(0, bool)
    if not keep.any():
        return np.zeros(X.shape[::-1])
    return (Vt[keep].T / d[keep]) @ U[:, keep].T


def r_is_singular(X):
    """matrixcalc::is.singular.matrix: abs(det(X)) < 1e-8 (det via LU, as in R)."""
    sign, logabsdet = np.linalg.slogdet(np.atleast_2d(X))
    return bool(sign == 0 or logabsdet < math.log(R_SINGULAR_TOL))


def r_spectral_norm(X):
    """matrixcalc::spectral.norm: sqrt of the largest eigenvalue of t(X) %*% X."""
    X = np.atleast_2d(X)
    return math.sqrt(max(float(np.linalg.eigvalsh(X.T @ X)[-1]), 0.0))


def _smc_blocks(A11, A12, A21, U2=None, inductive=False):
    """Steps 1-2: (Z11, Z12, Z21, S1[0], S2[0]) from NumPy economy SVDs."""
    _, S1, V1t = np.linalg.svd(A11 if inductive else np.vstack([A11, A21]), full_matrices=False)
    if U2 is None:
        U2, S2, _ = np.linalg.svd(np.hstack([A11, A12]), full_matrices=False)
    else:
        U2, S2 = U2
    Z11 = (U2.T @ A11) @ V1t.T
    return Z11, U2.T @ A12, A21 @ V1t.T, float(S1[0]), float(S2[0])


def _check_blocks(A11, A12, A21):
    A11, A12, A21 = (np.atleast_2d(np.asarray(a, dtype=np.float64)) for a in (A11, A12, A21))
    if A12.shape[0] != A11.shape[0] or A21.shape[1] != A11.shape[1]:
        raise ValueError(f"Incompatible blocks: A11 {A11.shape}, A12 {A12.shape}, A21 {A21.shape}")
    if min(A11.shape) == 0 or A12.shape[1] == 0 or A21.shape[0] == 0:
        raise ValueError("SMC needs non-empty A11, A12 and A21")
    if not all(np.isfinite(a).all() for a in (A11, A12, A21)):
        raise ValueError("SMC blocks must be finite (impute natural NaNs first)")
    return A11, A12, A21


def _thresholds(A11, A12, A21, c_T):
    m1, m2 = A11.shape
    p1, p2 = m1 + A21.shape[0], m2 + A12.shape[1]
    return c_T * math.sqrt(p1 / m1), c_T * math.sqrt(p2 / m2), min(m1, m2)


def smc_reference(A11, A12, A21, c_T=DEFAULT_C_T, col_thresh=DEFAULT_COL_THRESH, inductive=False):
    """Literal transcription of smc.FUN (one ginv per candidate s). Returns (A22_hat, r_hat).

    Cost is O(min(m1, m2)^4) in the worst case, so use it for small matrices or
    validation only; ``structured_matrix_completion`` is the scalable equivalent.
    ``inductive=True`` gives the train-only modification (requires col_thresh=False).
    """
    A11, A12, A21 = _check_blocks(A11, A12, A21)
    if inductive and col_thresh:
        raise ValueError("inductive SMC requires col_thresh=False (the column criterion uses A21)")
    thresh1, thresh2, m = _thresholds(A11, A12, A21, c_T)
    Z11, Z12, Z21, _, _ = _smc_blocks(A11, A12, A21, inductive=inductive)
    r = 0
    for s in range(m, 0, -1):
        Zs = Z11[:s, :s]
        if r_is_singular(Zs):
            continue
        if col_thresh:
            ok = r_spectral_norm(Z21[:, :s] @ r_ginv(Zs)) <= thresh1
        else:
            ok = r_spectral_norm(r_ginv(Zs) @ Z12[:s, :]) <= thresh2
        if ok:
            r = s
            break
    if r == 0:
        return np.zeros((A21.shape[0], A12.shape[1])), 0
    return Z21[:, :r] @ r_ginv(Z11[:r, :r]) @ Z12[:r, :], r


# --------------------------------------------------------------------------
# Linear-algebra backend for the rank scan: NumPy/SciPy (CPU) or torch (CUDA, float64)
# --------------------------------------------------------------------------
def resolve_device(device="auto"):
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError(f"Unknown device {device!r}")
    if device == "cpu":
        return "cpu"
    try:
        import torch
        has_cuda = torch.cuda.is_available()
    except ImportError:
        has_cuda = False
    if device == "cuda" and not has_cuda:
        raise RuntimeError("device='cuda' requested but torch with CUDA is unavailable")
    return "cuda" if has_cuda else "cpu"


class _Backend:
    """Small set of float64 kernels used by the scan, on NumPy/SciPy or torch-CUDA."""

    def __init__(self, device):
        self.device = device
        if device == "cuda":
            import torch
            self.t = torch
            self.dev = torch.device("cuda")

    def put(self, x):
        if self.device == "cpu":
            return np.ascontiguousarray(x, dtype=np.float64)
        return self.t.as_tensor(np.asarray(x, dtype=np.float64), device=self.dev)

    def get(self, x):
        return x if self.device == "cpu" else x.cpu().numpy()

    def svd(self, X):
        if self.device == "cpu":
            return np.linalg.svd(X, full_matrices=False)
        return self.t.linalg.svd(X, full_matrices=False)

    def lu(self, X):
        """LU with partial pivoting -> (factor, log|det|, any-zero-pivot)."""
        if self.device == "cpu":
            lu, piv, _ = lapack.dgetrf(X)
            diag = np.abs(np.diagonal(lu))
            zero = bool((diag == 0).any())
            with np.errstate(divide="ignore"):
                return (lu, piv), float(np.log(diag).sum()), zero
        LU, piv, _ = self.t.linalg.lu_factor_ex(X)
        diag = LU.diagonal().abs()
        return (LU, piv), float(diag.log().sum()), bool((diag == 0).any())

    def inv_from_lu(self, fac, s):
        if self.device == "cpu":
            inv, info = lapack.dgetri(*fac)
            return inv if info == 0 else None
        I = self.t.eye(s, dtype=self.t.float64, device=self.dev)
        return self.t.linalg.lu_solve(fac[0], fac[1], I)

    def cholesky(self, C):
        if self.device == "cpu":
            L, info = lapack.dpotrf(C, lower=1, clean=1)
            return L if info == 0 else None
        L, info = self.t.linalg.cholesky_ex(C)
        return L if int(info) == 0 else None

    def cho_solve(self, L, B):
        if self.device == "cpu":
            return lapack.dpotrs(L, B, lower=1)[0]
        return self.t.cholesky_solve(B, L)

    def eye(self, s):
        return np.eye(s) if self.device == "cpu" else self.t.eye(s, dtype=self.t.float64, device=self.dev)

    def all_finite(self, X):
        return bool(np.isfinite(X).all()) if self.device == "cpu" else bool(self.t.isfinite(X).all())

    def fro(self, X):
        return float(np.linalg.norm(X)) if self.device == "cpu" else float(self.t.linalg.norm(X))

    def norm1_inf(self, X):
        """(max abs column sum, max abs row sum)."""
        A = abs(X)
        return float(A.sum(0).max()), float(A.sum(1).max())

    def eigh_top(self, G):
        if self.device == "cpu":
            w, V = np.linalg.eigh(G)
        else:
            w, V = self.t.linalg.eigh(G)
        return float(w[-1]), V[:, -1]

    def spectral_norm(self, M):
        """Largest singular value via the smaller Gram matrix (= spectral.norm)."""
        G = M @ M.T if M.shape[0] <= M.shape[1] else M.T @ M
        lam = np.linalg.eigvalsh(G)[-1] if self.device == "cpu" else self.t.linalg.eigvalsh(G)[-1]
        return math.sqrt(max(float(lam), 0.0))


def _spectral_upper_bound(X, be, limit, squarings=4):
    """Rigorous upper bound on ||X||_2: min(||X||_F, sqrt(||X||_1 ||X||_inf)), refined
    (only if needed to get below ``limit``) by ||X||_2^2 <= ||(X'X)^(2^k)||_F^(1/2^k)."""
    n1, ninf = be.norm1_inf(X)
    ub = min(be.fro(X), math.sqrt(n1 * ninf))
    if ub < limit or squarings == 0:
        return ub
    H = X.T @ X
    log_f = 0.0                       # log ||(X'X)^(2^j)||_F, tracked with rescaling
    for j in range(squarings + 1):
        f = be.fro(H)
        if not math.isfinite(f) or f == 0.0:
            return ub if f != 0.0 else 0.0
        log_f = (2.0 * log_f if j else 0.0) + math.log(f)
        if j == squarings:
            break
        H = H / f
        H = H @ H
    return min(ub, math.exp(0.5 * log_f / 2 ** squarings))


def _pinv_lower_bound(Zs, Ws, sigma1_up, w_up, be):
    """Rigorous lower bound on ||Ws ginv(Zs)||_2 that holds even when ginv truncates.

    For x = Zs' y:  ginv(Zs) Zs x = V_K V_K' x  and  ||V_D' x|| = ||S_D U_D' y|| <=
    tol * sigma1(Zs) ||y||  (D = dropped singular values), hence
        ||Ws ginv(Zs)|| >= (||Ws x|| - ||Ws|| tol sigma1 ||y||) / ||Zs x||.
    y is taken from a Tikhonov-filtered estimate of the leading direction.
    """
    s = Zs.shape[0]
    mu = (1e4 * R_GINV_TOL * sigma1_up) ** 2
    L = be.cholesky(Zs @ Zs.T + mu * be.eye(s))
    if L is None:
        return -math.inf
    Mt = be.cho_solve(L, Zs @ Ws.T)          # (Ws Zs' (Zs Zs' + mu I)^-1)'
    if Mt.shape[1] <= s:
        _, u = be.eigh_top(Mt.T @ Mt)
        w = Mt @ u
    else:
        _, w = be.eigh_top(Mt @ Mt.T)
    nw = be.fro(w)
    if not nw > 0:
        return -math.inf
    y = be.cho_solve(L, (w / nw).reshape(-1, 1))
    x = Zs.T @ y
    den = be.fro(Zs @ x)
    if not den > 0:
        return -math.inf
    return (be.fro(Ws @ x) - w_up * R_GINV_TOL * sigma1_up * be.fro(y)) / den


def _exact_criterion(Zs, Ws, be):
    """||Ws ginv(Zs)||_2 with MASS::ginv truncation (= ||Ws V_K S_K^-1||_2)."""
    _, d, Vt = be.svd(Zs)
    d0 = float(d[0])
    if not d0 > 0:
        return 0.0
    keep = d > R_GINV_TOL * d0
    if not bool(keep.any()):
        return 0.0
    return be.spectral_norm((Ws @ Vt[keep].T) / d[keep])


def _select_rank(Z, W, thresh, m, sigma1_up, w_up, be, verbose=False):
    """r_hat = largest s <= m with det(Z[:s,:s]) not singular and ||W[:, :s] ginv(Z[:s,:s])|| <= thresh.

    Identical decision rule to smc.FUN; per s (top-down):
      * singularity: log|det| from LU with partial pivoting (as R's det()).
      * if sigma_min(Z_s) > tol * sigma1(Z_s) is certified (upper bound on ||Z_s^-1||_2
        and sigma1(Z_s) <= sigma1(A11)), ginv(Z_s) = Z_s^-1 and the criterion is
        computed from the LU inverse; it is rejected if clearly above thresh.
      * otherwise a rigorous lower bound (``_pinv_lower_bound``) can reject s.
      * anything not rejected (borderline or passing) is evaluated with the
        literal SVD/ginv computation, which alone decides acceptance.
    """
    log_tol = math.log(R_SINGULAR_TOL)
    hi = thresh * (1 + _REL_MARGIN)
    cert_limit = 0.5 / (R_GINV_TOL * sigma1_up)   # ||Z_s^-1|| below this => no ginv truncation
    stats = dict(singular=0, rejected_inverse=0, rejected_bound=0, exact_evaluations=0)
    t0 = time.time()
    for s in range(m, 0, -1):
        if verbose and s % 500 == 0:
            print(f"    SMC scan s={s} ({time.time() - t0:.0f}s) {stats}", flush=True)
        Zs, Ws = Z[:s, :s], W[:, :s]
        fac, logabsdet, zero_pivot = be.lu(Zs)
        if zero_pivot or logabsdet < log_tol:
            stats["singular"] += 1
            continue
        X = be.inv_from_lu(fac, s)
        if X is not None and be.all_finite(X) and _spectral_upper_bound(X, be, cert_limit) < cert_limit:
            if be.spectral_norm(Ws @ X) > hi:
                stats["rejected_inverse"] += 1
                continue
        elif _pinv_lower_bound(Zs, Ws, sigma1_up, w_up, be) > hi:
            stats["rejected_bound"] += 1
            continue
        stats["exact_evaluations"] += 1
        crit = _exact_criterion(Zs, Ws, be)
        if crit <= thresh:
            return s, crit, stats
    return 0, None, stats


def structured_matrix_completion(A11, A12, A21, *, c_T=DEFAULT_C_T, col_thresh=DEFAULT_COL_THRESH,
                                 device="auto", train_svd=None, verbose=False, inductive=False):
    """Estimate A22 with smc.FUN's estimator; returns (A22_hat, info dict).

    ``train_svd`` = (U2, S2), an economy SVD of the training matrix [A11, A12]
    with columns in ANY order (U2, S2 are invariant to column permutation),
    so it can be shared across scenarios with the same modality set.
    ``inductive=True``: the train-only modification, = A21 @ fit_inductive_smc(A11, A12).
    """
    A11, A12, A21 = _check_blocks(A11, A12, A21)
    if inductive:
        B, info = fit_inductive_smc(A11, A12, c_T=c_T, col_thresh=col_thresh, device=device,
                                    train_svd=train_svd, verbose=verbose)
        return A21 @ B, info
    return _smc_core(A11, A12, A21, c_T, col_thresh, device, train_svd, verbose)


def fit_inductive_smc(A11, A12, *, c_T=DEFAULT_C_T, col_thresh=False, device="auto",
                      train_svd=None, verbose=False):
    """Train-only SMC modification (NOT the published estimator); returns (B, info).

    V1 from the SVD of A11 (training rows only), rank from the row criterion
    ||ginv(Z11_s) Z12_s|| <= c_T sqrt(p2 / m2), B = V1_r ginv(Z11_r) Z12_r.
    Predict any held-out sample independently with a21 @ B.
    """
    if col_thresh:
        raise ValueError("inductive SMC requires col_thresh=False (the column criterion uses A21)")
    A11, A12, _ = _check_blocks(A11, A12, np.zeros((1, np.shape(A11)[1])))
    return _smc_core(A11, A12, None, c_T, False, device, train_svd, verbose)


def _smc_core(A11, A12, A21, c_T, col_thresh, device, train_svd, verbose):
    """Steps 1-4. With A21 given (published, transductive) returns A22_hat; with
    A21=None (inductive modification) returns B such that A22_hat = A21 @ B."""
    inductive = A21 is None
    m1, m2 = A11.shape
    m = min(m1, m2)
    thresh2 = c_T * math.sqrt((m2 + A12.shape[1]) / m2)
    device = resolve_device(device)
    be = _Backend(device)
    t0 = time.time()
    a11, a12 = be.put(A11), be.put(A12)
    _, S1, V1t = be.svd(a11 if inductive else be.put(np.vstack([A11, A21])))
    if train_svd is None:
        U2, S2, _ = be.svd(be.put(np.hstack([A11, A12])))
    else:
        U2, S2 = be.put(train_svd[0]), np.asarray(train_svd[1])
        if U2.shape[0] != A11.shape[0] or U2.shape[1] != min(A11.shape[0], A11.shape[1] + A12.shape[1]):
            raise ValueError("train_svd does not match the [A11, A12] block")
    Z11 = (U2.T @ a11) @ V1t.T
    Z12 = U2.T @ a12
    # Z21 = A21 V1 (transductive) or V1 itself (inductive: A21 @ B is applied later)
    Z21 = V1t.T if inductive else be.put(A21) @ V1t.T
    del a11, a12
    # sigma1(Z11[:s,:s]) <= sigma1(A11) <= min(sigma1[A11(;A21)], sigma1[A11,A12])
    s1, s2 = float(S1[0]), float(S2[0])
    sigma1_up = min(s1, s2) * (1 + 1e-8)
    t_svd = time.time() - t0
    if col_thresh:   # ||Z21_s ginv(Z11_s)||, ||Z21|| <= ||A21|| <= sigma1([A11; A21])
        thresh = c_T * math.sqrt((m1 + A21.shape[0]) / m1)
        r, crit, stats = _select_rank(Z11, Z21, thresh, m, sigma1_up, s1 * (1 + 1e-8), be, verbose)
    else:            # ||ginv(Z11_s) Z12_s|| = ||Z12_s' ginv(Z11_s')||
        thresh = thresh2
        r, crit, stats = _select_rank(Z11.T, Z12.T, thresh, m, sigma1_up, s2 * (1 + 1e-8), be, verbose)
    if r > 0:        # step 4 in literal R form, on CPU
        z21, z11, z12 = (be.get(x) for x in (Z21[:, :r], Z11[:r, :r], Z12[:r, :]))
        out = z21 @ r_ginv(z11) @ z12
    else:
        out = np.zeros((m2 if inductive else A21.shape[0], A12.shape[1]))
    info = dict(selected_rank=int(r), criterion_at_rank=crit, threshold=thresh,
                c_T=float(c_T), col_thresh=bool(col_thresh), inductive=inductive, max_candidate_rank=int(m),
                m1=int(m1), m2=int(m2), p1=None if inductive else int(m1 + A21.shape[0]),
                p2=int(m2 + A12.shape[1]), device=device, scan=stats,
                seconds_svd=round(t_svd, 2), seconds_total=round(time.time() - t0, 2))
    return out, info


# --------------------------------------------------------------------------
# MIMIR scenario adapter
# --------------------------------------------------------------------------
class SMCImputer:
    """Leave-modality-out SMC on MIMIR's standardized (z-scored, signed) data.

    Per scenario: A11/A12 = training samples' observed/target modalities,
    A21 = held-out samples' observed modalities from the scenario payload.
    Natural NaNs are filled with training feature means (as in the hot-deck/NMF
    baselines); no shifting or rescaling is applied. Held-out target values are
    never accessed. Selected ranks/diagnostics are kept in ``self.diagnostics``.

    ``inductive=True`` (modification, needs col_thresh=False): B is fitted on the
    training samples only, once per scenario type, and each held-out sample is
    predicted independently as a21 @ B; held-out data never enter the fit.
    """

    def __init__(self, multi_omic_data: Mapping[str, pd.DataFrame], train_samples: Sequence[str], *,
                 c_T: float = DEFAULT_C_T, col_thresh: bool = DEFAULT_COL_THRESH,
                 device: str = "auto", verbose: bool = True, inductive: bool = False):
        self.train_samples = list(train_samples)
        if len(set(self.train_samples)) != len(self.train_samples):
            raise ValueError("Duplicate training sample IDs")
        if inductive and col_thresh:
            raise ValueError("inductive SMC requires col_thresh=False (the column criterion uses A21)")
        self.c_T, self.col_thresh, self.verbose = float(c_T), bool(col_thresh), verbose
        self.inductive = bool(inductive)
        self._inductive_fits = {}
        self.device = resolve_device(device)
        self.feature_names, self.train_means, self.train_blocks = {}, {}, {}
        for m, df in multi_omic_data.items():
            if not set(self.train_samples).issubset(df.index):
                raise ValueError(f"Training samples missing from {m}")
            train = df.loc[self.train_samples]
            means = train.mean(axis=0).fillna(0.0)
            self.feature_names[m] = list(df.columns)
            self.train_means[m] = means
            self.train_blocks[m] = train.fillna(means).to_numpy(dtype=np.float64)
        self._train_svd_cache = {}
        self.diagnostics = {}

    def _train_svd(self, modalities):
        """Economy SVD (U2, S2) of the training matrix over ``modalities``; cached because
        U2 and S2 do not depend on the column order, i.e. on which modality is the target."""
        key = tuple(sorted(modalities))
        if key not in self._train_svd_cache:
            be = _Backend(self.device)
            U2, S2, _ = be.svd(be.put(np.hstack([self.train_blocks[m] for m in key])))
            self._train_svd_cache[key] = (be.get(U2), be.get(S2))
        return self._train_svd_cache[key]

    def impute_for_scenario(self, scenario_payload: dict) -> pd.DataFrame:
        present = list(scenario_payload["modalities_present"])
        target = scenario_payload["missing_modality"]
        samples = list(scenario_payload["samples"])
        if not present or target in present:
            raise ValueError("Need at least one observed modality and no target input")
        if set(samples) & set(self.train_samples):
            raise ValueError("Held-out samples overlap the training samples")
        A21_parts = []
        for m in present:
            new = scenario_payload["data"][m]
            feats = self.feature_names[m]
            if not set(samples).issubset(new.index) or not set(feats).issubset(new.columns):
                raise ValueError(f"Scenario does not contain expected samples/features for {m}")
            A21_parts.append(new.loc[samples, feats].fillna(self.train_means[m]).to_numpy(dtype=np.float64))
        A11 = np.hstack([self.train_blocks[m] for m in present])
        A12 = self.train_blocks[target]
        A21 = np.hstack(A21_parts)
        if self.verbose:
            print(f"  SMC {target}: A11 {A11.shape}, A12 {A12.shape}, A21 {A21.shape}, device={self.device}",
                  flush=True)
        if self.inductive:
            fit_key = (tuple(present), target)   # B's rows follow this column order
            if fit_key not in self._inductive_fits:
                self._inductive_fits[fit_key] = fit_inductive_smc(
                    A11, A12, c_T=self.c_T, device=self.device,
                    train_svd=self._train_svd(present + [target]), verbose=self.verbose)
            B, info = self._inductive_fits[fit_key]
            A22_hat = A21 @ B
        else:
            A22_hat, info = structured_matrix_completion(
                A11, A12, A21, c_T=self.c_T, col_thresh=self.col_thresh, device=self.device,
                train_svd=self._train_svd(present + [target]), verbose=self.verbose)
        key = "+".join(sorted(present)) + "->" + target
        self.diagnostics[key] = info
        if self.verbose:
            print(f"  SMC {target}: selected rank {info['selected_rank']} "
                  f"(threshold {info['threshold']:.4f}), scan {info['scan']}, {info['seconds_total']}s", flush=True)
        return pd.DataFrame(A22_hat, index=samples, columns=self.feature_names[target])
