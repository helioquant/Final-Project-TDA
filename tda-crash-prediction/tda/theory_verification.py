"""
Numerical verification of THEORY.md (runs with numpy/matplotlib only).

Checks, with hard assertions:
  P1  Isometric embedding:  ‖z_i − z_j‖ == √(2(1−ρ_ij)) to machine precision.
  P2  Stability premise:    |ρ̂−ρ| ≤ δ  ⇒  ‖D̂−D‖∞ ≤ √(2δ).
  T3  Ultrametric ⇒ β1 = 0 at every scale (random hierarchical ultrametric).
  C4  Uniform correlation ⇒ β1 = 0 at every scale; square-loop control gives
      β1 = 1 on exactly (1, √2) — the hand-derived ground truth reused.
  P5  4-block ring ⇒ β1 = 1 precisely on (a, b); uniform matrix of the SAME
      mean correlation ⇒ β1 = 0 everywhere (the suppression contrast).

Also writes outputs/figures/theory_verification.png: β1(ε) for the ring vs
the matched-mean uniform surge, computed by the independent GF(2) engine.

Run:  python -m tda.theory_verification
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
from tda.flag_homology import flag_betti_numbers


def check_p1_embedding(seed=0, n=12, T=250):
    rng = np.random.default_rng(seed)
    R = rng.normal(0, 0.01, (T, n))
    Z = (R - R.mean(0)) / (R.std(0) * np.sqrt(T))
    rho = Z.T @ Z
    D_formula = np.sqrt(np.clip(2 * (1 - rho), 0, None))
    G = (Z[:, :, None] - Z[:, None, :])
    D_euclid = np.sqrt((G ** 2).sum(axis=0))
    err_offdiag = np.abs(D_formula - D_euclid)[~np.eye(n, dtype=bool)].max()
    assert err_offdiag < 1e-10, f"P1 embedding identity violated: {err_offdiag}"
    # Diagonal: rho_ii = 1 - O(1e-15) roundoff, and sqrt amplifies it to
    # sqrt(2*1e-15) ~ 5e-8 -- exactly Prop 2's sqrt(2*delta) bound. Assert it.
    diag_delta = np.abs(np.diag(rho) - 1).max()
    diag_err = np.abs(np.diag(D_formula)).max()
    assert diag_err <= np.sqrt(2 * diag_delta) + 1e-12
    return err_offdiag


def check_p2_stability(seed=1, n=15, trials=200):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for _ in range(trials):
        rho = np.clip(rng.uniform(-0.4, 0.95, (n, n)), -1, 1)
        rho = (rho + rho.T) / 2
        np.fill_diagonal(rho, 1)
        delta = rng.uniform(0.001, 0.1)
        noise = rng.uniform(-delta, delta, (n, n))
        noise = (noise + noise.T) / 2
        np.fill_diagonal(noise, 0)
        rho_hat = np.clip(rho + noise, -1, 1)
        D = np.sqrt(2 * (1 - rho))
        D_hat = np.sqrt(2 * (1 - rho_hat))
        ratio = np.abs(D_hat - D).max() / np.sqrt(2 * delta)
        worst = max(worst, ratio)
    assert worst <= 1.0 + 1e-12, f"P2 bound violated: ratio {worst}"
    return worst


def _random_ultrametric(n=16, seed=2):
    """Random hierarchical ultrametric via recursive bipartition: within-
    cluster distances strictly smaller than the merge height above them."""
    rng = np.random.default_rng(seed)
    D = np.zeros((n, n))

    def fill(idx, lo, hi):
        if len(idx) <= 1:
            return
        h = rng.uniform((lo + hi) / 2, hi)          # merge height for this split
        cut = rng.integers(1, len(idx))
        a, b = idx[:cut], idx[cut:]
        for i in a:
            for j in b:
                D[i, j] = D[j, i] = h
        fill(a, lo, (lo + h) / 2)
        fill(b, lo, (lo + h) / 2)

    fill(np.arange(n), 0.1, 1.4)
    return D


def check_t3_ultrametric(seed=2):
    D = _random_ultrametric(seed=seed)
    n = D.shape[0]
    # verify it IS ultrametric
    for i in range(n):
        for j in range(n):
            for k in range(n):
                assert D[i, k] <= max(D[i, j], D[j, k]) + 1e-12
    for eps in np.linspace(0.05, 1.5, 25):
        b = flag_betti_numbers(D, eps)
        assert b["beta1"] == 0, f"T3 violated at eps={eps}: {b}"
    return True


def check_c4_uniform_and_square():
    # uniform: constant off-diagonal distance
    n, d = 20, 1.0
    D = np.full((n, n), d)
    np.fill_diagonal(D, 0)
    for eps in np.linspace(0.1, 1.9, 30):
        assert flag_betti_numbers(D, eps)["beta1"] == 0
    # control with known nonzero answer: unit square, loop alive on (1, √2)
    P = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    Dsq = np.sqrt(((P[:, None] - P[None, :]) ** 2).sum(-1))
    assert flag_betti_numbers(Dsq, 1.2)["beta1"] == 1
    assert flag_betti_numbers(Dsq, 0.9)["beta1"] == 0
    assert flag_betti_numbers(Dsq, 1.5)["beta1"] == 0
    return True


def _ring_and_uniform(n_blocks=4, per=6, a=0.80, b=1.30):
    n = n_blocks * per
    block = np.repeat(np.arange(n_blocks), per)
    D = np.full((n, n), b)
    for i in range(n):
        for j in range(n):
            if block[i] == block[j]:
                D[i, j] = 0.35
            elif (block[i] - block[j]) % n_blocks in (1, n_blocks - 1):
                D[i, j] = a
    np.fill_diagonal(D, 0)
    # matched-mean uniform surrogate
    iu = np.triu_indices(n, 1)
    d_bar = D[iu].mean()
    U = np.full((n, n), d_bar)
    np.fill_diagonal(U, 0)
    return D, U, a, b


def check_p5_ring_vs_uniform(fig_path=None):
    D, U, a, b = _ring_and_uniform()
    eps_grid = np.linspace(0.4, 1.45, 36)
    b1_ring = [flag_betti_numbers(D, e)["beta1"] for e in eps_grid]
    b1_unif = [flag_betti_numbers(U, e)["beta1"] for e in eps_grid]
    for e, v in zip(eps_grid, b1_ring):
        if a + 1e-9 < e < b - 1e-9:
            assert v == 1, f"P5: expected beta1=1 at eps={e}, got {v}"
        if e < a - 1e-9 or e > b + 1e-9:
            assert v == 0, f"P5: expected beta1=0 at eps={e}, got {v}"
    assert all(v == 0 for v in b1_unif), "C4: uniform surrogate produced a loop"

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.step(eps_grid, b1_ring, where="mid", color="#d62728", lw=2,
            label="4-block contagion ring (Prop 5)")
    ax.step(eps_grid, b1_unif, where="mid", color="#1f77b4", lw=2,
            label="uniform surge, same mean distance (Cor 4)")
    ax.axvspan(a, b, color="#d62728", alpha=0.08,
               label=f"predicted loop interval (a,b)=({a},{b})")
    ax.set_xlabel(r"filtration scale $\epsilon$")
    ax.set_ylabel(r"$\beta_1(\epsilon)$  (independent GF(2) engine)")
    ax.set_yticks([0, 1])
    ax.set_title("Theorem check: cyclic structure carries the loop; "
                 "uniform correlation carries none")
    ax.legend(fontsize=8, loc="center left")
    fig.tight_layout()
    fig_path = fig_path or (config.FIGURE_DIR / "theory_verification.png")
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=config.FIGURE_DPI)
    plt.close(fig)
    return fig_path


def main():
    print("P1 embedding identity     : max err "
          f"{check_p1_embedding():.2e}  PASS")
    print("P2 stability bound        : worst ratio "
          f"{check_p2_stability():.3f} <= 1  PASS")
    check_t3_ultrametric()
    print("T3 ultrametric => beta1=0 : 25 scales, exhaustive strong-triangle "
          "check  PASS")
    check_c4_uniform_and_square()
    print("C4 uniform => beta1=0     : 30 scales + square-loop control  PASS")
    fig = check_p5_ring_vs_uniform()
    print(f"P5 ring loop on (a,b)     : exact interval match  PASS  -> {fig}")
    print("ALL THEORY VERIFICATIONS PASSED")


if __name__ == "__main__":
    main()
