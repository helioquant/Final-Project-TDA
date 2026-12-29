"""
Minimal flag-complex homology over GF(2) (Kunal Jha).

Computes β0 and β1 of the Vietoris–Rips (flag) complex of a finite metric
space at a single scale ε, from first principles: enumerate edges and
triangles, build boundary matrices ∂1, ∂2 over GF(2), and use
    β0 = n − rank ∂1,   β1 = (E − rank ∂1) − rank ∂2.

Purpose: an INDEPENDENT cross-check of the persistence stack. It shares no
code or algorithms with ripser, so agreement between the two is evidence of
correctness, and it verifies the theory propositions (THEORY.md) even in
environments where ripser cannot be installed. Suitable for n ≲ 60 (O(n³)
triangles); the pipeline's real engine remains ripser.

Convention matches tda/persistence.py: simplex included iff all pairwise
distances are STRICTLY below ε.
"""

from __future__ import annotations

import numpy as np


def _rank_gf2(M: np.ndarray) -> int:
    """Rank of a 0/1 matrix over GF(2) by Gaussian elimination."""
    A = (M.astype(np.uint8) & 1).copy()
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        pivot = None
        for i in range(r, rows):
            if A[i, c]:
                pivot = i
                break
        if pivot is None:
            continue
        A[[r, pivot]] = A[[pivot, r]]
        for i in range(rows):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
        if r == rows:
            break
    return r


def flag_betti_numbers(D: np.ndarray, eps: float) -> dict:
    """β0, β1 of VR_eps(D) for symmetric distance matrix D (zero diagonal)."""
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    adj = (D < eps) & ~np.eye(n, dtype=bool)

    edges = [(i, j) for i in range(n) for j in range(i + 1, n) if adj[i, j]]
    e_index = {e: k for k, e in enumerate(edges)}
    E = len(edges)

    triangles = [(i, j, k)
                 for i in range(n) for j in range(i + 1, n) if adj[i, j]
                 for k in range(j + 1, n) if adj[i, k] and adj[j, k]]

    # ∂1 : edges -> vertices
    d1 = np.zeros((n, E), dtype=np.uint8)
    for k, (i, j) in enumerate(edges):
        d1[i, k] = 1
        d1[j, k] = 1
    r1 = _rank_gf2(d1) if E else 0

    # ∂2 : triangles -> edges
    if triangles:
        d2 = np.zeros((E, len(triangles)), dtype=np.uint8)
        for t, (i, j, k) in enumerate(triangles):
            for e in ((i, j), (i, k), (j, k)):
                d2[e_index[e], t] = 1
        r2 = _rank_gf2(d2)
    else:
        r2 = 0

    return {"beta0": n - r1, "beta1": (E - r1) - r2,
            "n_edges": E, "n_triangles": len(triangles)}
