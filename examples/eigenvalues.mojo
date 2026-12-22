# Sparse and dense symmetric eigenproblems:
#   1. Shift-invert Lanczos (eigsh) for the smallest and interior eigenvalues
#      of the 2D Dirichlet Laplacian, compared against the exact spectrum
#      (including repeated eigenvalues).
#   2. Small dense generalized eigenproblem with eigh_generalized.
#
# Run from the repository root:
#   mojo run -I . examples/eigenvalues.mojo

from std.math import pi, sin
from std.testing import assert_almost_equal, assert_true

from molina import (
    CSRMatrix,
    DiagonalOperator,
    eigh_generalized,
    eigsh,
)
from molina.utils import real_array_from_rows


def dirichlet_laplacian_2d(m: Int) raises -> CSRMatrix:
    """2D 5-point Dirichlet Laplacian on an m x m interior grid (unscaled)."""
    var n = m * m
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    for iy in range(m):
        for ix in range(m):
            var i = iy * m + ix
            rows.append(i)
            cols.append(i)
            vals.append(4.0)
            if ix > 0:
                rows.append(i)
                cols.append(i - 1)
                vals.append(-1.0)
            if ix + 1 < m:
                rows.append(i)
                cols.append(i + 1)
                vals.append(-1.0)
            if iy > 0:
                rows.append(i)
                cols.append(i - m)
                vals.append(-1.0)
            if iy + 1 < m:
                rows.append(i)
                cols.append(i + m)
                vals.append(-1.0)
    return CSRMatrix.from_coo(n, n, rows, cols, vals)


def exact_2d_eigenvalues(m: Int) -> List[Float64]:
    """Exact eigenvalues of the m x m 5-point Dirichlet Laplacian, sorted."""
    var h = 1.0 / Float64(m + 1)
    var inv_h2 = 1.0 / (h * h)
    var vals = List[Float64](capacity=m * m)
    for p in range(1, m + 1):
        var sp = sin(0.5 * pi * Float64(p) * h)
        for q in range(1, m + 1):
            var sq = sin(0.5 * pi * Float64(q) * h)
            vals.append(4.0 * (sp * sp + sq * sq) * inv_h2)
    sort(vals)
    return vals^


def main() raises:
    var m = 20
    var n = m * m
    var h = 1.0 / Float64(m + 1)
    var K = dirichlet_laplacian_2d(m)
    # Solve K x = lambda * (h^2 I) x so eigenvalues approximate -Delta on (0,1)^2.
    var M = DiagonalOperator(List[Float64](length=n, fill=h * h))
    var exact = exact_2d_eigenvalues(m)

    # 1. Smallest 6 eigenvalues (note that eigenvalues 1 & 2 and 4 & 5 are
    # exact double eigenvalues; eigsh finds every copy).
    var nev = 6
    var eig = eigsh(K, M, nev, sigma=0.0)
    var eta = eig.residuals(K, M)

    print("6 smallest eigenvalues of 2D Dirichlet Laplacian (20x20 grid):")
    for i in range(nev):
        var got = eig.values[i]
        var want = exact[i]
        assert_almost_equal(got, want, atol=1e-9 * (1.0 + want), rtol=0)
        assert_true(eta[i] < 1e-13)
        print(
            "  mode",
            i,
            ": computed =",
            got,
            "| exact =",
            want,
            "| backward_err =",
            eta[i],
        )

    # 2. Interior eigenvalues nearest sigma = 200.0.
    var sigma = 200.0
    var mid = eigsh(K, M, 4, sigma=sigma)
    var mid_eta = mid.residuals(K, M)
    print("\n4 eigenvalues nearest sigma =", sigma, ":")
    for i in range(4):
        assert_true(mid_eta[i] < 1e-13)
        print("  lambda =", mid.values[i], "| backward_err =", mid_eta[i])

    # 3. Small dense generalized eigenproblem K_d x = lambda M_d x.
    var K_d = real_array_from_rows(
        [[6.0, -2.0, 0.0], [-2.0, 5.0, -1.0], [0.0, -1.0, 4.0]]
    )
    var M_d = DiagonalOperator([2.0, 1.0, 2.0])
    var dense_eig = eigh_generalized(K_d, M_d)
    var dense_eta = dense_eig.residuals(K_d, M_d)
    print("\nDense eigh_generalized (3x3):")
    for i in range(3):
        assert_true(dense_eta[i] < 1e-14)
        print(
            "  lambda =",
            dense_eig.values[i],
            "| backward_err =",
            dense_eta[i],
        )
