# Sparse direct solvers:
#   1. AMD fill estimation (cholesky_nonzeros) and batched multi-RHS
#      SparseCholesky.solve(B).
#   2. Non-symmetric 2D convection-diffusion solved with SparseLU and spsolve.
#
# Run from the repository root:
#   mojo run -I . examples/sparse_direct.mojo

from std.testing import assert_true

from molina import (
    CSRMatrix,
    DirectMethod,
    RealArray,
    SparseCholesky,
    SparseLU,
    amd_ordering,
    cholesky_nonzeros,
    norm2,
    real_vector,
    spsolve,
)


def spd_grid_2d(m: Int) raises -> CSRMatrix:
    """2D 5-point Dirichlet Laplacian on an m x m grid."""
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


def convection_diffusion_2d(
    m: Int, nu: Float64, cx: Float64, cy: Float64
) raises -> CSRMatrix:
    """Non-symmetric -nu * Delta u + (cx, cy) . grad u with upwind advection."""
    var n = m * m
    var h = 1.0 / Float64(m + 1)
    var d = nu / (h * h)
    var ax = cx / h
    var ay = cy / h

    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    for iy in range(m):
        for ix in range(m):
            var i = iy * m + ix
            var diag = 4.0 * d + abs(ax) + abs(ay)
            rows.append(i)
            cols.append(i)
            vals.append(diag)
            if ix > 0:
                rows.append(i)
                cols.append(i - 1)
                vals.append(-d - (ax if ax > 0.0 else 0.0))
            if ix + 1 < m:
                rows.append(i)
                cols.append(i + 1)
                vals.append(-d + (ax if ax < 0.0 else 0.0))
            if iy > 0:
                rows.append(i)
                cols.append(i - m)
                vals.append(-d - (ay if ay > 0.0 else 0.0))
            if iy + 1 < m:
                rows.append(i)
                cols.append(i + m)
                vals.append(-d + (ay if ay < 0.0 else 0.0))
    return CSRMatrix.from_coo(n, n, rows, cols, vals)


def main() raises:
    # 1. Estimate fill before factoring, then solve 8 right-hand sides at once.
    var m = 40
    var A = spd_grid_2d(m)
    var n = A.nrows
    var perm = amd_ordering(A)
    var predicted_nnz = cholesky_nonzeros(A, perm)
    var fill_ratio = Float64(predicted_nnz) / Float64(A.nnz())
    print(
        "SparseCholesky on",
        m,
        "x",
        m,
        "grid: nnz(A) =",
        A.nnz(),
        "| predicted nnz(L) =",
        predicted_nnz,
        "| fill ratio =",
        fill_ratio,
    )

    var F = SparseCholesky(A, perm=perm^)
    var nrhs = 8
    var B = RealArray.zeros(n, nrhs)
    for i in range(n):
        for c in range(nrhs):
            B[i, c] = Float64(((i + 3 * c) % 13) - 6)

    var X = F.solve(B)
    var worst_rel = 0.0
    for c in range(nrhs):
        var bc = real_vector(n)
        var xc = real_vector(n)
        for i in range(n):
            bc[i] = B[i, c]
            xc[i] = X[i, c]
        var rel = norm2(bc - A @ xc) / norm2(bc)
        if rel > worst_rel:
            worst_rel = rel
    assert_true(worst_rel < 1e-13)
    print(
        "  solved",
        nrhs,
        "RHS at once | layout =",
        F.factor.layout,
        "| worst rel_res =",
        worst_rel,
    )

    # 2. Non-symmetric convection-diffusion with SparseLU and spsolve.
    var C = convection_diffusion_2d(32, nu=0.05, cx=2.0, cy=-1.5)
    var b = real_vector(C.nrows)
    for i in range(C.nrows):
        b[i] = 1.0 + 0.1 * Float64(i % 7)

    var lu = SparseLU(C)
    var x_lu = lu.solve(b)
    var rel_lu = norm2(b - C @ x_lu) / norm2(b)
    assert_true(rel_lu < 1e-13)

    var x_sp = spsolve(C, b, method=DirectMethod.sparse_lu)
    var rel_diff = norm2(x_lu - x_sp) / norm2(x_lu)
    assert_true(rel_diff < 1e-14)
    print(
        "\nSparseLU convection-diffusion (n =",
        C.nrows,
        "): nnz(L+U) =",
        lu.factor_nonzeros(),
        "| rel_res =",
        rel_lu,
    )
