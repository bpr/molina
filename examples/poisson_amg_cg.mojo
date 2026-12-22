# 2D Poisson equation: Jacobi-CG vs. smoothed-aggregation AMG-CG, plus a
# singular Neumann Laplacian solved with NullSpace.constants.
#
# Run from the repository root:
#   mojo run -I . examples/poisson_amg_cg.mojo

from std.math import pi, sin
from std.testing import assert_true

from molina import (
    CSRMatrix,
    NullSpace,
    RealArray,
    Relaxation,
    SmoothedAggregation,
    cg,
    dot,
    jacobi,
    norm2,
    real_vector,
)


def dirichlet_poisson_2d(m: Int) raises -> CSRMatrix:
    """5-point finite-difference Laplacian on an m x m interior grid."""
    var n = m * m
    var h = 1.0 / Float64(m + 1)
    var inv_h2 = 1.0 / (h * h)
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()

    for iy in range(m):
        for ix in range(m):
            var idx = iy * m + ix
            rows.append(idx)
            cols.append(idx)
            vals.append(4.0 * inv_h2)
            if ix > 0:
                rows.append(idx)
                cols.append(idx - 1)
                vals.append(-inv_h2)
            if ix + 1 < m:
                rows.append(idx)
                cols.append(idx + 1)
                vals.append(-inv_h2)
            if iy > 0:
                rows.append(idx)
                cols.append(idx - m)
                vals.append(-inv_h2)
            if iy + 1 < m:
                rows.append(idx)
                cols.append(idx + m)
                vals.append(-inv_h2)

    return CSRMatrix.from_coo(n, n, rows, cols, vals)


def neumann_laplacian_2d(m: Int) raises -> CSRMatrix:
    """Graph Laplacian on an m x m grid (singular, constant nullspace)."""
    var n = m * m
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()

    for iy in range(m):
        for ix in range(m):
            var idx = iy * m + ix
            var deg = 0.0
            if ix > 0:
                rows.append(idx)
                cols.append(idx - 1)
                vals.append(-1.0)
                deg += 1.0
            if ix + 1 < m:
                rows.append(idx)
                cols.append(idx + 1)
                vals.append(-1.0)
                deg += 1.0
            if iy > 0:
                rows.append(idx)
                cols.append(idx - m)
                vals.append(-1.0)
                deg += 1.0
            if iy + 1 < m:
                rows.append(idx)
                cols.append(idx + m)
                vals.append(-1.0)
                deg += 1.0
            rows.append(idx)
            cols.append(idx)
            vals.append(deg)

    return CSRMatrix.from_coo(n, n, rows, cols, vals)


def main() raises:
    print("2D Dirichlet Poisson: Jacobi-CG vs. AMG-CG (rtol = 1e-10)")
    for m in [16, 32, 64]:
        var A = dirichlet_poisson_2d(m)
        var n = A.nrows
        var h = 1.0 / Float64(m + 1)
        var b = real_vector(n)
        for iy in range(m):
            var y = Float64(iy + 1) * h
            for ix in range(m):
                var x = Float64(ix + 1) * h
                # Non-eigenfunction RHS so Jacobi-CG must resolve all modes.
                b[iy * m + ix] = 1.0 + 3.0 * x * y + sin(2.0 * pi * x)

        var res_jac = cg(A, b, M=jacobi(A), rtol=1e-10)
        assert_true(res_jac.converged())

        var amg = SmoothedAggregation(
            A, relaxation=Relaxation.chebyshev, coarse_size=64
        )
        var res_amg = cg(A, b, M=amg, rtol=1e-10)
        assert_true(res_amg.converged())
        var amg_iters = res_amg.iterations
        var x = res_amg^.take_x()
        var rel_res = norm2(b - A @ x) / norm2(b)
        assert_true(rel_res < 1e-9)

        print(
            "  grid",
            m,
            "x",
            m,
            "(n =",
            n,
            "): Jacobi iters =",
            res_jac.iterations,
            "| AMG iters =",
            amg_iters,
            "| levels =",
            amg.num_levels(),
            "| complexity =",
            amg.operator_complexity(),
        )

    print("\n2D Neumann Laplacian (singular) with NullSpace.constants:")
    var m = 24
    var L = neumann_laplacian_2d(m)
    var n = L.nrows
    var b = real_vector(n)
    for i in range(n):
        b[i] = Float64((i % 7) - 3)

    var ns = NullSpace.constants(n)
    var amg = SmoothedAggregation(L, coarse_size=64)
    var res = cg(L, b, M=amg, nullspace=ns, rtol=1e-10)
    assert_true(res.converged())
    var neumann_iters = res.iterations
    var u = res^.take_x()

    # Check orthogonality to constants and residual against projected RHS.
    var mean = dot(u, RealArray.ones(n)) / Float64(n)
    var b_proj = b.copy()
    ns.remove_from(b_proj)
    var rel_res = norm2(b_proj - L @ u) / norm2(b_proj)
    assert_true(abs(mean) < 1e-12)
    assert_true(rel_res < 1e-9)
    print(
        "  n =",
        n,
        "| AMG-CG iters =",
        neumann_iters,
        "| mean(u) =",
        mean,
        "| rel_res =",
        rel_res,
    )
