# Symmetric indefinite saddle-point system [[M, B^T], [B, 0]]:
# assembled with CSRMatrix.bmat, then solved directly with SparseLDLT and
# iteratively with BlockDiagonal-preconditioned MINRES.
#
# Run from the repository root:
#   mojo run -I . examples/saddle_point.mojo

from std.testing import assert_equal, assert_true

from molina import (
    BlockDiagonal,
    CSRMatrix,
    DiagonalOperator,
    SparseCholesky,
    SparseLDLT,
    minres,
    norm2,
    real_vector,
)


def staggered_divergence_2d(mx: Int, my: Int) raises -> CSRMatrix:
    """Discrete divergence B on an mx x my grid with one cell gauge-fixed.

    Edges are horizontal interior edges (between adjacent cells in x) followed
    by vertical interior edges (between adjacent cells in y). Dropping the last
    cell removes the constant pressure mode so B has full row rank.
    """
    var n_hx = (mx - 1) * my
    var n_edges = n_hx + mx * (my - 1)
    var n_cells = mx * my - 1

    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()

    # Horizontal edges between (ix, iy) and (ix + 1, iy).
    for iy in range(my):
        for ix in range(mx - 1):
            var e = iy * (mx - 1) + ix
            var c_left = iy * mx + ix
            var c_right = c_left + 1
            if c_left < n_cells:
                rows.append(c_left)
                cols.append(e)
                vals.append(1.0)
            if c_right < n_cells:
                rows.append(c_right)
                cols.append(e)
                vals.append(-1.0)

    # Vertical edges between (ix, iy) and (ix, iy + 1).
    for iy in range(my - 1):
        for ix in range(mx):
            var e = n_hx + iy * mx + ix
            var c_bot = iy * mx + ix
            var c_top = c_bot + mx
            if c_bot < n_cells:
                rows.append(c_bot)
                cols.append(e)
                vals.append(1.0)
            if c_top < n_cells:
                rows.append(c_top)
                cols.append(e)
                vals.append(-1.0)

    return CSRMatrix.from_coo(n_cells, n_edges, rows, cols, vals)


def main() raises:
    var mx = 16
    var my = 16
    var B = staggered_divergence_2d(mx, my)
    var n_flux = B.ncols
    var n_pres = B.nrows

    # Diagonal SPD flux block M (e.g. heterogeneous permeability weights).
    var m_diag = List[Float64](capacity=n_flux)
    for i in range(n_flux):
        m_diag.append(1.0 + 0.5 * Float64(i % 5))
    var M_op = DiagonalOperator(m_diag^)
    var M_csr = M_op.to_csr()

    # Assemble K = [[M, B^T], [B, 0]].
    var blocks = List[List[Optional[CSRMatrix]]]()
    blocks.append([Optional(M_csr.copy()), Optional(B.T())])
    blocks.append([Optional(B.copy()), Optional[CSRMatrix](None)])
    var K = CSRMatrix.bmat(blocks)

    var rhs = real_vector(K.nrows)
    for i in range(n_flux):
        rhs[i] = Float64((i % 11) - 5) * 0.1
    for j in range(n_pres):
        rhs[n_flux + j] = Float64((j % 7) - 3) * 0.25

    # 1. Direct solve with SparseLDLT (AMD orders the zero-diagonal pressure
    # block last so the Schur complement pivots cleanly without pivoting).
    var F = SparseLDLT(K)
    var u_direct = F.solve(rhs)
    var inertia = F.inertia()
    assert_equal(inertia.positive, n_flux)
    assert_equal(inertia.negative, n_pres)

    var res_direct = norm2(rhs - K @ u_direct) / norm2(rhs)
    assert_true(res_direct < 1e-13)
    print(
        "SparseLDLT: size =",
        K.nrows,
        "| inertia =",
        inertia,
        "| nnz(L) =",
        F.factor_nonzeros(),
        "| layout =",
        F.layout,
        "| rel_res =",
        res_direct,
    )

    # 2. Iterative solve with MINRES and an SPD BlockDiagonal preconditioner
    # diag(M^-1, (B M^-1 B^T)^-1).
    var M_inv = M_op.inverse()
    var S = B @ (M_inv @ B.T())
    var P = BlockDiagonal(M_inv^, SparseCholesky(S))

    var res = minres(K, rhs, M=P, rtol=1e-12)
    assert_true(res.converged())
    var minres_iters = res.iterations
    var minres_res = res.residual_norm
    var u_iter = res^.take_x()

    var diff = norm2(u_iter - u_direct) / norm2(u_direct)
    assert_true(diff < 1e-10)
    print(
        "MINRES (BlockDiagonal): iters =",
        minres_iters,
        "| residual =",
        minres_res,
        "| rel_diff vs LDLT =",
        diff,
    )
