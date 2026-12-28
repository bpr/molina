# Matrix-free LinearOperator, sparse least squares (lsqr), and rank-deficient
# dense least squares (CompleteOrthogonalDecomposition / lstsq).
#
# Run from the repository root:
#   mojo run -I . examples/least_squares_and_operators.mojo

from std.testing import assert_almost_equal, assert_equal, assert_true

from molina import (
    CSRMatrix,
    CompleteOrthogonalDecomposition,
    LinalgError,
    LinearOperator,
    RealArray,
    cg,
    dot,
    eigenvalue_range,
    lsqr,
    lstsq,
    norm2,
    real_vector,
    real_vector_from_list,
)
from molina.utils import real_array_from_rows


struct Laplacian2DOp(LinearOperator, Movable):
    """Matrix-free 5-point Dirichlet Laplacian on an m x m interior grid."""

    var m: Int

    def __init__(out self, m: Int):
        self.m = m

    def num_rows(self) -> Int:
        return self.m * self.m

    def num_cols(self) -> Int:
        return self.m * self.m

    def apply_into(self, x: RealArray, mut y: RealArray) raises LinalgError:
        var m = self.m
        var n = m * m
        if x.size != n or y.size != n:
            raise LinalgError(
                .shape, "vector length does not match operator size"
            )
        for iy in range(m):
            for ix in range(m):
                var i = iy * m + ix
                # SAFETY: 0 <= i < m * m == x.size == y.size; neighbor indices
                # are guarded by the boundary checks.
                var acc = 4.0 * x.unsafe_get(i)
                if ix > 0:
                    acc -= x.unsafe_get(i - 1)
                if ix + 1 < m:
                    acc -= x.unsafe_get(i + 1)
                if iy > 0:
                    acc -= x.unsafe_get(i - m)
                if iy + 1 < m:
                    acc -= x.unsafe_get(i + m)
                y.unsafe_set(i, acc)


def main() raises:
    # 1. Matrix-free CG and spectrum estimate with eigenvalue_range.
    var op = Laplacian2DOp(24)
    var n = op.num_rows()
    var b = RealArray.ones(n)
    var lam = eigenvalue_range(op, steps=15)
    var res_cg = cg(op, b, rtol=1e-10)
    assert_true(res_cg.converged())
    var cg_iters = res_cg.iterations
    var x_cg = res_cg^.take_x()
    var ax = real_vector(n)
    op.apply_into(x_cg, ax)
    var rel_cg = norm2(b - ax) / norm2(b)
    assert_true(rel_cg < 1e-9)
    print(
        "Matrix-free 2D Laplacian (n =",
        n,
        "): eigenvalue_range ~ [",
        lam.lowest,
        ",",
        lam.highest,
        "] | CG iters =",
        cg_iters,
        "| rel_res =",
        rel_cg,
    )

    # 2. Overdetermined sparse least squares with lsqr.
    var m_ls = 120
    var n_ls = 15
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    for i in range(m_ls):
        var c0 = i % n_ls
        var c1 = (i * 3 + 1) % n_ls
        rows.append(i)
        cols.append(c0)
        vals.append(2.0 + 0.1 * Float64(i % 5))
        if c1 != c0:
            rows.append(i)
            cols.append(c1)
            vals.append(-0.5)
    var A_ls = CSRMatrix.from_coo(m_ls, n_ls, rows, cols, vals)
    var b_ls = real_vector(m_ls)
    for i in range(m_ls):
        b_ls[i] = Float64((i % 9) - 4) * 0.5

    var res_ls = lsqr(A_ls, b_ls, atol=1e-11, btol=1e-11)
    assert_true(res_ls.converged())
    var ls_iters = res_ls.iterations
    var x_ls = res_ls^.take_x()
    var r_ls = b_ls - A_ls @ x_ls
    var normal_res = norm2(A_ls.T() @ r_ls)
    assert_true(normal_res < 1e-9 * norm2(b_ls))
    print(
        "\nSparse LSQR (",
        m_ls,
        "x",
        n_ls,
        "): iters =",
        ls_iters,
        "| ||r|| =",
        norm2(r_ls),
        "| ||A^T r|| =",
        normal_res,
    )

    # 3. Rank-deficient dense least squares: column 2 = column 0 + column 1,
    # so the kernel is span([1, 1, -1]).
    var A_d = real_array_from_rows(
        [
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 2.0],
            [2.0, -1.0, 1.0],
        ]
    )
    var b_d = real_vector_from_list([1.0, 2.0, 3.5, 0.5])

    var cod = CompleteOrthogonalDecomposition(A_d)
    assert_equal(cod.rank, 2)
    var x_cod = cod.solve(b_d)
    var x_lstsq = lstsq(A_d, b_d)

    # Minimum-norm solution must be orthogonal to ker(A) = span([1, 1, -1]).
    var ker = real_vector_from_list([1.0, 1.0, -1.0])
    assert_almost_equal(dot(x_cod, ker), 0.0, atol=1e-13, rtol=0)
    assert_true(norm2(x_cod - x_lstsq) < 1e-14)
    print(
        "\nRank-deficient dense lstsq (4 x 3): rank =",
        cod.rank,
        "| x =",
        x_cod,
        "| x . ker =",
        dot(x_cod, ker),
    )
