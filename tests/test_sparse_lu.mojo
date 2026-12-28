from std.testing import (
    TestSuite,
    assert_equal,
    assert_raises,
    assert_true,
)

from molina import LinalgError
from molina.linalg import DirectMethod, spsolve
from molina.real_array import RealArray
from molina.sparse import CSRMatrix
from molina.sparse_ldlt import FillOrdering, SparseLDLT
from molina.sparse_lu import SparseLU
from molina.utils import (
    fget,
    fset,
    norm2,
    probe_vector,
    real_array,
    real_vector,
)

from fixtures import matrix, uniform


def _convection_diffusion(m: Int, c: Float64) raises -> CSRMatrix:
    """The five-point Laplacian on an `m x m` grid plus a centered
    convection `c` along both axes: `4` on the diagonal, `-1 - c` to the
    left and below, `-1 + c` to the right and above. Not symmetric for
    `c != 0`; column diagonally dominant for `|c| <= 1`."""
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    for i in range(m):
        for j in range(m):
            var k = i * m + j
            rows.append(k)
            cols.append(k)
            vals.append(4.0)
            if j > 0:
                rows.append(k)
                cols.append(k - 1)
                vals.append(-1.0 - c)
            if j + 1 < m:
                rows.append(k)
                cols.append(k + 1)
                vals.append(-1.0 + c)
            if i > 0:
                rows.append(k)
                cols.append(k - m)
                vals.append(-1.0 - c)
            if i + 1 < m:
                rows.append(k)
                cols.append(k + m)
                vals.append(-1.0 + c)
    return CSRMatrix.from_coo(m * m, m * m, rows, cols, vals)


def _rows_reversed(A: CSRMatrix) raises -> CSRMatrix:
    """`A` with its rows in reverse order: mostly zero diagonal."""
    var n = A.nrows
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    for i in range(n):
        for t in range(A.indptr[i], A.indptr[i + 1]):
            rows.append(n - 1 - i)
            cols.append(A.indices[t])
            vals.append(A.data[t])
    return CSRMatrix.from_coo(n, A.ncols, rows, cols, vals)


def _from_rows(n: Int, entries: List[Float64]) raises LinalgError -> CSRMatrix:
    """A dense `n x n` matrix given row by row, its zeros not stored."""
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    for i in range(n):
        for j in range(n):
            if entries[i * n + j] != 0:
                rows.append(i)
                cols.append(j)
                vals.append(entries[i * n + j])
    return CSRMatrix.from_coo(n, n, rows, cols, vals)


def _residual(A: CSRMatrix, x: RealArray, b: RealArray) raises -> Float64:
    var r = A @ x
    for i in range(b.size):
        r.unsafe_set(i, r.unsafe_get(i) - b.unsafe_get(i))
    return norm2(r) / norm2(b)


def _max_diff(x: RealArray, y: RealArray) -> Float64:
    var m: Float64 = 0
    for i in range(x.size):
        m = max(m, abs(x.unsafe_get(i) - y.unsafe_get(i)))
    return m


def _check_solves(F: SparseLU, A: CSRMatrix, tol: Float64) raises:
    """`F` solves `A x = b` for a known `x`, to `tol` in the max norm."""
    var n = A.nrows
    var x = uniform(n, 0, 7)
    var b = A @ x
    var y = F.solve(b)
    var err = _max_diff(x, y)
    assert_true(err < tol, String("error ", err, " >= ", tol))
    # a backward error of a few ulps; within one after refinement (the
    # largest seen without it: 1.1e-15, natural order, threshold 0.1)
    var res = _residual(A, y, b)
    var res_tol = 1e-15 if F.refinement_steps > 0 else 4e-15
    assert_true(res < res_tol, String("residual ", res, " >= ", res_tol))


def test_lu_solves_non_symmetric_systems() raises:
    # every ordering and pivot rule, on a convection-dominated operator
    # (c = 3: not diagonally dominant, so pivoting happens)
    for c in [0.5, 3.0]:
        var A = _convection_diffusion(20, c)
        for ordering in [FillOrdering.amd, FillOrdering.natural]:
            for threshold in [0.1, 1.0]:
                for steps in [0, 1]:
                    var F = SparseLU(
                        A,
                        ordering=ordering,
                        pivot_threshold=threshold,
                        refinement_steps=steps,
                    )
                    _check_solves(F, A, 1e-12)
                    assert_true(F.factor_nonzeros() >= 2 * A.nrows)


def test_lu_pivots_rows() raises:
    # a zero diagonal everywhere but the middle: the factorization must
    # swap rows; the reversed rows of a convection-diffusion operator
    var R = _rows_reversed(_convection_diffusion(15, 0.5))
    for threshold in [0.1, 1.0]:
        var F = SparseLU(R, pivot_threshold=threshold)
        _check_solves(F, R, 1e-12)
        var swapped = False
        for k in range(R.nrows):
            if F.row_perm[k] != F.perm[k]:
                swapped = True
        assert_true(swapped)
    # a permutation matrix
    var P = _from_rows(2, [0.0, 1.0, 1.0, 0.0])
    var x = SparseLU(P).solve(probe_vector(2, 1))
    var b = probe_vector(2, 1)
    assert_equal(x.unsafe_get(0), b.unsafe_get(1))
    assert_equal(x.unsafe_get(1), b.unsafe_get(0))
    # a tiny diagonal: threshold 1 swaps it away (stable without
    # refinement); threshold 0.1 keeps it only while it is large enough
    var T = _from_rows(2, [1e-20, 1.0, 1.0, 1.0])
    var F1 = SparseLU(
        T,
        ordering=FillOrdering.natural,
        pivot_threshold=1.0,
        refinement_steps=0,
    )
    assert_equal(F1.row_perm[0], 1)
    var F2 = SparseLU(
        T,
        ordering=FillOrdering.natural,
        pivot_threshold=0.1,
        refinement_steps=0,
    )
    assert_equal(F2.row_perm[0], 1)
    var y = F1.solve(_vector([1.0, 2.0]))
    # x = (1 / (1 - 1e-20), 1 - 1e-20 / (1 - 1e-20)) = (1, 1) to rounding
    assert_equal(y.unsafe_get(0), 1.0)
    assert_equal(y.unsafe_get(1), 1.0)


def _vector(values: List[Float64]) raises LinalgError -> RealArray:
    var v = real_vector(len(values))
    for i in range(len(values)):
        v.unsafe_set(i, values[i])
    return v^


def test_diagonally_dominant_needs_no_pivoting() raises:
    # column diagonally dominant stays so under elimination, so the
    # diagonal is always the largest: P = Q, and L U has the fill of
    # the symmetric pattern's Cholesky factor, twice
    var A = _convection_diffusion(12, 0.5)
    var F = SparseLU(A, pivot_threshold=1.0)
    for k in range(A.nrows):
        assert_equal(F.row_perm[k], F.perm[k])
    var S = _convection_diffusion(12, 0.0)
    var C = SparseLDLT(S, perm=F.perm.copy())
    assert_equal(F.factor_nonzeros(), 2 * C.factor_nonzeros())


def test_lu_agrees_with_dense_and_ldlt() raises:
    # a random sparse matrix (nonsingular: a dominant random diagonal of
    # either sign) against the dense pivoted LU; an SPD matrix against
    # the Cholesky factorization
    var n = 40
    var u = uniform(n * n, 0, 3)
    var rows = List[Int]()
    var cols = List[Int]()
    var vals = List[Float64]()
    for i in range(n):
        for j in range(n):
            var r = u.unsafe_get(i * n + j)
            if i == j:
                rows.append(i)
                cols.append(j)
                vals.append(3.0 + r if i % 2 == 0 else -3.0 - r)
            elif r < 0.1:
                rows.append(i)
                cols.append(j)
                vals.append(r * 10.0 - 0.5)
    var A = CSRMatrix.from_coo(n, n, rows, cols, vals)
    var b = probe_vector(n, 5)
    var x_dense = spsolve(A, b)
    var x_lu = spsolve(A, b, method=DirectMethod.sparse_lu)
    assert_true(_max_diff(x_dense, x_lu) < 1e-14)
    var K = matrix("hodge0_8x8")
    var bk = probe_vector(K.nrows, 2)
    var xk = SparseLDLT(K).solve(bk)
    var yk = SparseLU(K).solve(bk)
    assert_true(_max_diff(xk, yk) < 1e-12 * norm2(xk))


def test_multiple_right_hand_sides() raises:
    # column c of X is the single solve of column c, bit for bit
    var A = _convection_diffusion(10, 2.0)
    var n = A.nrows
    var F = SparseLU(A)
    for m in [1, 3]:
        var B = real_array(n, m)
        for c in range(m):
            var b = probe_vector(n, UInt64(c + 1))
            for i in range(n):
                fset(B, i, c, b.unsafe_get(i))
        var X = F.solve(B)
        assert_equal(X.rows(), n)
        assert_equal(X.cols(), m)
        for c in range(m):
            var x = F.solve(probe_vector(n, UInt64(c + 1)))
            for i in range(n):
                assert_equal(fget(X, i, c), x.unsafe_get(i))


def test_errors() raises:
    with assert_raises(check=lambda (e: LinalgError): e.kind == .shape):
        _ = SparseLU(CSRMatrix(2, 3))
    # structurally singular: column 1 is empty
    var S = _from_rows(2, [1.0, 0.0, 1.0, 0.0])
    with assert_raises(check=lambda (e: LinalgError): e.kind == .singular):
        _ = SparseLU(S)
    # numerically singular: equal columns
    var N = _from_rows(2, [1.0, 1.0, 2.0, 2.0])
    with assert_raises(check=lambda (e: LinalgError): e.kind == .singular):
        _ = SparseLU(N)
    var I2 = CSRMatrix.identity(2)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .value):
        _ = SparseLU(I2, pivot_threshold=0.0)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .value):
        _ = SparseLU(I2, pivot_threshold=1.5)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .value):
        _ = SparseLU(I2, refinement_steps=-1)
    var bad: List[Int] = [0, 0]
    with assert_raises(check=lambda (e: LinalgError): e.kind == .structure):
        _ = SparseLU(I2, perm=bad^)
    var F = SparseLU(I2)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .shape):
        _ = F.solve(real_vector(3))
    var y = real_vector(2)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .shape):
        F.apply_into(real_vector(3), y)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .shape):
        _ = F.solve(real_array(3, 2))
    var E = SparseLU(CSRMatrix(0, 0))
    assert_equal(E.solve(real_vector(0)).size, 0)
    assert_equal(E.solve(real_array(0, 3)).size, 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
