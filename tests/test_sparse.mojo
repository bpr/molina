from std.testing import (
    TestSuite,
    assert_equal,
    assert_almost_equal,
    assert_raises,
    assert_true,
)

from molina import LinalgError
from molina.sparse import CSRMatrix
from molina.utils import real_vector_from_list


def test_coo_sums_duplicates() raises:
    var A = CSRMatrix.from_coo(
        2, 3, [0, 1, 0, 0], [2, 0, 2, 0], [1.0, 2.0, 3.0, 4.0]
    )
    assert_equal(A.nnz(), 3)
    assert_equal(A[0, 2], 4.0)
    assert_equal(A[0, 0], 4.0)
    assert_equal(A[1, 0], 2.0)
    assert_equal(A[1, 1], 0.0)


def test_transpose_matmul() raises:
    var A = CSRMatrix.from_coo(2, 3, [0, 0, 1], [0, 2, 1], [1.0, 2.0, 3.0])
    var AtA = A.T() @ A
    assert_equal(AtA.nrows, 3)
    assert_equal(AtA[0, 0], 1.0)
    assert_equal(AtA[0, 2], 2.0)
    assert_equal(AtA[2, 2], 4.0)
    assert_equal(AtA[1, 1], 9.0)
    var x = real_vector_from_list([1.0, 1.0, 1.0])
    var y = A @ x
    assert_equal(y.unsafe_get(0), 3.0)
    assert_equal(y.unsafe_get(1), 3.0)


def test_add_select_bmat() raises:
    var I = CSRMatrix.identity(3)
    var S = I + I * 2.0 - I
    assert_equal(S[1, 1], 2.0)
    var sub = S.select([2, 0], [0, 2])
    assert_equal(sub[0, 1], 2.0)
    assert_equal(sub[1, 0], 2.0)
    var blocks = List[List[Optional[CSRMatrix]]]()
    blocks.append([Optional(I.copy()), Optional[CSRMatrix](None)])
    blocks.append([Optional[CSRMatrix](None), Optional(I.copy())])
    var B = CSRMatrix.bmat(blocks)
    assert_equal(B.nrows, 6)
    assert_equal(B[4, 4], 1.0)
    assert_equal(B[4, 1], 0.0)


def test_select_checks_indices() raises:
    var I = CSRMatrix.identity(3)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .index):
        _ = I.select([3], [0])
    with assert_raises(check=lambda (e: LinalgError): e.kind == .index):
        _ = I.select_rows([-1])
    with assert_raises(check=lambda (e: LinalgError): e.kind == .index):
        _ = I.select_cols([0, 5])
    with assert_raises(check=lambda (e: LinalgError): e.kind == .index):
        _ = I.select_cols([1, 1])


def test_raw_arrays_are_validated() raises:
    # an indptr that does not start at 0 once dropped entries silently
    with assert_raises(check=lambda (e: LinalgError): e.kind == .structure):
        _ = CSRMatrix(1, 3, [1, 2], [0, 1], [5.0, 7.0])
    with assert_raises(check=lambda (e: LinalgError): e.kind == .structure):
        _ = CSRMatrix(2, 3, [0, 3, 2], [2, 0], [5.0, 7.0])
    with assert_raises(check=lambda (e: LinalgError): e.kind == .shape):
        _ = CSRMatrix.bmat(List[List[Optional[CSRMatrix]]]())


def test_diagonal_constructor() raises:
    # the arrays written directly are the canonical ones from_coo builds,
    # zeros stored too
    var values: List[Float64] = [2.0, 0.0, -3.5, 1e-300]
    var D = CSRMatrix(diagonal=values.copy())
    var C = CSRMatrix.from_coo(4, 4, [0, 1, 2, 3], [0, 1, 2, 3], values)
    assert_equal(D.nrows, 4)
    assert_equal(D.ncols, 4)
    assert_equal(D.nnz(), 4)
    assert_true(D.indptr == C.indptr)
    assert_true(D.indices == C.indices)
    assert_true(D.data == values)
    assert_true(CSRMatrix.diag(values).data == values)
    var from_array = CSRMatrix.diag(real_vector_from_list(values))
    assert_true(from_array.indptr == C.indptr)
    assert_true(from_array.data == values)
    var I = CSRMatrix.identity(3)
    assert_true(I.indices == [0, 1, 2])
    assert_true(I.data == [1.0, 1.0, 1.0])
    var y = D @ real_vector_from_list([1.0, 2.0, 2.0, 1.0])
    assert_equal(y.unsafe_get(2), -7.0)
    var E = CSRMatrix(diagonal=List[Float64]())
    assert_equal(E.nrows, 0)
    assert_equal(len(E.indptr), 1)
    assert_equal(E.indptr[0], 0)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
