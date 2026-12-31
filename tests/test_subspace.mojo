from std.testing import (
    TestSuite,
    assert_almost_equal,
    assert_equal,
    assert_raises,
    assert_true,
)

from molina import LinalgError
from molina.amg import Relaxation, SmoothedAggregation
from molina.linalg import cg, jacobi
from molina.sparse import CSRMatrix
from molina.subspace import Subspace, SubspaceCorrection
from molina.utils import dot, norm2, probe_vector, real_vector

from fixtures import matrix


struct _CurlCurl(Movable):
    """`mass + curl^T curl` on the interior edges of a 10 x 10 grid, and the
    gradients of the interior vertices' hat functions."""

    var A: CSRMatrix
    var mass: CSRMatrix
    var gradient: CSRMatrix

    def __init__(out self, alpha: Float64) raises:
        self.mass = matrix("mass1_dirichlet_10x10") * alpha
        self.A = self.mass + matrix("curlcurl_dirichlet_10x10")
        self.gradient = matrix("gradient_dirichlet_10x10")


def test_gradients_correct_what_smoothing_leaves() raises:
    # Hiptmair's smoother with the gradients solved for: far fewer steps
    # than Jacobi, and almost none more when the mass term is small
    for alpha in [1.0, 1e-3]:
        var p = _CurlCurl(alpha)
        var b = probe_vector(p.A.nrows, 1)
        var plain = cg(p.A, b, M=jacobi(p.A), rtol=1e-8)
        for relaxation in [Relaxation.chebyshev, Relaxation.gauss_seidel]:
            var spaces = List[Subspace]()
            spaces.append(Subspace(p.gradient, p.mass, relaxation=relaxation))
            var M = SubspaceCorrection(p.A, spaces^, relaxation=relaxation)
            var res = cg(p.A, b, M=M, rtol=1e-8)
            assert_true(res.converged())
            assert_true(
                res.iterations * 4 < plain.iterations,
                String(t"{alpha}: {res.iterations} {plain.iterations}"),
            )


def test_symmetric_positive_definite() raises:
    # whatever the order, the solvers and the smoother; a smoothing solver in
    # the last place is applied twice
    var p = _CurlCurl(0.5)
    var n = p.A.nrows
    var identity = CSRMatrix.identity(n)
    var x = probe_vector(n, 1)
    var y = probe_vector(n, 2)
    for relaxation in [Relaxation.chebyshev, Relaxation.gauss_seidel]:
        for case_ in range(4):
            var spaces = List[Subspace]()
            if case_ >= 1:
                spaces.append(Subspace(p.gradient, p.A, relaxation=relaxation))
            if case_ >= 2:
                spaces.append(
                    Subspace(
                        p.gradient,
                        p.mass,
                        solver=.smoother,
                        relaxation=relaxation,
                    )
                )
            if case_ == 3:
                spaces.append(Subspace(identity, p.A, relaxation=relaxation))
            var M = SubspaceCorrection(p.A, spaces^, relaxation=relaxation)
            var Mx = real_vector(n)
            var My = real_vector(n)
            M.apply_into(x, Mx)
            M.apply_into(y, My)
            var a = dot(y, Mx)
            var scale = norm2(y) * norm2(Mx)
            assert_almost_equal(a, dot(x, My), atol=1e-13 * scale, rtol=0)
            assert_true(dot(x, Mx) > 0)
            assert_true(dot(y, My) > 0)


def test_whole_space_is_exact() raises:
    # a subspace that is everything, small enough to be factored
    var p = _CurlCurl(1.0)
    var spaces = List[Subspace]()
    spaces.append(Subspace(CSRMatrix.identity(p.A.nrows), p.A))
    var M = SubspaceCorrection(p.A, spaces^)
    var res = cg(p.A, probe_vector(p.A.nrows, 5), M=M, rtol=1e-10)
    assert_equal(res.iterations, 1)


def test_columns_without_energy_are_dropped() raises:
    # A = diag(1, 1, 0-energy direction): the graph Laplacian of an edge, and
    # a loose vertex with a mass
    var A = CSRMatrix.from_coo(
        3, 3, [0, 0, 1, 1, 2], [0, 1, 0, 1, 2], [1.0, -1.0, -1.0, 1.0, 2.0]
    )
    # columns: e0; the kernel (1, 1, 0) / 3; zero; e2
    var third = 1.0 / 3.0
    var P = CSRMatrix.from_coo(
        3, 4, [0, 0, 1, 2], [0, 1, 1, 3], [1.0, third, third, 1.0]
    )
    var S = Subspace(P, A)
    assert_equal(S.size(), 2)
    assert_equal(S.P.ncols, 2)
    assert_equal(S.R.nrows, 2)
    assert_equal(S.A[0, 0], 1.0)
    assert_equal(S.A[1, 1], 2.0)
    # none left: the correction leaves the subspace out
    var nothing = Subspace(P, CSRMatrix(3, 3))
    assert_equal(nothing.size(), 0)
    var spaces = List[Subspace]()
    spaces.append(nothing^)
    spaces.append(S^)
    var M = SubspaceCorrection(A, spaces^)
    assert_equal(len(M.subspaces), 1)
    assert_equal(M.num_rows(), 3)
    assert_equal(M.num_cols(), 3)


def _neumann_laplacian(m: Int) raises -> CSRMatrix:
    """The Laplacian of an `m x m` grid graph with uneven weights."""
    var r = List[Int]()
    var c = List[Int]()
    var v = List[Float64]()
    for i in range(m):
        for j in range(m):
            var a = i * m + j
            for b in [a + 1 if j + 1 < m else -1, a + m if i + 1 < m else -1]:
                if b < 0:
                    continue
                var w = 1.0 + Float64((a * 7 + b * 13) % 11) / 7.0
                r.extend([a, b, a, b])
                c.extend([a, b, b, a])
                v.extend([w, w, -w, -w])
    return CSRMatrix.from_coo(m * m, m * m, r, c, v)


def test_multigrid_of_a_singular_matrix() raises:
    # the last pivot is a rounding error of either sign, which the coarse
    # solve must not divide the constants by
    for m in range(5, 40, 2):
        var K = _neumann_laplacian(m)
        var n = K.nrows
        var one = real_vector(n)
        for i in range(n):
            one.unsafe_set(i, 1)
        var amg = SmoothedAggregation(K, coarse_size=200)
        var z = real_vector(n)
        amg.apply_into(one, z)
        # by less than 1e14, with the zero pivot regularized to 1e-10 of the
        # largest entry; unnoticed, it gives 1e16 or more
        assert_true(
            norm2(z) * K.max_abs() < 1e14 * norm2(one),
            String(t"{m}: {norm2(z) * K.max_abs() / norm2(one)}"),
        )
        # so CG converges without being told of the kernel
        var res = cg(K, K @ probe_vector(n, 3), M=amg, rtol=1e-8)
        assert_true(res.converged(), String(m))


def test_errors() raises:
    var A = matrix("mass1_dirichlet_10x10")
    var G = matrix("gradient_dirichlet_10x10")
    with assert_raises(check=lambda (e: LinalgError): e.kind == .shape):
        _ = Subspace(G.transpose(), A)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .shape):
        _ = Subspace(G, G)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .value):
        _ = Subspace(G, A, degree=0)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .not_definite):
        _ = Subspace(G, A * -1.0)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .not_definite):
        _ = Subspace(G, A * -1.0, solver=.smoother)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .shape):
        _ = SubspaceCorrection(G, List[Subspace]())
    with assert_raises(check=lambda (e: LinalgError): e.kind == .value):
        _ = SubspaceCorrection(A, List[Subspace](), degree=0)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .not_definite):
        _ = SubspaceCorrection(A * -1.0, List[Subspace]())
    var other = CSRMatrix.identity(3)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .shape):
        var spaces = List[Subspace]()
        spaces.append(Subspace(other, other))
        _ = SubspaceCorrection(A, spaces^)
    var M = SubspaceCorrection(A, List[Subspace]())
    var y = real_vector(2)
    with assert_raises(check=lambda (e: LinalgError): e.kind == .shape):
        M.apply_into(real_vector(2), y)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
