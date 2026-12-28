# ===----------------------------------------------------------------------=== #
# molina: linear algebra in Mojo (sparse and dense matrices, direct and
# iterative solvers, eigensolvers, multigrid), split from MojoDEC.
# ===----------------------------------------------------------------------=== #
"""
Small dense linear algebra (`molina.dense`).
============================================
LU factorization with row partial pivoting on `RealArray`s; Cholesky;
symmetric eigenproblems; and minimum-norm least squares through a
complete orthogonal decomposition (`CompleteOrthogonalDecomposition`,
`lstsq`).

The LU exchanges rows during elimination, as LAPACK's `getrf` does: the
saddle-point systems DEC builds need it (the circumcenter system has a zero
diagonal block, and a vertex at the origin gives a zero first pivot).
"""

from std.math import sqrt

from molina.errors import LinalgError
from molina.operator import Identity, LinearOperator
from molina.utils import (
    RealArray,
    dot,
    norm2,
    probe_vector,
    real_array,
    real_vector,
)


comptime _w = 8
"""SIMD width of the inner loops: 8 doubles."""


struct LUFactors(Movable):
    """The factors `P A = L U` packed in one array, with the row permutation."""

    var lu: RealArray
    """`L` (unit diagonal, strictly below) and `U` (on and above) packed."""
    var perm: List[Int]
    """Row `i` of `P A` is row `perm[i]` of `A`."""
    var sign: Float64
    """Sign of the permutation (+1 or -1)."""

    def __init__(
        out self, var lu: RealArray, var perm: List[Int], sign: Float64
    ):
        """Wrap packed factors and their permutation.

        Args:
            lu: `L` and `U` packed in one `n x n` array.
            perm: The row permutation.
            sign: The permutation's sign.
        """
        self.lu = lu^
        self.perm = perm^
        self.sign = sign


struct EighResult(Copyable, Movable):
    """The eigenvalues and eigenvectors of a symmetric (or symmetric-definite)
    eigenproblem."""

    var values: RealArray
    """The eigenvalues, in ascending order."""
    var vectors: RealArray
    """The eigenvectors as the columns of an `n x m` array, `m` the number
    of pairs (`n` from `eigh`, a few from `eigsh`): column `i` belongs to
    `values[i]`."""

    def __init__(out self, var values: RealArray, var vectors: RealArray):
        """A result from its parts.

        Args:
            values: The eigenvalues, ascending.
            vectors: The eigenvectors, as columns.
        """
        self.values = values^
        self.vectors = vectors^

    def residuals[
        KOp: LinearOperator, MOp: LinearOperator
    ](self, K: KOp, M: MOp) raises LinalgError -> RealArray:
        """The backward error of each eigenpair of `K x = lambda M x`.

        For eigenpair `(lambda, x)`,

            eta = ||K x - lambda M x|| / ((||K|| + |lambda| ||M||) ||x||),

        the smallest relative perturbation of `K` and `M` (in the 2-norm)
        for which the pair is exact. A backward-stable solver gives values
        of a modest multiple of `n` times the machine epsilon (2.2e-16);
        anything much larger means the pair is not to be trusted. The
        norms `||K||` and `||M||` are estimated from below by power
        iteration, so `eta` errs on the large side.

        ```mojo
        var eig = eigh_generalized(K, M)
        var eta = eig.residuals(K, M)          # one per eigenpair
        ```

        Parameters:
            KOp: The type of `K`: `CSRMatrix`, a typed operator, or any
                other `LinearOperator`.
            MOp: The type of `M`, such as `DiagonalOperator`.

        Args:
            K: The `n x n` matrix of the problem.
            M: The `n x n` mass matrix of the problem.

        Returns:
            One backward error per eigenpair, in the order of `values`.

        Raises:
            If `K` or `M` is not `n x n`, `n` the number of eigenpairs.
        """
        return _residuals(self.values, self.vectors, K, M)

    def residuals(
        self, K: RealArray, M: RealArray
    ) raises LinalgError -> RealArray:
        """The backward errors for dense `K` and `M`; see the generic
        overload.

        Args:
            K: The `n x n` matrix of the problem.
            M: The `n x n` mass matrix of the problem.

        Returns:
            One backward error per eigenpair.

        Raises:
            If `K` or `M` is not `n x n`.
        """
        return _residuals(self.values, self.vectors, _Dense(K), _Dense(M))

    def residuals[
        MOp: LinearOperator
    ](self, K: RealArray, M: MOp) raises LinalgError -> RealArray:
        """The backward errors for a dense `K` and another mass matrix,
        such as a Hodge star; see the generic overload.

        Parameters:
            MOp: The type of `M`.

        Args:
            K: The `n x n` matrix of the problem.
            M: The `n x n` mass matrix of the problem.

        Returns:
            One backward error per eigenpair.

        Raises:
            If `K` or `M` is not `n x n`.
        """
        return _residuals(self.values, self.vectors, _Dense(K), M)

    def residuals(self, A: RealArray) raises LinalgError -> RealArray:
        """The backward errors of the standard problem `A x = lambda x`,
        as `eigh` solves it; see the generic overload.

        Args:
            A: The `n x n` matrix of the problem.

        Returns:
            One backward error `||A x - lambda x|| / (||A|| + |lambda|)
            ||x||` per eigenpair.

        Raises:
            If `A` is not `n x n`.
        """
        return _residuals(
            self.values, self.vectors, _Dense(A), Identity(A.rows())
        )


struct _Dense(LinearOperator):
    """A dense square or rectangular matrix as a `LinearOperator` (a copy)."""

    var a: RealArray
    var rows: Int
    var cols: Int

    def __init__(out self, a: RealArray) raises LinalgError:
        if a.ndim != 2:
            raise LinalgError(.shape, "expected a matrix")
        self.a = a.copy()
        self.rows = a.rows()
        self.cols = a.cols()

    def num_rows(self) -> Int:
        return self.rows

    def num_cols(self) -> Int:
        return self.cols

    def apply_into(self, x: RealArray, mut y: RealArray) raises LinalgError:
        if x.size != self.cols or y.size != self.rows:
            raise LinalgError(.shape, "dense matrix: dimension mismatch")
        for i in range(self.rows):
            var s: Float64 = 0
            var off = i * self.cols
            for j in range(self.cols):
                s += self.a.unsafe_get(off + j) * x.unsafe_get(j)
            y.unsafe_set(i, s)


def _residuals[
    KOp: LinearOperator, MOp: LinearOperator
](
    values: RealArray, vectors: RealArray, K: KOp, M: MOp
) raises LinalgError -> RealArray:
    """The backward error of each eigenpair (`vectors` holds them as the
    columns of an `n x m` array, `m` pairs: all of them from `eigh`, a
    few from `eigsh`); see `EighResult.residuals`."""
    var m = values.size
    var n = vectors.size // m if m > 0 else K.num_rows()
    if m > 0 and vectors.size != n * m:
        raise LinalgError(
            .shape,
            String(
                "residuals: ", vectors.size, " vector entries for ", m, " pairs"
            ),
        )
    if K.num_rows() != n or K.num_cols() != n:
        raise LinalgError(
            .shape,
            String("residuals: K is not ", n, " x ", n, " (the vectors' size)"),
        )
    if M.num_rows() != n or M.num_cols() != n:
        raise LinalgError(
            .shape,
            String("residuals: M is not ", n, " x ", n, " (the vectors' size)"),
        )
    var out = real_vector(m)
    if m == 0:
        return out^
    var nK = _norm_lower_bound(K)
    var nM = _norm_lower_bound(M)
    var x = real_vector(n)
    var kx = real_vector(n)
    var mx = real_vector(n)
    for j in range(m):
        for i in range(n):
            x.unsafe_set(i, vectors.unsafe_get(i * m + j))
        K.apply_into(x, kx)
        M.apply_into(x, mx)
        var lam = values.unsafe_get(j)
        var r: Float64 = 0
        for i in range(n):
            var t = kx.unsafe_get(i) - lam * mx.unsafe_get(i)
            r += t * t
        r = sqrt(r)
        var denom = (nK + abs(lam) * nM) * norm2(x)
        if denom > 0:
            out.unsafe_set(j, r / denom)
        else:  # K = M = 0, or x = 0: exact only if nothing is left over
            out.unsafe_set(j, 0.0 if r == 0 else Float64.max)
    return out^


def _norm_lower_bound[Op: LinearOperator](A: Op) raises LinalgError -> Float64:
    """`max ||A x|| / ||x||` over 30 power-iteration steps: a lower bound on
    the 2-norm, close to it for a symmetric `A` (within a few percent
    unless the top singular values are clustered, where any of them will
    do)."""
    var n = A.num_cols()
    var x = probe_vector(n, 3)
    var y = real_vector(A.num_rows())
    var best: Float64 = 0
    for _ in range(30):
        var nx = norm2(x)
        if nx == 0:
            break
        A.apply_into(x, y)
        var ny = norm2(y)
        best = max(best, ny / nx)
        if ny == 0 or y.size != x.size:
            break
        for i in range(n):
            x.unsafe_set(i, y.unsafe_get(i) / ny)
    return best


def lu_factor(A: RealArray) raises LinalgError -> LUFactors:
    """Factor a square matrix as `P A = L U` with partial pivoting.

    Args:
        A: An `n x n` matrix.

    Returns:
        The packed factors and row permutation.

    Raises:
        If `A` is not square, or is singular (an exactly zero pivot column;
            nearly singular matrices factor without error).
    """
    if A.ndim != 2 or A.rows() != A.cols():
        raise LinalgError(.shape, "lu_factor: expected a square matrix")
    var n = A.rows()
    var lu = real_array(n, n)
    for i in range(n * n):
        lu.unsafe_set(i, A.unsafe_get(i))
    var perm = List[Int](capacity=n)
    for i in range(n):
        perm.append(i)
    var sign: Float64 = 1
    for k in range(n):
        var p = k
        var best = abs(lu.unsafe_get(k * n + k))
        for i in range(k + 1, n):
            var v = abs(lu.unsafe_get(i * n + k))
            if v > best:
                best = v
                p = i
        if best == 0:
            raise LinalgError(.singular, "lu_factor: matrix is singular")
        if p != k:
            for j in range(n):
                var t = lu.unsafe_get(k * n + j)
                lu.unsafe_set(k * n + j, lu.unsafe_get(p * n + j))
                lu.unsafe_set(p * n + j, t)
            perm.swap_elements(k, p)
            sign = -sign
        var pivot = lu.unsafe_get(k * n + k)
        for i in range(k + 1, n):
            var f = lu.unsafe_get(i * n + k) / pivot
            lu.unsafe_set(i * n + k, f)
            if f != 0:
                _row_sub(lu, i * n + k + 1, k * n + k + 1, f, n - k - 1)
    return LUFactors(lu^, perm^, sign)


def lu_solve(F: LUFactors, B: RealArray) raises LinalgError -> RealArray:
    """Solve `A X = B` from the factors of `A`; `B` is 1-D or 2-D.

    Args:
        F: The factors of an `n x n` matrix `A`, from `lu_factor`.
        B: A length-`n` vector or `n x m` matrix.

    Returns:
        `X`, with the same shape as `B`.

    Raises:
        If `B` does not have `n` rows.
    """
    var n = F.lu.rows()
    var m = 1 if B.ndim == 1 else B.cols()
    if B.rows() != n:
        raise LinalgError(.shape, "lu_solve: dimension mismatch")
    var X = real_vector(n) if B.ndim == 1 else real_array(n, m)
    if m == 1:
        for i in range(n):
            var s = B.unsafe_get(F.perm[i])
            X.unsafe_set(i, s - _dot_at(F.lu, i * n, X, 0, i))
        for i in range(n - 1, -1, -1):
            var s = X.unsafe_get(i) - _dot_at(
                F.lu, i * n + i + 1, X, i + 1, n - i - 1
            )
            X.unsafe_set(i, s / F.lu.unsafe_get(i * n + i))
        return X^
    # several right-hand sides: update whole rows of X, which are contiguous
    for i in range(n):
        for c in range(m):
            X.unsafe_set(i * m + c, B.unsafe_get(F.perm[i] * m + c))
        for j in range(i):
            _row_sub(X, i * m, j * m, F.lu.unsafe_get(i * n + j), m)
    for i in range(n - 1, -1, -1):
        for j in range(i + 1, n):
            _row_sub(X, i * m, j * m, F.lu.unsafe_get(i * n + j), m)
        var pivot = F.lu.unsafe_get(i * n + i)
        for c in range(m):
            X.unsafe_set(i * m + c, X.unsafe_get(i * m + c) / pivot)
    return X^


def solve(A: RealArray, B: RealArray) raises LinalgError -> RealArray:
    """Solve `A X = B` for a square non-singular `A`; `B` is 1-D or 2-D.

    Args:
        A: An `n x n` matrix.
        B: A length-`n` vector or `n x m` matrix.

    Returns:
        `X`, with the same shape as `B`.

    Raises:
        If `A` is not square or is singular, or `B` does not have `n` rows.
    """
    return lu_solve(lu_factor(A), B)


def det(A: RealArray) raises LinalgError -> Float64:
    """Determinant of a square matrix (0 if singular).

    Args:
        A: An `n x n` matrix.

    Returns:
        `det(A)`.

    Raises:
        If `A` is not a square 2-D array.
    """
    if A.ndim != 2 or A.rows() != A.cols():
        raise LinalgError(.shape, "det: expected a square matrix")
    var n = A.rows()
    if n == 1:
        return A.unsafe_get(0)
    if n == 2:
        return A.unsafe_get(0) * A.unsafe_get(3) - A.unsafe_get(
            1
        ) * A.unsafe_get(2)
    try:
        var F = lu_factor(A)
        var d = F.sign
        for i in range(n):
            d *= F.lu.unsafe_get(i * n + i)
        return d
    except:
        return 0.0


def inv(A: RealArray) raises LinalgError -> RealArray:
    """Inverse of a square non-singular matrix.

    Args:
        A: An `n x n` matrix.

    Returns:
        `A^-1`.

    Raises:
        If `A` is not square or is singular.
    """
    var n = A.rows()
    return solve(A, RealArray.identity(n))


def cholesky(A: RealArray) raises LinalgError -> RealArray:
    """Lower-triangular `L` with `A = L L^T` for symmetric positive definite `A`.

    Only the lower triangle of `A` is read; squareness is not checked.

    Args:
        A: An `n x n` symmetric positive definite matrix.

    Returns:
        The `n x n` Cholesky factor `L`.

    Raises:
        If `A` is not square or not positive definite (a non-positive
            pivot).
    """
    var n = A.rows()
    if n != A.cols():
        raise LinalgError(.shape, "cholesky: expected a square matrix")
    var L = real_array(n, n)
    for j in range(n):
        var s = A.unsafe_get(j * n + j) - _dot_at(L, j * n, L, j * n, j)
        if s <= 0:
            raise LinalgError(
                .not_definite, "cholesky: matrix is not positive definite"
            )
        var d = sqrt(s)
        L.unsafe_set(j * n + j, d)
        for i in range(j + 1, n):
            var t = A.unsafe_get(i * n + j) - _dot_at(L, i * n, L, j * n, j)
            L.unsafe_set(i * n + j, t / d)
    return L^


def eigh(A: RealArray) raises LinalgError -> EighResult:
    """Eigenvalues (ascending) and eigenvectors (columns) of a symmetric matrix.

    Householder reduction to tridiagonal form followed by the implicit QL
    method (EISPACK's `tred2`/`tql2`), O(n^3) with a small constant.

    Args:
        A: An `n x n` symmetric matrix.

    Returns:
        The `n` eigenvalues in ascending order, and the `n x n` matrix
        whose column `i` is the unit eigenvector for eigenvalue `i`.

    ```mojo
    var eig = dense.eigh(A)
    print(eig.values.unsafe_get(0))          # the smallest eigenvalue
    ```

    Raises:
        If `A` is not square, or the QL iteration does not converge within
            100 sweeps for some eigenvalue.
    """
    var n = A.rows()
    if n != A.cols():
        raise LinalgError(.shape, "eigh: expected a square matrix")
    if n == 0:  # _tred2 and _tql2 assume n >= 1
        return EighResult(real_vector(0), real_array(0, 0))
    # V holds the matrix, then the transposed accumulated transformations:
    # row i of V is eigenvector i, so the inner loops run over contiguous
    # memory. A is symmetric, so it is its own transpose to start.
    var V = List[Float64](length=n * n, fill=0)
    for i in range(n * n):
        V.unsafe_set(i, A.unsafe_get(i))
    var d = List[Float64](length=n, fill=0)
    var e = List[Float64](length=n, fill=0)
    _tred2(n, V, d, e)
    _tql2(n, V, d, e)
    var w = real_vector(n)
    var Z = real_array(n, n)
    for i in range(n):
        w.unsafe_set(i, d.unsafe_get(i))
    for i in range(n):
        for j in range(n):
            Z.unsafe_set(i * n + j, V.unsafe_get(j * n + i))
    return EighResult(w^, Z^)


def tridiagonal_eigenvalues(
    diagonal: List[Float64], off_diagonal: List[Float64]
) raises LinalgError -> RealArray:
    """The eigenvalues (ascending) of a symmetric tridiagonal matrix.

    The implicit QL method (EISPACK's `tql2`) without eigenvectors, so
    O(n^2). The Lanczos tridiagonal that `cg(..., ritz=True)` builds goes
    through here.

    ```mojo
    var w = dense.tridiagonal_eigenvalues([2.0, 2.0, 2.0], [-1.0, -1.0])
    # 2 - sqrt(2), 2, 2 + sqrt(2)
    ```

    Args:
        diagonal: The `n` diagonal entries.
        off_diagonal: The `n - 1` entries below (and above) the diagonal.

    Returns:
        The `n` eigenvalues in ascending order.

    Raises:
        If `off_diagonal` does not have `n - 1` entries (none when `n` is
            0), or the QL iteration does not converge within 100 sweeps for
            some eigenvalue.
    """
    var n = len(diagonal)
    if len(off_diagonal) != max(n - 1, 0):
        raise LinalgError(
            .shape,
            String(
                "tridiagonal_eigenvalues: ",
                len(off_diagonal),
                " off-diagonal entries for ",
                n,
                " diagonal ones",
            ),
        )
    if n == 0:
        return real_vector(0)
    var d = diagonal.copy()
    var e = List[Float64](length=n, fill=0)
    for i in range(1, n):
        e.unsafe_set(i, off_diagonal[i - 1])
    var V = List[Float64]()
    _tql2[vectors=False](n, V, d, e)
    var w = real_vector(n)
    for i in range(n):
        w.unsafe_set(i, d.unsafe_get(i))
    return w^


def _tred2(
    n: Int, mut V: List[Float64], mut d: List[Float64], mut e: List[Float64]
):
    for j in range(n):
        d.unsafe_set(j, V.unsafe_get(j * n + (n - 1)))
    for i in range(n - 1, 0, -1):
        var scale: Float64 = 0
        var h: Float64 = 0
        for k in range(i):
            scale += abs(d.unsafe_get(k))
        if scale == 0:
            e.unsafe_set(i, d.unsafe_get(i - 1))
            for j in range(i):
                d.unsafe_set(j, V.unsafe_get(j * n + (i - 1)))
                V.unsafe_set(j * n + i, 0)
                V.unsafe_set(i * n + j, 0)
        else:
            for k in range(i):
                d.unsafe_set(k, d.unsafe_get(k) / scale)
                h += d.unsafe_get(k) * d.unsafe_get(k)
            var f = d.unsafe_get(i - 1)
            var g = sqrt(h)
            if f > 0:
                g = -g
            e.unsafe_set(i, scale * g)
            h = h - f * g
            d.unsafe_set(i - 1, f - g)
            for j in range(i):
                e.unsafe_set(j, 0)
            for j in range(i):
                f = d.unsafe_get(j)
                V.unsafe_set(i * n + j, f)
                g = e.unsafe_get(j) + V.unsafe_get(j * n + j) * f
                for k in range(j + 1, i):
                    g += V.unsafe_get(j * n + k) * d.unsafe_get(k)
                    e.unsafe_set(
                        k, e.unsafe_get(k) + (V.unsafe_get(j * n + k) * f)
                    )
                e.unsafe_set(j, g)
            f = 0
            for j in range(i):
                e.unsafe_set(j, e.unsafe_get(j) / h)
                f += e.unsafe_get(j) * d.unsafe_get(j)
            var hh = f / (h + h)
            for j in range(i):
                e.unsafe_set(j, e.unsafe_get(j) - (hh * d.unsafe_get(j)))
            for j in range(i):
                f = d.unsafe_get(j)
                g = e.unsafe_get(j)
                for k in range(j, i):
                    V.unsafe_set(
                        j * n + k,
                        V.unsafe_get(j * n + k)
                        - (f * e.unsafe_get(k) + g * d.unsafe_get(k)),
                    )
                d.unsafe_set(j, V.unsafe_get(j * n + (i - 1)))
                V.unsafe_set(j * n + i, 0)
        d.unsafe_set(i, h)
    for i in range(n - 1):
        V.unsafe_set(i * n + (n - 1), V.unsafe_get(i * n + i))
        V.unsafe_set(i * n + i, 1)
        var h = d.unsafe_get(i + 1)
        if h != 0:
            for k in range(i + 1):
                d.unsafe_set(k, V.unsafe_get((i + 1) * n + k) / h)
            for j in range(i + 1):
                var g: Float64 = 0
                for k in range(i + 1):
                    g += V.unsafe_get((i + 1) * n + k) * V.unsafe_get(j * n + k)
                for k in range(i + 1):
                    V.unsafe_set(
                        j * n + k,
                        V.unsafe_get(j * n + k) - (g * d.unsafe_get(k)),
                    )
        for k in range(i + 1):
            V.unsafe_set((i + 1) * n + k, 0)
    for j in range(n):
        d.unsafe_set(j, V.unsafe_get(j * n + (n - 1)))
        V.unsafe_set(j * n + (n - 1), 0)
    V.unsafe_set((n - 1) * n + (n - 1), 1)
    e.unsafe_set(0, 0)


def _tql2[
    vectors: Bool = True
](
    n: Int, mut V: List[Float64], mut d: List[Float64], mut e: List[Float64]
) raises LinalgError:
    """EISPACK's implicit QL on the tridiagonal (`d`, `e`), `e[i]` coupling
    `i - 1` and `i`; with `vectors`, the rotations are applied to the rows
    of `V` too."""
    for i in range(1, n):
        e.unsafe_set(i - 1, e.unsafe_get(i))
    e.unsafe_set(n - 1, 0)
    var f: Float64 = 0
    var tst1: Float64 = 0
    var eps: Float64 = 2.0**-52
    for l in range(n):
        tst1 = max(tst1, abs(d.unsafe_get(l)) + abs(e.unsafe_get(l)))
        var m = l
        while m < n:
            if abs(e.unsafe_get(m)) <= eps * tst1:
                break
            m += 1
        if m > l:
            var iters = 0
            while True:
                iters += 1
                if iters > 100:
                    raise LinalgError(
                        .not_converged, "eigh: QL iteration did not converge"
                    )
                var g = d.unsafe_get(l)
                var p = (d.unsafe_get(l + 1) - g) / (2 * e.unsafe_get(l))
                var r = _hypot(p, 1.0)
                if p < 0:
                    r = -r
                d.unsafe_set(l, e.unsafe_get(l) / (p + r))
                d.unsafe_set(l + 1, e.unsafe_get(l) * (p + r))
                var dl1 = d.unsafe_get(l + 1)
                var h = g - d.unsafe_get(l)
                for i in range(l + 2, n):
                    d.unsafe_set(i, d.unsafe_get(i) - h)
                f += h
                p = d.unsafe_get(m)
                var c: Float64 = 1
                var c2 = c
                var c3 = c
                var el1 = e.unsafe_get(l + 1)
                var s: Float64 = 0
                var s2: Float64 = 0
                for i in range(m - 1, l - 1, -1):
                    c3 = c2
                    c2 = c
                    s2 = s
                    g = c * e.unsafe_get(i)
                    h = c * p
                    r = _hypot(p, e.unsafe_get(i))
                    e.unsafe_set(i + 1, s * r)
                    s = e.unsafe_get(i) / r
                    c = p / r
                    p = c * d.unsafe_get(i) - s * g
                    d.unsafe_set(i + 1, h + s * (c * g + s * d.unsafe_get(i)))
                    comptime if vectors:
                        _rotate_rows(V, n, i, c, s)
                p = -s * s2 * c3 * el1 * e.unsafe_get(l) / dl1
                e.unsafe_set(l, s * p)
                d.unsafe_set(l, c * p)
                if abs(e.unsafe_get(l)) <= eps * tst1:
                    break
        d.unsafe_set(l, d.unsafe_get(l) + f)
        e.unsafe_set(l, 0)
    # sort eigenvalues ascending, permuting eigenvector columns
    for i in range(n - 1):
        var k = i
        var p = d.unsafe_get(i)
        for j in range(i + 1, n):
            if d.unsafe_get(j) < p:
                k = j
                p = d.unsafe_get(j)
        if k != i:
            d.unsafe_set(k, d.unsafe_get(i))
            d.unsafe_set(i, p)
            comptime if vectors:
                for j in range(n):
                    var t = V.unsafe_get(i * n + j)
                    V.unsafe_set(i * n + j, V.unsafe_get(k * n + j))
                    V.unsafe_set(k * n + j, t)


comptime _eps = 2.220446049250313e-16
"""The machine epsilon of `Float64`."""
comptime _tiny = 2.2250738585072014e-308
"""The smallest normal `Float64`: a reflector whose tail's squared norm is
no larger is the identity."""


@always_inline
def _reflector(alpha: Float64, tail_sq: Float64) -> Tuple[Float64, Float64]:
    """The Householder reflector `H = I - tau [1; v] [1; v]^T` mapping
    `[alpha; x]` to `[beta; 0]`, as `(tau, beta)`; `v = x / (alpha - beta)`.
    `beta` has the sign opposite `alpha`'s (no cancellation in
    `alpha - beta`); a zero tail gives `tau = 0`, `beta = alpha`."""
    if tail_sq <= _tiny:
        return (0.0, alpha)
    var beta = sqrt(alpha * alpha + tail_sq)
    if alpha >= 0:
        beta = -beta
    return ((beta - alpha) / beta, beta)


struct CompleteOrthogonalDecomposition(Movable):
    """The complete orthogonal decomposition `A P = Q [T 0; 0 0] Z` of an
    `m x n` matrix, for minimum-norm least squares.

    ```mojo
    var cod = CompleteOrthogonalDecomposition(A)   # m x n, any rank
    var x = cod.solve(b)        # argmin |x| among the minimizers of |A x - b|
    print(cod.rank)
    ```

    `A P = Q R` is a Householder QR factorization with column pivoting
    (Businger and Golub: at each step the remaining column of largest norm,
    the norms downdated as in LAPACK's `xGEQP3`, recomputed when the
    downdate loses too much, LAPACK Working Note 176). The rank `r` is the
    number of diagonal entries of `R` larger than `threshold` times the
    largest; by default `threshold = eps * min(m, n)`, the default of
    Eigen's `ColPivHouseholderQR` and `CompleteOrthogonalDecomposition`,
    so results match codes built on them (geometry-central's polygon
    operators). When `r < n`, Householder reflectors from the right
    reduce the leading `r` rows `[R11 R12]` to `[T 0]` (LAPACK's
    `xTZRZF`), so that the minimum-norm solution is
    `P Z^T [T^-1 (Q^T b)[:r]; 0]`. The rows of `R` past `r` are treated as
    zero.
    """

    var qr: RealArray
    """`m x n`, row-major: `R` (or `T` and `Z`'s reflectors) on and above
    the diagonal, `Q`'s reflectors below it."""
    var q_taus: List[Float64]
    """The scale of each of `Q`'s reflectors."""
    var z_taus: List[Float64]
    """The scale of each of `Z`'s reflectors (when `rank < n`)."""
    var permutation: List[Int]
    """Column `j` of `A P` is column `permutation[j]` of `A`."""
    var rank: Int
    """The numerical rank."""
    var max_pivot: Float64
    """The largest magnitude on `R`'s diagonal."""

    def __init__(out self, A: RealArray) raises LinalgError:
        """Factors `A`, with the default rank threshold.

        Args:
            A: An `m x n` matrix (rank 2).

        Raises:
            If `A` is not a matrix.
        """
        var size = min(A.rows(), A.cols())
        self = Self(A, threshold=_eps * Float64(max(size, 1)))

    def __init__(
        out self, A: RealArray, *, threshold: Float64
    ) raises LinalgError:
        """Factors `A`.

        Args:
            A: An `m x n` matrix (rank 2).
            threshold: A diagonal entry of `R` counts toward the rank when
                its magnitude exceeds `threshold` times the largest.

        Raises:
            If `A` is not a matrix.
        """
        if A.ndim != 2:
            raise LinalgError(
                .shape, "CompleteOrthogonalDecomposition: expected a matrix"
            )
        var m = A.rows()
        var n = A.cols()
        var size = min(m, n)
        self.qr = A.copy()
        self.q_taus = List[Float64](length=size, fill=0.0)
        self.z_taus = List[Float64]()
        self.permutation = List[Int](capacity=n)
        for j in range(n):
            self.permutation.append(j)
        self.max_pivot = 0.0
        self.rank = 0

        # Column norms: `updated` is downdated each step, `direct` the last
        # one computed directly (to tell when the downdate has drifted).
        var updated = List[Float64](capacity=n)
        for j in range(n):
            updated.append(self._column_norm(j, 0))
        var direct = updated.copy()
        var downdate_limit = sqrt(_eps)
        for k in range(size):
            var p = k
            for j in range(k + 1, n):
                if updated[j] > updated[p]:
                    p = j
            if p != k:
                for i in range(m):
                    var t = self.qr.unsafe_get(i * n + k)
                    self.qr.unsafe_set(i * n + k, self.qr.unsafe_get(i * n + p))
                    self.qr.unsafe_set(i * n + p, t)
                self.permutation.swap_elements(k, p)
                updated.swap_elements(k, p)
                direct.swap_elements(k, p)
            # the reflector for column k, rows k..m
            var alpha = self.qr.unsafe_get(k * n + k)
            var tail_sq = 0.0
            for i in range(k + 1, m):
                var x = self.qr.unsafe_get(i * n + k)
                tail_sq += x * x
            var tau_beta = _reflector(alpha, tail_sq)
            var tau = tau_beta[0]
            var beta = tau_beta[1]
            if tau != 0.0:
                var scale = alpha - beta
                for i in range(k + 1, m):
                    self.qr.unsafe_set(
                        i * n + k, self.qr.unsafe_get(i * n + k) / scale
                    )
            else:
                for i in range(k + 1, m):
                    self.qr.unsafe_set(i * n + k, 0.0)
            self.qr.unsafe_set(k * n + k, beta)
            self.q_taus[k] = tau
            self.max_pivot = max(self.max_pivot, abs(beta))
            # apply it to columns k+1..n
            if tau != 0.0:
                for j in range(k + 1, n):
                    var w = 0.0
                    for i in range(k + 1, m):
                        w += self.qr.unsafe_get(i * n + k) * self.qr.unsafe_get(
                            i * n + j
                        )
                    w += self.qr.unsafe_get(k * n + j)
                    self.qr.unsafe_set(
                        k * n + j, self.qr.unsafe_get(k * n + j) - tau * w
                    )
                    for i in range(k + 1, m):
                        var v = self.qr.unsafe_get(i * n + k)
                        self.qr.unsafe_set(
                            i * n + j,
                            self.qr.unsafe_get(i * n + j) - tau * v * w,
                        )
            # downdate the remaining norms
            for j in range(k + 1, n):
                if updated[j] == 0.0:
                    continue
                var t = abs(self.qr.unsafe_get(k * n + j)) / updated[j]
                t = (1.0 + t) * (1.0 - t)
                t = max(t, 0.0)
                var ratio = updated[j] / direct[j]
                if t * (ratio * ratio) <= downdate_limit:
                    direct[j] = self._column_norm(j, k + 1)
                    updated[j] = direct[j]
                else:
                    updated[j] *= sqrt(t)

        var cut = self.max_pivot * threshold
        for i in range(size):
            if abs(self.qr.unsafe_get(i * n + i)) > cut:
                self.rank += 1
        var r = self.rank
        if r < n:
            # [R11 R12] -> [T 0] Z: row k's reflector acts on columns k and
            # r..n, last row first
            self.z_taus = List[Float64](length=size, fill=0.0)
            for k in range(r - 1, -1, -1):
                var alpha = self.qr.unsafe_get(k * n + k)
                var tail_sq = 0.0
                for j in range(r, n):
                    var x = self.qr.unsafe_get(k * n + j)
                    tail_sq += x * x
                var tau_beta = _reflector(alpha, tail_sq)
                var tau = tau_beta[0]
                var beta = tau_beta[1]
                if tau != 0.0:
                    var scale = alpha - beta
                    for j in range(r, n):
                        self.qr.unsafe_set(
                            k * n + j, self.qr.unsafe_get(k * n + j) / scale
                        )
                else:
                    for j in range(r, n):
                        self.qr.unsafe_set(k * n + j, 0.0)
                self.qr.unsafe_set(k * n + k, beta)
                self.z_taus[k] = tau
                if tau == 0.0:
                    continue
                for i in range(k):
                    var w = 0.0
                    for j in range(r, n):
                        w += self.qr.unsafe_get(i * n + j) * self.qr.unsafe_get(
                            k * n + j
                        )
                    w += self.qr.unsafe_get(i * n + k)
                    self.qr.unsafe_set(
                        i * n + k, self.qr.unsafe_get(i * n + k) - tau * w
                    )
                    for j in range(r, n):
                        var v = self.qr.unsafe_get(k * n + j)
                        self.qr.unsafe_set(
                            i * n + j,
                            self.qr.unsafe_get(i * n + j) - tau * w * v,
                        )

    def _column_norm(self, j: Int, start: Int) -> Float64:
        var n = self.qr.cols()
        var s = 0.0
        for i in range(start, self.qr.rows()):
            var x = self.qr.unsafe_get(i * n + j)
            s += x * x
        return sqrt(s)

    def solve(self, b: RealArray) raises LinalgError -> RealArray:
        """The minimum-norm least-squares solution of `A x = b`: among the
        `x` minimizing `|A x - b|`, the shortest (for the rank found).

        Args:
            b: A vector of length `m`.

        Returns:
            `x`, of length `n`.

        Raises:
            If `b`'s length is not `m`.
        """
        var m = self.qr.rows()
        var n = self.qr.cols()
        if len(b) != m:
            raise LinalgError(
                .shape, "CompleteOrthogonalDecomposition.solve: wrong length"
            )
        var x = real_vector(n)
        var r = self.rank
        if r == 0:
            return x^
        # c = Q^T b (the first r reflectors)
        var c = b.copy()
        for k in range(r):
            var tau = self.q_taus[k]
            if tau == 0.0:
                continue
            var w = 0.0
            for i in range(k + 1, m):
                w += self.qr.unsafe_get(i * n + k) * c.unsafe_get(i)
            w += c.unsafe_get(k)
            c.unsafe_set(k, c.unsafe_get(k) - tau * w)
            for i in range(k + 1, m):
                c.unsafe_set(
                    i, c.unsafe_get(i) - tau * self.qr.unsafe_get(i * n + k) * w
                )
        # z = T^-1 c[:r], by columns
        var z = real_vector(n)
        for i in range(r):
            z.unsafe_set(i, c.unsafe_get(i))
        for i in range(r - 1, -1, -1):
            var zi = z.unsafe_get(i) / self.qr.unsafe_get(i * n + i)
            z.unsafe_set(i, zi)
            for s in range(i):
                z.unsafe_set(
                    s, z.unsafe_get(s) - zi * self.qr.unsafe_get(s * n + i)
                )
        # y = Z^T [z; 0]
        if r < n:
            for k in range(r):
                var tau = self.z_taus[k]
                if tau == 0.0:
                    continue
                var w = 0.0
                for j in range(r, n):
                    w += self.qr.unsafe_get(k * n + j) * z.unsafe_get(j)
                w += z.unsafe_get(k)
                z.unsafe_set(k, z.unsafe_get(k) - tau * w)
                for j in range(r, n):
                    z.unsafe_set(
                        j,
                        z.unsafe_get(j)
                        - tau * self.qr.unsafe_get(k * n + j) * w,
                    )
        # x = P y
        for j in range(n):
            x.unsafe_set(self.permutation[j], z.unsafe_get(j))
        return x^


def lstsq(A: RealArray, b: RealArray) raises LinalgError -> RealArray:
    """The minimum-norm least-squares solution of `A x = b`, through
    `CompleteOrthogonalDecomposition` (its default rank threshold).

    Args:
        A: An `m x n` matrix, of any rank.
        b: A vector of length `m`.

    Returns:
        The shortest `x` minimizing `|A x - b|`.

    Raises:
        If the shapes do not match.
    """
    return CompleteOrthogonalDecomposition(A).solve(b)


def _dot_at(a: RealArray, i: Int, b: RealArray, j: Int, n: Int) -> Float64:
    """`sum(a[i + t] * b[j + t] for t < n)`, on the flat buffers."""
    var acc = SIMD[DType.float64, _w](0)
    var t = 0
    while t + _w <= n:
        acc += a.unsafe_load[_w](i + t) * b.unsafe_load[_w](j + t)
        t += _w
    var s = acc.reduce_add()
    while t < n:
        s += a.unsafe_get(i + t) * b.unsafe_get(j + t)
        t += 1
    return s


def _row_sub(mut a: RealArray, dst: Int, src: Int, f: Float64, n: Int):
    """`a[dst + t] -= f * a[src + t]` for `t < n`; the ranges must not
    overlap."""
    var t = 0
    while t + _w <= n:
        a.unsafe_store[_w](
            dst + t, a.unsafe_load[_w](dst + t) - f * a.unsafe_load[_w](src + t)
        )
        t += _w
    while t < n:
        a.unsafe_set(dst + t, a.unsafe_get(dst + t) - f * a.unsafe_get(src + t))
        t += 1


def _rotate_rows(mut V: List[Float64], n: Int, i: Int, c: Float64, s: Float64):
    """Apply a Givens rotation to rows `i` and `i + 1` of the `n x n` matrix
    `V`: `(v_i, v_i+1) <- (c v_i - s v_i+1, s v_i + c v_i+1)`."""
    var p = V.unsafe_ptr()
    var a = i * n
    var b = a + n
    var k = 0
    while k + _w <= n:
        var x = p.unsafe_load[width=_w](a + k)
        var y = p.unsafe_load[width=_w](b + k)
        p.unsafe_store(b + k, s * x + c * y)
        p.unsafe_store(a + k, c * x - s * y)
        k += _w
    while k < n:
        var x = p.unsafe_offset(a + k)[]
        var y = p.unsafe_offset(b + k)[]
        p.unsafe_offset(b + k)[] = s * x + c * y
        p.unsafe_offset(a + k)[] = c * x - s * y
        k += 1


def _hypot(a: Float64, b: Float64) -> Float64:
    var x = abs(a)
    var y = abs(b)
    if x < y:
        var t = x
        x = y
        y = t
    if x == 0:
        return 0
    var r = y / x
    return x * sqrt(1 + r * r)
