# ===----------------------------------------------------------------------=== #
# molina: linear algebra in Mojo (sparse and dense matrices, direct and
# iterative solvers, eigensolvers, multigrid), split from MojoDEC.
# ===----------------------------------------------------------------------=== #
# The numeric factorization (the reach of a column by depth-first search,
# the sparse triangular solve, partial pivoting) is ported from faer's
# `sparse::linalg::lu::simplicial` (faer 0.24.4, from crates.io, MIT
# License, Copyright (c) 2026 sarah quiñones el kazdadi); see NOTICE. The
# algorithm is Gilbert and Peierls's left-looking LU ("Sparse partial
# pivoting in time proportional to arithmetic operations", SIAM J. Sci.
# Stat. Comput. 9(5), 1988; Davis, *Direct Methods for Sparse Linear
# Systems*, ch. 6).
# ===----------------------------------------------------------------------=== #
"""
Sparse LU factorization with partial pivoting (`molina.sparse_lu`).
===================================================================
`SparseLU(A)` factors a sparse square matrix, symmetric or not, as
`P A Q = L U`: `Q` a fill-reducing column permutation (AMD on the pattern
of `A + A^T` by default), `P` the row permutation chosen by pivoting
during the factorization, `L` unit lower triangular and `U` upper
triangular. It solves the non-symmetric systems that `SparseLDLT` cannot
(convection, affine connection Laplacians, transfer operators).

```mojo
var F = SparseLU(A)                 # AMD on A + A^T, threshold pivoting
var x = F.solve(b)                  # A x = b
```

Column `j` of `L U` is found by one sparse triangular solve with the
columns of `L` already computed (left-looking), whose pattern, the reach
of column `j` of `A` in the graph of `L`, is found first by a
depth-first search, so the work is proportional to the flops. Then the
pivot is chosen among the rows not yet pivotal: the diagonal entry (row
`Q[j]`, which the symmetric ordering meant to eliminate) when its size
is at least `pivot_threshold` times the column's largest, else the
largest (faer pivots on the largest always: `pivot_threshold=1`).
Preferring the diagonal keeps the fill the ordering planned for; the
threshold bounds each multiplier by `1 / pivot_threshold`. Each solve
then takes a step of iterative refinement against `A`, as `SparseLDLT`'s
do.

Only the simplicial layout exists: no supernodes, and everything is
serial.
"""

from std.math import isfinite, isnan

from molina.errors import LinalgError
from molina.operator import LinearOperator
from molina.ordering import amd_ordering
from molina.sparse import CSRMatrix
from molina.sparse_ldlt import FillOrdering, _inverse_permutation
from molina.utils import RealArray, real_array, real_vector


struct SparseLU(LinearOperator, Movable):
    """`P A Q = L U` for a sparse square `A`, and solves with it.

    ```mojo
    var F = SparseLU(A)
    var x = F.solve(b)
    var F1 = SparseLU(A, pivot_threshold=1.0)   # always the largest pivot
    ```

    `perm` is `Q` (column `perm[k]` of `A` is column `k` of `A Q`), and
    `row_perm` is `P` (row `row_perm[k]` of `A` is the `k`-th pivot row).
    """

    var n: Int
    """The dimension."""
    var perm: List[Int]
    """The column ordering: column `perm[k]` of `A` is eliminated `k`-th."""
    var row_perm: List[Int]
    """The pivot rows: row `row_perm[k]` of `A` is row `k` of `P A`."""
    var pivot_threshold: Float64
    """How large the diagonal entry must be, relative to its column's
    largest, to be the pivot."""
    var refinement_steps: Int
    """Steps of iterative refinement each solve takes."""
    var _Lp: List[Int]
    var _Li: List[Int]
    var _Lx: List[Float64]
    """Column `j` of `L`: `_Lx[_Lp[j]]` is its unit diagonal, then the
    entries below it, rows (pivot order) in `_Li`, unsorted."""
    var _Up: List[Int]
    var _Ui: List[Int]
    var _Ux: List[Float64]
    """Column `j` of `U`: the entries above the diagonal, rows (pivot
    order) in `_Ui`, unsorted, then the diagonal, last."""
    var _A: CSRMatrix

    def __init__(
        out self,
        A: CSRMatrix,
        *,
        ordering: FillOrdering = FillOrdering.amd,
        perm: Optional[List[Int]] = None,
        pivot_threshold: Float64 = 0.1,
        refinement_steps: Int = 1,
    ) raises LinalgError:
        """Factor `A`.

        Args:
            A: An `n x n` matrix.
            ordering: The fill-reducing column ordering: `amd` (of the
                pattern of `A + A^T`) or `natural`.
            perm: A column ordering to use instead of `ordering` (column
                `perm[k]` of `A` is eliminated `k`-th).
            pivot_threshold: In `(0, 1]`: the diagonal entry is the pivot
                when it is at least this times the largest candidate in
                its column; 1 always takes the largest.
            refinement_steps: Iterative refinement steps per solve; 0 for
                the bare triangular solves.

        Raises:
            If `A` is not square, a column has no candidate pivot (`A` is
            structurally singular) or only zero or non-finite ones (`A`
            is singular), `perm` is not a permutation of `0..n-1`, or
            `pivot_threshold` or `refinement_steps` is out of range.
        """
        var n = A.nrows
        if A.ncols != n:
            raise LinalgError(
                .shape, String("SparseLU: the matrix is ", n, " x ", A.ncols)
            )
        if not (pivot_threshold > 0 and pivot_threshold <= 1):
            raise LinalgError(
                .value, "SparseLU: pivot_threshold must be in (0, 1]"
            )
        if refinement_steps < 0:
            raise LinalgError(.value, "SparseLU: refinement_steps must be >= 0")
        self.n = n
        self.pivot_threshold = pivot_threshold
        self.refinement_steps = refinement_steps
        if perm:
            self.perm = perm.value().copy()
        elif ordering == FillOrdering.amd:
            self.perm = amd_ordering(A)
        else:
            self.perm = List[Int](capacity=n)
            for i in range(n):
                self.perm.append(i)
        _ = _inverse_permutation(self.perm, n, "SparseLU")
        self._A = A.copy()
        # the columns of A: the rows of A^T
        var At = A.transpose()
        ref Ap = At.indptr
        ref Ai = At.indices
        ref Ax = At.data

        # L and U are built in locals and moved into self at the end:
        # appending to self's List fields here made Mojo 1.3.0rc4 free the
        # last SparseLU's lists a second time (found by --sanitize address)
        var Lp = List[Int](capacity=n + 1)
        var Up = List[Int](capacity=n + 1)
        Lp.append(0)
        Up.append(0)
        var Li = List[Int]()
        var Lx = List[Float64]()
        var Ui = List[Int]()
        var Ux = List[Float64]()
        # row_perm_inv[i]: the pivot index of row i, n until it is chosen
        var row_perm_inv = List[Int](length=n, fill=n)
        var x = List[Float64](length=n, fill=0)
        var marked = List[Int](length=n, fill=0)
        var xi = List[Int](length=n, fill=0)
        var stack = List[Int](length=n, fill=0)
        for j in range(n):
            var pj = self.perm[j]
            # the reach of column pj of A in the graph of L's j columns,
            # in topological order: xi[tail:]
            var mark = j + 1
            var tail = n
            for t in range(Ap[pj], Ap[pj + 1]):
                var b = Ai[t]
                if marked[b] < mark:
                    tail = _depth_first_search(
                        marked,
                        mark,
                        xi,
                        tail,
                        Lp,
                        Li,
                        row_perm_inv,
                        j,
                        b,
                        stack,
                    )
            # x = L \ A[:, pj] on that pattern
            for t in range(Ap[pj], Ap[pj + 1]):
                x[Ai[t]] += Ax[t]
            for s in range(tail, n):
                var i = xi[s]
                var pi = row_perm_inv[i]
                if pi >= j:
                    continue
                var x_i = x[i]
                for p in range(Lp[pi] + 1, Lp[pi + 1]):
                    x[Li[p]] -= Lx[p] * x_i
            # the pivot: the largest candidate, or the diagonal if large
            # enough
            var pivot = n
            var pivot_abs: Float64 = -1
            for s in range(tail, n):
                var i = xi[s]
                if row_perm_inv[i] == n:
                    var a = abs(x[i])
                    if a > pivot_abs or isnan(a):
                        pivot = i
                        pivot_abs = a
                else:
                    Ui.append(row_perm_inv[i])
                    Ux.append(x[i])
            if pivot == n:
                raise LinalgError(
                    .singular,
                    String(
                        "SparseLU: column ",
                        pj,
                        " of the matrix (eliminated ",
                        j,
                        (
                            "-th) has no pivot; the matrix is structurally"
                            " singular"
                        ),
                    ),
                )
            if (
                pivot_threshold < 1
                and row_perm_inv[pj] == n
                and x[pj] != 0
                and abs(x[pj]) >= pivot_threshold * pivot_abs
            ):
                pivot = pj
            var x_piv = x[pivot]
            if x_piv == 0 or not isfinite(x_piv):
                raise LinalgError(
                    .singular,
                    String(
                        "SparseLU: pivot ",
                        j,
                        " (column ",
                        pj,
                        " of the matrix) is ",
                        x_piv,
                        "; the matrix is singular",
                    ),
                )
            var x_piv_inv = 1 / x_piv
            row_perm_inv[pivot] = j
            Ui.append(j)
            Ux.append(x_piv)
            Up.append(len(Ui))
            Li.append(pivot)
            Lx.append(1)
            for s in range(tail, n):
                var i = xi[s]
                if row_perm_inv[i] == n:
                    Li.append(i)
                    Lx.append(x[i] * x_piv_inv)
                x[i] = 0
            Lp.append(len(Li))
        # L's rows were rows of A until all pivots were known
        for p in range(len(Li)):
            Li[p] = row_perm_inv[Li[p]]
        self._Lp = Lp^
        self._Li = Li^
        self._Lx = Lx^
        self._Up = Up^
        self._Ui = Ui^
        self._Ux = Ux^
        self.row_perm = List[Int](length=n, fill=0)
        for i in range(n):
            self.row_perm[row_perm_inv[i]] = i

    def num_rows(self) -> Int:
        """The number of rows.

        Returns:
            `n`.
        """
        return self.n

    def num_cols(self) -> Int:
        """The number of columns.

        Returns:
            `n`.
        """
        return self.n

    def factor_nonzeros(self) -> Int:
        """The entries stored in `L` and `U` together (both diagonals
        included).

        Returns:
            `nnz(L) + nnz(U)`.
        """
        return len(self._Li) + len(self._Ui)

    def _solve_factored(self, b: RealArray, mut out: RealArray):
        """`out = Q U^-1 L^-1 P b`, no refinement."""
        var n = self.n
        var w = List[Float64](length=n, fill=0)
        for k in range(n):
            w[k] = b.unsafe_get(self.row_perm[k])
        for j in range(n):
            var w_j = w[j]
            if w_j == 0:
                continue
            for p in range(self._Lp[j] + 1, self._Lp[j + 1]):
                w[self._Li[p]] -= self._Lx[p] * w_j
        for j in range(n - 1, -1, -1):
            var last = self._Up[j + 1] - 1
            var w_j = w[j] / self._Ux[last]
            w[j] = w_j
            if w_j == 0:
                continue
            for p in range(self._Up[j], last):
                w[self._Ui[p]] -= self._Ux[p] * w_j
        for k in range(n):
            out.unsafe_set(self.perm[k], w[k])

    def solve(self, b: RealArray) raises LinalgError -> RealArray:
        """Solve `A x = b`, or `A X = B` for an `n x m` array `B` (column
        by column).

        After the triangular solves, `refinement_steps` steps of
        `x += F^-1 (b - A x)` correct the rounding.

        Args:
            b: The length-`n` right-hand side, or an `n x m` array of `m`
                right-hand sides (C-contiguous).

        Returns:
            `x`, of `b`'s shape.

        Raises:
            If `b` does not have `n` entries (or rows).
        """
        if b.ndim == 2:
            if b.rows() != self.n:
                raise LinalgError(
                    .shape,
                    String(
                        "SparseLU.solve: B has ",
                        b.rows(),
                        " rows, not ",
                        self.n,
                    ),
                )
            var m = b.cols()
            var X = real_array(self.n, m)
            var bc = real_vector(self.n)
            var xc = real_vector(self.n)
            for c in range(m):
                for i in range(self.n):
                    bc.unsafe_set(i, b.unsafe_get(i * m + c))
                self.apply_into(bc, xc)
                for i in range(self.n):
                    X.unsafe_set(i * m + c, xc.unsafe_get(i))
            return X^
        if b.size != self.n:
            raise LinalgError(
                .shape,
                String(
                    "SparseLU.solve: b has length ", b.size, ", not ", self.n
                ),
            )
        var x = real_vector(self.n)
        self.apply_into(b, x)
        return x^

    def apply_into(self, x: RealArray, mut y: RealArray) raises LinalgError:
        """`y = A^-1 x`, as `solve`.

        Args:
            x: The right-hand side, length `n`.
            y: The solution, overwritten.

        Raises:
            If `x` or `y` does not have length `n`.
        """
        if x.size != self.n or y.size != self.n:
            raise LinalgError(
                .shape,
                String(
                    "SparseLU.solve: vectors of length ",
                    x.size,
                    " and ",
                    y.size,
                    " for n = ",
                    self.n,
                ),
            )
        self._solve_factored(x, y)
        var r = real_vector(self.n)
        var dx = real_vector(self.n)
        for _ in range(self.refinement_steps):
            self._A.apply_into(y, r)
            for i in range(self.n):
                r.unsafe_set(i, x.unsafe_get(i) - r.unsafe_get(i))
            self._solve_factored(r, dx)
            for i in range(self.n):
                y.unsafe_set(i, y.unsafe_get(i) + dx.unsafe_get(i))


def _depth_first_search(
    mut marked: List[Int],
    mark: Int,
    mut xi: List[Int],
    tail: Int,
    Lp: List[Int],
    Li: List[Int],
    row_perm_inv: List[Int],
    j: Int,
    b: Int,
    mut stack: List[Int],
) -> Int:
    """Pushes the rows reachable from row `b` through the first `j` columns
    of `L` (row `i` leads to the rows of column `row_perm_inv[i]`, if it is
    pivotal) onto `xi[:tail]` from the end, in reverse finishing order, and
    returns the new tail. `xi[:head]` is the search path meanwhile, and
    `stack` where each node on it resumes."""
    var t = tail
    var head = 1
    xi[0] = b
    while head > 0:
        var node = xi[head - 1]
        var pnode = row_perm_inv[node]
        var end = 0
        var begin = 0
        if pnode < j:
            begin = Lp[pnode]
            end = Lp[pnode + 1]
        if marked[node] < mark:
            marked[node] = mark
            stack[head - 1] = begin
        var pushed = False
        for ptr in range(stack[head - 1], end):
            var i = Li[ptr]
            if marked[i] == mark:
                continue
            stack[head - 1] = ptr
            xi[head] = i
            head += 1
            pushed = True
            break
        if pushed:
            continue
        head -= 1
        t -= 1
        xi[t] = node
    return t
