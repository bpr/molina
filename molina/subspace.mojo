# ===----------------------------------------------------------------------=== #
# molina: linear algebra in Mojo (sparse and dense matrices, direct and
# iterative solvers, eigensolvers, multigrid), split from MojoDEC.
# ===----------------------------------------------------------------------=== #
# Written from the published mathematics: J. Xu, "Iterative methods by space
# decomposition and subspace correction", SIAM Review 34(4), 1992, and R.
# Hiptmair and J. Xu, "Nodal auxiliary space preconditioning in H(curl) and
# H(div) spaces", SIAM J. Numer. Anal. 45(6), 2007.
# ===----------------------------------------------------------------------=== #
"""
Subspace corrections (`molina.subspace`).
=========================================
`SubspaceCorrection(A, subspaces)` preconditions a sparse symmetric positive
definite matrix by a smoother and corrections from subspaces that the caller
chooses: the errors the smoother leaves, where algebraic multigrid would not
find them by itself.

Each `Subspace` is the range of a sparse matrix `P`, and its correction solves
with `P^T A P` approximately, by one `SmoothedAggregation` V-cycle or one
smoothing step. Auxiliary-space preconditioners such as AMS and ADS, for edge
and face elements, are built this way; MojoDEC's `auxiliary_space` supplies
their subspaces for discrete differential forms.

```mojo
var spaces = List[Subspace]()
spaces.append(Subspace(P, A))         # solved by algebraic multigrid
var M = SubspaceCorrection(A, spaces^)
var res = cg(A, b, M=M, rtol=1e-10)
```
"""

from std.math import isfinite

from molina.amg import (
    Relaxation,
    SmoothedAggregation,
    _chebyshev,
    _gauss_seidel,
    _lambda_max,
    _residual,
)
from molina.errors import LinalgError
from molina.operator import Preconditioner
from molina.sparse import CSRMatrix
from molina.utils import RealArray, real_vector


comptime _NEGLIGIBLE = 1e-13
"""A column of `P` is dropped when its energy is below this times what it would
be without cancellation: `A` maps it to rounding errors."""


enum SubspaceSolver(Equatable, ImplicitlyCopyable, Writable):
    """Chooses how a `Subspace` solves with its Galerkin matrix."""

    case multigrid
    """One `SmoothedAggregation` V-cycle, for a matrix like a 0-form
    Laplacian; exact for at most 1000 unknowns."""
    case smoother
    """One smoothing step, for a subspace that has only oscillatory errors
    left to correct."""


struct _Smoother(Movable):
    """One smoothing step for a matrix with a positive diagonal."""

    var relaxation: Relaxation
    var degree: Int
    var dinv: RealArray
    var lam: Float64

    def __init__(
        out self, A: CSRMatrix, relaxation: Relaxation, degree: Int
    ) raises LinalgError:
        var diag = A.diagonal()
        for i in range(diag.size):
            var d = diag.unsafe_get(i)
            if not (d > 0) or not isfinite(d):
                raise LinalgError(
                    .not_definite,
                    (
                        t"SubspaceCorrection: diagonal entry {i} is {d}; the"
                        t" matrix must be positive definite"
                    ),
                )
        self.lam = 0
        if relaxation == Relaxation.chebyshev and diag.size > 0:
            self.lam = _lambda_max(A, diag)
        for i in range(diag.size):
            diag.unsafe_set(i, 1 / diag.unsafe_get(i))
        self.dinv = diag^
        self.relaxation = relaxation
        self.degree = degree

    def smooth(
        self, A: CSRMatrix, b: RealArray, mut x: RealArray, *, forward: Bool
    ) raises LinalgError:
        """Improves `x` for `A x = b`. A forward and a backward step are each
        other's adjoints."""
        if self.relaxation == Relaxation.gauss_seidel:
            _gauss_seidel(A, self.dinv, b, x, forward=forward)
        else:
            _chebyshev(A, self.dinv, self.lam, b, x, self.degree)


struct Subspace(Movable):
    """The range of a sparse matrix `P`, and an approximate solver there.

    The solver is for the Galerkin matrix `P^T A P`. A column of `P` that `A`
    maps to nothing but rounding errors cannot correct anything, and is
    dropped; a zero column, for example.
    """

    var P: CSRMatrix
    """The map from the subspace's coordinates, without the dropped columns."""
    var R: CSRMatrix
    """The transpose of `P`."""
    var A: CSRMatrix
    """The Galerkin matrix `P^T A P`."""
    var solver: SubspaceSolver
    """How the corrections are solved for."""
    var _amg: Optional[SmoothedAggregation]
    var _smoother: Optional[_Smoother]

    def __init__(
        out self,
        P: CSRMatrix,
        A: CSRMatrix,
        *,
        solver: SubspaceSolver = .multigrid,
        relaxation: Relaxation = Relaxation.chebyshev,
        degree: Int = 2,
    ) raises LinalgError:
        """Forms `P^T A P` and prepares its solver.

        When some terms of the system's matrix vanish on the range of `P`,
        pass `A` without them. The product is the same, but free of the
        rounding errors of their cancellation, which can drown a small rest.

        Args:
            P: An `n x m` matrix, whose columns span the subspace.
            A: The `n x n` symmetric positive semidefinite matrix of the
                system, or one that agrees with it on the range of `P`.
            solver: `SubspaceSolver.multigrid` or `.smoother`.
            relaxation: The smoother, of the multigrid too.
            degree: The degree of a Chebyshev smoother.

        Raises:
            LinalgError: If the sizes do not fit, `degree` is not positive, or
                a diagonal entry of `P^T A P` is negative or not finite.
        """
        if A.nrows != A.ncols or P.nrows != A.nrows:
            raise LinalgError(
                .shape,
                (
                    t"Subspace: P is {P.nrows} x {P.ncols} for a matrix that is"
                    t" {A.nrows} x {A.ncols}"
                ),
            )
        if degree < 1:
            raise LinalgError(.value, "Subspace: degree must be positive")
        var kept = P.copy()
        var transposed = kept.transpose()
        var galerkin = _symmetric_part(transposed @ (A @ kept))
        var columns = _effective_columns(kept, A, galerkin)
        if len(columns) < kept.ncols:
            kept = kept.select_cols(columns)
            transposed = kept.transpose()
            galerkin = galerkin.select(columns, columns)
        self.P = kept^
        self.R = transposed^
        self.solver = solver
        self._amg = None
        self._smoother = None
        if solver == .multigrid:
            self._amg = SmoothedAggregation(
                galerkin, relaxation=relaxation, degree=degree
            )
        else:
            self._smoother = _Smoother(galerkin, relaxation, degree)
        self.A = galerkin^

    def size(self) -> Int:
        """The number of columns of `P` in use.

        Returns:
            The subspace's unknowns; 0 if every column was dropped.
        """
        return self.A.nrows

    def _correct(
        self, r: RealArray, mut x: RealArray, *, forward: Bool
    ) raises LinalgError:
        """`x += P B P^T r`, with `B` the approximate inverse."""
        var rs = self.R @ r
        var e = real_vector(rs.size)
        if case .some(ref amg) = self._amg:
            amg.apply_into(rs, e)
        elif case .some(ref smoother) = self._smoother:
            smoother.smooth(self.A, rs, e, forward=forward)
        var dx = self.P @ e
        for i in range(x.size):
            x.unsafe_set(i, x.unsafe_get(i) + dx.unsafe_get(i))


def _symmetric_part(A: CSRMatrix) raises LinalgError -> CSRMatrix:
    """`(A + A^T) / 2`: a triple product is symmetric only up to rounding,
    which cancellation can make large beside its entries."""
    return (A + A.transpose()) * 0.5


def _effective_columns(
    P: CSRMatrix, A: CSRMatrix, galerkin: CSRMatrix
) raises LinalgError -> List[Int]:
    """The columns `p` of `P` with an energy `p^T A p` above the rounding
    errors of computing it, for which `sum_i p_i^2 a_ii` is the scale."""
    var energy = galerkin.diagonal()
    var diag = A.diagonal()
    var scale = List[Float64](length=P.ncols, fill=0)
    for i in range(P.nrows):
        for t in range(P.indptr[i], P.indptr[i + 1]):
            scale[P.indices[t]] += P.data[t] * P.data[t] * diag.unsafe_get(i)
    var out = List[Int]()
    for j in range(P.ncols):
        var e = energy.unsafe_get(j)
        if abs(e) <= _NEGLIGIBLE * abs(scale[j]):
            continue
        if not (e > 0) or not isfinite(e):
            raise LinalgError(
                .not_definite,
                (
                    t"Subspace: the energy of column {j} is {e}; the matrix"
                    t" must be positive semidefinite"
                ),
            )
        out.append(j)
    return out^


struct SubspaceCorrection(Movable, Preconditioner):
    """Smoothing and corrections from subspaces, one after another: a
    `Preconditioner` for a sparse symmetric positive definite matrix.

    One application starts from zero and takes a smoothing step for `A`, then
    a correction from each subspace in turn, the last one once, then from the
    others in reverse, and a smoothing step again. Each step starts from the
    residual that the ones before it left. The order makes the whole symmetric,
    as `cg` needs.

    CG converges in few iterations when every vector is a sum of an
    oscillatory part, which the smoother handles, and parts in the subspaces
    whose energies add up to little more than its own. What no subspace
    reaches costs an iteration or so per dimension.

    Put the subspace that costs most last, since it is applied only once.

    Adding all the corrections to one residual, between the two smoothing
    steps, is cheaper, but may not be positive definite: subspaces that
    overlap correct the same error several times.
    """

    var A: CSRMatrix
    """The system's matrix."""
    var subspaces: List[Subspace]
    """The subspaces, in the order of their corrections."""
    var _smoother: _Smoother

    def __init__(
        out self,
        A: CSRMatrix,
        var subspaces: List[Subspace],
        *,
        relaxation: Relaxation = Relaxation.chebyshev,
        degree: Int = 2,
    ) raises LinalgError:
        """Combines subspaces; those of size 0 are left out.

        Args:
            A: An `n x n` symmetric positive (semi)definite matrix with a
                positive diagonal.
            subspaces: The subspaces, with maps into `R^n`.
            relaxation: The smoother: `Relaxation.chebyshev` or
                `.gauss_seidel`.
            degree: The degree of a Chebyshev smoother.

        Raises:
            LinalgError: If the sizes do not fit, `degree` is not positive, or
                a diagonal entry of `A` is not positive.
        """
        if A.nrows != A.ncols:
            raise LinalgError(
                .shape,
                t"SubspaceCorrection: the matrix is {A.nrows} x {A.ncols}",
            )
        if degree < 1:
            raise LinalgError(
                .value, "SubspaceCorrection: degree must be positive"
            )
        for i in range(len(subspaces)):
            if subspaces[i].P.nrows != A.nrows:
                raise LinalgError(
                    .shape,
                    (
                        t"SubspaceCorrection: subspace {i} maps into vectors of"
                        t" length {subspaces[i].P.nrows}, not {A.nrows}"
                    ),
                )
        self._smoother = _Smoother(A, relaxation, degree)
        self.A = A.copy()
        var used = List[Subspace]()
        for var subspace in subspaces^:
            if subspace.size() > 0:
                used.append(subspace^)
        self.subspaces = used^

    def num_rows(self) -> Int:
        """The number of rows.

        Returns:
            `n`.
        """
        return self.A.nrows

    def num_cols(self) -> Int:
        """The number of columns.

        Returns:
            `n`.
        """
        return self.A.nrows

    def apply_into(self, x: RealArray, mut y: RealArray) raises LinalgError:
        """`y = B x`, one symmetric sweep from a zero guess.

        Args:
            x: The residual, length `n`.
            y: The correction, overwritten.

        Raises:
            LinalgError: If `x` or `y` does not have length `n`.
        """
        var n = self.num_rows()
        if x.size != n or y.size != n:
            raise LinalgError(
                .shape,
                (
                    t"SubspaceCorrection: vectors of length {x.size} and"
                    t" {y.size} for n = {n}"
                ),
            )
        var z = real_vector(n)
        self._smoother.smooth(self.A, x, z, forward=True)
        var m = len(self.subspaces)
        for i in range(m):
            self._correct(i, x, z, forward=True)
        # a V-cycle is symmetric by itself, a forward smoothing step only
        # with the backward one
        var last = m - 1
        if m > 0 and self.subspaces[last].solver == .multigrid:
            last -= 1
        for i in range(last, -1, -1):
            self._correct(i, x, z, forward=False)
        self._smoother.smooth(self.A, x, z, forward=False)
        y = z^

    def _correct(
        self, i: Int, b: RealArray, mut z: RealArray, *, forward: Bool
    ) raises LinalgError:
        var r = _residual(self.A, z, b)
        self.subspaces[i]._correct(r, z, forward=forward)
