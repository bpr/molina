# molina User Guide

molina is a pure-Mojo linear algebra library for sparse and small dense
`Float64` problems. It imports only Mojo's standard library (no MAX, no
Python except for the opt-in `RealArray.to_numpy()`), and runs its
parallel loops on its own POSIX-threads pool.

This guide explains how the pieces fit together and which solver to
reach for. For exact signatures and full parameter lists, generate the
API reference with `pixi run docs` (output in `docs/api/index.md`). For
complete runnable programs, see [`examples/`](../examples/).

## Contents

- [Choosing a solver](#choosing-a-solver)
- [Imports](#imports)
- [Errors](#errors)
- [Vectors and dense arrays](#vectors-and-dense-arrays)
- [Sparse matrices and diagonal operators](#sparse-matrices-and-diagonal-operators)
- [Matrix-free operators and preconditioners](#matrix-free-operators-and-preconditioners)
- [Iterative solvers](#iterative-solvers)
- [Algebraic multigrid](#algebraic-multigrid)
- [Sparse direct solvers](#sparse-direct-solvers)
- [Eigenproblems](#eigenproblems)
- [Small dense linear algebra](#small-dense-linear-algebra)
- [Threads, parallelism, and performance](#threads-parallelism-and-performance)
- [Limitations and what is not here](#limitations-and-what-is-not-here)

---

## Choosing a solver

Start from the structure of your matrix and how big it is:

| Problem | Matrix properties | Recommended solver | Notes |
|---|---|---|---|
| Linear system `A x = b` | Sparse, symmetric positive definite (SPD) | `cg` with `SmoothedAggregation` (or `jacobi`) | Best for large 3D elliptic problems where direct factors fill in |
| Linear system `A x = b` | Sparse, SPD (small/medium, or many right-hand sides) | `SparseCholesky` | Factors once; fast blocked parallel multi-RHS `solve(B)` |
| Linear system `A x = b` | Sparse, symmetric indefinite or saddle point `[[M, B^T], [B, 0]]` | `SparseLDLT` or `minres` | `SparseLDLT` orders zero-diagonal rows last; `minres` needs an SPD `Preconditioner` (e.g. `BlockDiagonal`) |
| Linear system `A x = b` | Sparse, non-symmetric | `SparseLU` (or `spsolve(..., method=DirectMethod.sparse_lu)`) | Threshold partial pivoting; serial simplicial |
| Least squares `min \|\|A x - b\|\|_2` | Sparse, rectangular or rank-deficient | `lsqr` | Returns minimum-norm solution |
| Least squares `min \|\|A x - b\|\|_2` | Small dense, any shape or rank | `lstsq` or `CompleteOrthogonalDecomposition` | Minimum-norm via pivoted QR + RZ |
| Linear system `A x = b` | Small dense (up to a few thousand unknowns) | `molina.dense.solve` or `lu_factor`/`lu_solve` | Partial pivoting; `molina.dense.cholesky` for SPD |
| A few eigenpairs of `K x = lambda M x` | Sparse symmetric `K`, SPD `M` | `eigsh(K, M, nev, sigma=...)` | Shift-invert Lanczos; finds eigenvalues nearest `sigma` |
| All eigenpairs of `K x = lambda M x` or `A x = lambda x` | Small dense (or sparse converted via `.todense()`) | `eigh_generalized` or `molina.dense.eigh` | `O(n^3)`; `eigh_generalized` has a fast `DiagonalOperator` overload |

Direct vs. iterative for sparse SPD systems:

- In **2D** (and on 1D or thin domains), AMD ordering produces very
  little fill, so `SparseCholesky` is often both faster and simpler than
  an iterative solver up to tens or hundreds of thousands of unknowns,
  especially when reusing the factor across multiple right-hand sides.
- In **3D**, Cholesky fill grows as `O(n^(4/3))` and factorization work
  as `O(n^2)`. `SparseCholesky` uses a parallel supernodal factorization
  that handles tens of thousands of unknowns comfortably, while
  `cg(..., M=SmoothedAggregation(A))` scales linearly in memory and
  work per solve for larger grids.
- You can check the exact fill before committing to a factorization with
  `cholesky_nonzeros(A, amd_ordering(A))`.

---

## Imports

The most common types and functions are re-exported at the top level of
`molina`:

```mojo
from molina import (
    BlockDiagonal,
    CSRMatrix,
    CompleteOrthogonalDecomposition,
    DiagonalOperator,
    DirectMethod,
    FactorLayout,
    FillOrdering,
    LinearOperator,
    NullSpace,
    Preconditioner,
    RealArray,
    Relaxation,
    SmoothedAggregation,
    SparseCholesky,
    SparseLDLT,
    SparseLU,
    StopReason,
    amd_ordering,
    axpy,
    cg,
    cholesky_nonzeros,
    dot,
    eigenvalue_range,
    eigh_generalized,
    eigsh,
    jacobi,
    lsqr,
    lstsq,
    minres,
    norm2,
    real_array,
    real_vector,
    real_vector_from_list,
    spsolve,
)
```

Three submodules hold additional routines that are imported directly
when needed:

- `molina.dense`: `solve`, `lu_factor`, `lu_solve`, `det`, `inv`,
  `cholesky`, `eigh`, `tridiagonal_eigenvalues`
- `molina.utils`: `real_array_from_rows`, `probe_vector`, `fget`,
  `fset`, `scaled`
- `molina.parallel`: `parallel_ranges`, `num_chunks`, `max_threads`,
  `chunk_scratch`

---

## Errors

Everything in molina that raises, raises a `LinalgError`: a `message`,
which printing it shows, and a `kind` to handle some failures and not
others.

```mojo
from molina import CSRMatrix, LinalgError, SparseCholesky

def is_positive_definite(A: CSRMatrix) raises LinalgError -> Bool:
    try:
        _ = SparseCholesky(A)
        return True
    except e:
        if e.kind == .not_definite:
            return False
        raise e^
```

| `LinalgErrorKind` | What went wrong |
|---|---|
| `shape` | sizes do not fit, or a matrix that must be square is not |
| `index` | an index is out of range, or given twice |
| `value` | an argument is outside the values it can have |
| `structure` | a sparse matrix's arrays or a permutation are inconsistent |
| `singular` | a matrix is singular, or too close to it to be factored |
| `not_definite` | a matrix that must be positive definite is not |
| `not_symmetric` | a matrix that must be symmetric is not |
| `not_converged` | an eigensolver did not converge in its iterations |
| `external` | Python, or an operator of yours, failed |
| `internal` | a bug in molina |

Later releases can add kinds, so give a `match` on them a `case _`.
`cg`, `minres` and `lsqr` do not raise when they stop early: read
`SolveResult.stop`. A function with plain `raises` can call molina as it
is: a `LinalgError` becomes an `Error` with the same message.

---

## Vectors and dense arrays

`RealArray` is molina's dense container: a C-contiguous `Float64` vector
(`ndim == 1`) or row-major matrix (`ndim == 2`).

### Construction and indexing

```mojo
from molina import RealArray, real_array, real_vector, real_vector_from_list
from molina.utils import real_array_from_rows

var v = RealArray.zeros(4)                         # length-4 zero vector
var u = RealArray.ones(4)                          # length-4 vector of ones
var w = real_vector_from_list([1.0, 2.0, 3.0])     # copies from List
var owned = RealArray(values=[1.0, 2.0, 3.0])      # takes ownership of List

var M = RealArray.zeros(2, 3)                      # 2 x 3 zero matrix
var I = RealArray.identity(3)                      # 3 x 3 identity
var A = real_array_from_rows([[4.0, 1.0], [1.0, 3.0]])
```

Subscripting (`v[i]`, `A[i, j]`) is bounds-checked and may raise. For
unchecked flat access (where element `(i, j)` of an `r x c` matrix lives
at `i * c + j`), use `unsafe_get` / `unsafe_set`, or `fget` / `fset`
from `molina.utils`:

```mojo
var val = A.unsafe_get(1 * A.cols() + 0)
A.unsafe_set(0 * A.cols() + 1, 2.5)
```

### Hot loops and allocation

`RealArray` supports entrywise `+`, `-`, negation, and scalar `*`, which
is convenient for setup and verification, but each operator allocates a
new `RealArray`. In inner loops, prefer in-place operations (`axpy`,
`matvec_into`, `/=`) or loops over `unsafe_get` / `unsafe_set`:

```mojo
from molina import axpy, dot, norm2

axpy(-2.0, v, u)          # u -= 2.0 * v, no allocation
var ip = dot(u, v)
var nrm = norm2(u)
```

### NumPy interop

`a.to_numpy()` returns a `float64` NumPy copy of the same shape through
Mojo's Python interop. NumPy is imported lazily only when `to_numpy()`
is called; the rest of molina never loads Python.

---

## Sparse matrices and diagonal operators

### Building a `CSRMatrix`

`CSRMatrix` stores a `Float64` matrix in canonical compressed sparse row
format: column indices within each row are strictly increasing and
duplicate entries are summed.

The most common way to assemble a sparse matrix (for finite-element
stiffness matrices, finite-difference stencils, or graph Laplacians) is
from coordinate (COO) triplets with `CSRMatrix.from_coo`:

```mojo
from molina import CSRMatrix

var rows = List[Int]()
var cols = List[Int]()
var vals = List[Float64]()

# 1D Dirichlet Laplacian on n interior points
var n = 100
for i in range(n):
    rows.append(i)
    cols.append(i)
    vals.append(2.0)
    if i > 0:
        rows.append(i)
        cols.append(i - 1)
        vals.append(-1.0)
    if i + 1 < n:
        rows.append(i)
        cols.append(i + 1)
        vals.append(-1.0)

var A = CSRMatrix.from_coo(n, n, rows, cols, vals)
```

Duplicate `(row, col)` pairs in `from_coo` are summed automatically, so
element-by-element assembly needs no manual deduplication. Explicit
zeros are retained until you call `A.eliminate_zeros()`.

Other constructors:

- `CSRMatrix.from_csc(nrows, ncols, indptr, indices, data)`: convert
  from CSC arrays.
- `CSRMatrix(nrows, ncols, indptr^, indices^, data^)`: build from raw
  CSR arrays (canonicalized on construction).
- `CSRMatrix.identity(n)` and `CSRMatrix.diag(values)`: identity and
  diagonal sparse matrices; `CSRMatrix(diagonal=list^)` takes ownership
  of a `List[Float64]` directly without copying.
- `CSRMatrix.from_dense(a)`: convert a dense `RealArray` (zeros
  omitted).
- `CSRMatrix(nrows, ncols)`: empty all-zero matrix.

### Block matrices with `bmat`

For coupled or saddle-point systems like `[[M, B^T], [B, 0]]`, assemble
blocks with `CSRMatrix.bmat`. Pass `Optional[CSRMatrix](None)` for zero
blocks. Each block row needs at least one non-`None` block to establish
its height, and each block column needs at least one to establish its
width:

```mojo
var blocks = List[List[Optional[CSRMatrix]]]()
blocks.append([Optional(M.copy()), Optional(B.T())])
blocks.append([Optional(B.copy()), Optional[CSRMatrix](None)])
var K = CSRMatrix.bmat(blocks)
```

### Arithmetic, products, and submatrices

- `A @ B` computes the sparse matrix product; `A @ x` computes the
  matrix-vector product with a 1-D `RealArray`.
- `A.matvec_into(x, y)` overwrites a preallocated `y` with `A @ x`
  without allocating, and parallelizes automatically when
  `A.nnz() >= 1_000_000`.
- `A + B`, `A - B`, `-A`, `A * s`, `s * A`, `A / s`, `A *= s`.
- `A.T()` (alias `A.transpose()`), `A.diagonal()`, `A.to_coo()`,
  `A.todense()`, `A.nnz()`, `A.shape()`, `A.max_abs()`.
- `A.select(rows, cols)`, `A.select_rows(rows)`, `A.select_cols(cols)`
  extract submatrices by index list (columns must be distinct).
- `A.exclude_subset(s)` and `A.restrict_to_subset(s)` return a copy with
  selected rows zeroed out, accepting any type that conforms to the
  `IndexSet` trait (`universe_size()` and `__contains__`). This is
  useful for imposing Dirichlet boundary conditions on a subset of
  degrees of freedom.

### `DiagonalOperator`

When a matrix is diagonal (a lumped mass matrix, row/column scaling, or
Jacobi preconditioner), store it as a `DiagonalOperator` rather than a
`CSRMatrix`:

```mojo
from molina import DiagonalOperator

var D = DiagonalOperator([2.0, 4.0, 8.0])
var Dinv = D.inverse()              # [0.5, 0.25, 0.125]
var y = D @ x                       # elementwise product
var row_scaled = D @ A              # scales each row of CSRMatrix A
var col_scaled = A @ D              # scales each column of CSRMatrix A
var energy = D.inner_product(x, x)  # x^T D x
var nrm = D.norm(x)                 # sqrt(x^T D x)
```

`D @ A` and `A @ D` preserve `A`'s sparsity pattern without a general
sparse matrix-matrix multiply. Use `D.to_csr()` if you need a
`CSRMatrix` (for example, as a block in `CSRMatrix.bmat`).

---

## Matrix-free operators and preconditioners

Iterative solvers (`cg`, `minres`, and `eigenvalue_range`) are generic
over two traits from `molina.operator`:

1. **`LinearOperator`**: requires `num_rows(self) -> Int`,
   `num_cols(self) -> Int`, and
   `apply_into(self, x: RealArray, mut y: RealArray) raises LinalgError`.
   `CSRMatrix`, `DiagonalOperator`, `Identity`, `SparseLDLT`,
   `SparseCholesky`, `SparseLU`, `DenseCholesky`, `SmoothedAggregation`,
   and `BlockDiagonal` all implement `LinearOperator`.
2. **`Preconditioner`**: refines `LinearOperator` with no extra methods.
   Conforming is a promise that the operator is **symmetric positive
   definite (SPD)**. A general `CSRMatrix` intentionally does *not*
   conform, preventing accidental use of a non-symmetric or indefinite
   matrix as a preconditioner.

### Writing a matrix-free operator

If your matrix action is cheap to apply directly (a finite-difference
stencil, a sum of terms, or a block operator you do not want to
assemble), implement `LinearOperator`:

```mojo
from molina import LinalgError, LinearOperator, RealArray, cg, real_vector

struct Stencil1D(LinearOperator, Movable):
    var n: Int

    def __init__(out self, n: Int):
        self.n = n

    def num_rows(self) -> Int:
        return self.n

    def num_cols(self) -> Int:
        return self.n

    def apply_into(self, x: RealArray, mut y: RealArray) raises LinalgError:
        for i in range(self.n):
            var v = 2.0 * x.unsafe_get(i)
            if i > 0:
                v -= x.unsafe_get(i - 1)
            if i + 1 < self.n:
                v -= x.unsafe_get(i + 1)
            y.unsafe_set(i, v)
```

See [`examples/least_squares_and_operators.mojo`](../examples/least_squares_and_operators.mojo)
for a runnable example. The trait's `raises LinalgError` is part of the
signature: an operator that fails for a reason of its own raises
`LinalgError(.external, message)`.

### Built-in preconditioners

- `Identity(n)`: no preconditioning.
- `jacobi(A)`: diagonal preconditioner `diag(1 / |a_ii|)`. The absolute
  value keeps it SPD even for indefinite matrices, so it is safe with
  `minres` (raises if any diagonal entry is zero).
- `SmoothedAggregation(A)`: algebraic multigrid V-cycle for sparse SPD
  operators.
- `SubspaceCorrection(A, subspaces)`: smoothing, and multigrid in subspaces
  that you give, for operators that `SmoothedAggregation` alone fails on (see
  [Subspace corrections](#subspace-corrections)).
- `SparseCholesky(A)`: exact sparse SPD inverse (`A^-1`), useful as a
  block inside `BlockDiagonal`.
- `DenseCholesky(A)`: exact dense SPD inverse for small problems (at
  most a few thousand unknowns), handy when prototyping block
  preconditioners.
- `BlockDiagonal(P1^, P2^)`: applies `P1` to the first `P1.num_rows()`
  entries and `P2` to the rest, for `2 x 2` saddle-point systems.

---

## Iterative solvers

### `cg` (symmetric positive definite)

Use `cg` for symmetric positive (semi)definite `A x = b`:

```mojo
var res = cg(A, b, M=jacobi(A), rtol=1e-10)
if not res.converged():
    print("cg stopped:", res.stop, "after", res.iterations, "iterations")
var x = res^.take_x()
```

- **Stopping criterion**: `||b - A x||_2 <= max(rtol * ||b||_2, atol)`
  (defaults: `rtol=1e-5`, `atol=0`, `maxiter=10 * n`).
- **Symmetry check**: both `cg` and `minres` check symmetry using two
  probe products and raise if `A` is not symmetric.
- **Breakdown**: if `p^T A p <= 0` (indefinite `A`) or `r^T M r < 0`
  (non-SPD `M`), the solver stops early with `res.stop == StopReason.breakdown`.
- **Starting guess**: pass `x0=guess`. The stopping threshold stays
  relative to `||b||_2`, so a good starting guess reduces iterations.
- **Result ownership**: `res^.take_x()` consumes `SolveResult` and moves
  the solution vector out without copying, so inspect `res.converged()`,
  `res.iterations`, `res.residual_norm`, or `res.ritz_values` before
  calling it.

### `minres` (symmetric indefinite)

Use `minres` when `A` is symmetric but has eigenvalues of both signs
(for example, a saddle-point system `[[M, B^T], [B, 0]]`):

```mojo
var P = BlockDiagonal(SparseCholesky(M), SparseCholesky(S))
var res = minres(K, b, M=P, rtol=1e-10)
var x = res^.take_x()
```

Note two differences from `cg`:

1. Even when `K` is indefinite, the preconditioner `M` **must be
   symmetric positive definite** — it approximates the inverse of `K` in
   magnitude, not sign.
2. With a preconditioner, `minres` minimizes and tests the residual in
   the `M`-norm `sqrt(r^T M r)`. The returned `res.residual_norm` is
   still the recomputed Euclidean residual `||b - A x||_2`.

See [`examples/saddle_point.mojo`](../examples/saddle_point.mojo).

### Singular systems and `NullSpace`

A Neumann Laplacian or closed-surface operator is singular: constant
vectors lie in its kernel. Passing the kernel via `nullspace=` causes
`cg` and `minres` to project it out of `b`, `x0`, and every
preconditioned residual or Lanczos vector:

```mojo
var ns = NullSpace.constants(A.num_rows())
var res = cg(A, b, M=jacobi(A), nullspace=ns, rtol=1e-10)
```

This does two things:

1. An inconsistent right-hand side is projected onto the range of `A`,
   giving the minimum-Euclidean-norm least-squares solution.
2. Preconditioners cannot reintroduce kernel drift that rounding would
   otherwise amplify.

For a multi-dimensional kernel, pass a list of spanning vectors to
`NullSpace(vectors)` (they need not be orthogonal; molina
orthonormalizes them with modified Gram-Schmidt twice). The solver
verifies that each basis vector actually lies in `A`'s kernel and raises
if not. `NullSpace` is reference-counted behind an `ArcPointer`, so
copying it is cheap.

### Estimating extreme eigenvalues with `ritz=True` and `eigenvalue_range`

Passing `ritz=True` to `cg` or `minres` populates `res.ritz_values` with
the eigenvalues (ascending) of the Lanczos tridiagonal built during the
solve — inner bounds on the spectrum of `M A`.

To estimate the extreme eigenvalues of an SPD operator quickly (for
example, to set a time step or Chebyshev bounds), call
`eigenvalue_range`:

```mojo
var lam = eigenvalue_range(A, M=jacobi(A), steps=10)
var upper_bound = 1.1 * lam.highest
```

`lam.lowest` and `lam.highest` lie inside the spectrum
(`lowest >= lambda_min`, `highest <= lambda_max`); `highest` converges
fast, so multiplying by a modest safety factor (like `1.1`) gives a
reliable upper bound.

### Sparse least squares with `lsqr`

For rectangular or rank-deficient sparse systems `min ||A x - b||_2`,
use `lsqr` (Paige and Saunders):

```mojo
var res = lsqr(A, b, atol=1e-10, btol=1e-10)
print("||r|| =", res.residual_norm)
if case .some(nr) = res.normal_residual_norm:
    print("||A^T r|| =", nr)
var x = res^.take_x()
```

For an inconsistent overdetermined system, `||r||` does not go to zero;
convergence means the normal residual `||A^T r||` has become small
relative to `atol`. When `A` is underdetermined or rank-deficient,
`lsqr` finds the minimum-norm least-squares solution.

---

## Algebraic multigrid

For large sparse SPD elliptic operators (Poisson, elasticity, screened
Laplacians), Jacobi-preconditioned CG needs `O(1/h)` iterations —
doubling every time you halve the grid spacing. `SmoothedAggregation`
builds a multigrid hierarchy directly from `A` and applies one symmetric
V-cycle as a `Preconditioner` for `cg`:

```mojo
var amg = SmoothedAggregation(A)
print("levels:", amg.num_levels(), "sizes:", amg.level_sizes())
print("operator complexity:", amg.operator_complexity())
var res = cg(A, b, M=amg, rtol=1e-10)
```

With AMG, iteration counts stay nearly constant as the mesh is refined.

### Options

- `relaxation`: `Relaxation.chebyshev` (default) or
  `Relaxation.gauss_seidel`. Chebyshev uses a polynomial smoother in
  `D^-1 A` on `[0.1, 1.1] * lambda_max` (estimated via
  `eigenvalue_range`), which runs in parallel through `CSRMatrix`'s
  matvec. Symmetric Gauss-Seidel is serial but can require slightly
  fewer CG iterations on small/medium problems.
- `degree` (default `2`): Chebyshev polynomial degree (matrix-vector
  products per sweep).
- `sweeps` (default `1`): smoother applications before and after each
  coarse-grid correction.
- `strength` (default `0.08`): strong-connection threshold (`a_ij^2 >
  strength^2 * a_ii * a_jj`), halved on each coarser level (matching
  amgcl).
- `coarse_size` (default `1000`): coarsen until the grid has at most
  this many unknowns, then factor directly with `SparseCholesky` (or
  regularized `SparseLDLT` if singular).
- `max_levels` (default `25`): cap on hierarchy depth.

For a singular SPD matrix such as a Neumann Laplacian (rows sum to
zero), `SmoothedAggregation` preserves constants and regularizes the
coarsest factor automatically; pass `nullspace=NullSpace.constants(n)`
to `cg`.

See [`examples/poisson_amg_cg.mojo`](../examples/poisson_amg_cg.mojo).

### Subspace corrections

Smoothed aggregation is built for matrices like a scalar Laplacian, whose
smooth errors are locally constant. Where the errors that a smoother leaves
look different, but you know a sparse matrix `P` whose range contains them,
correct them there:

```mojo
var spaces = List[Subspace]()
spaces.append(Subspace(P, A))                    # by multigrid on P^T A P
spaces.append(Subspace(Q, A, solver=.smoother))  # by one smoothing step
var M = SubspaceCorrection(A, spaces^)
var res = cg(A, b, M=M, rtol=1e-10)
```

One application smooths, corrects from each subspace in turn, the last one
once, then from the others in reverse, and smooths again. That order keeps it
symmetric positive definite. Columns of `P` that `A` maps to nothing but
rounding errors are dropped.

If part of `A` vanishes on the range of `P`, pass `Subspace` the rest of `A`:
the product is the same, without the rounding errors of the cancellation.

[MojoDEC](https://github.com/bpr/MojoDEC)'s `auxiliary_space` builds
preconditioners for edge and face elements (AMS, ADS) this way.

---

## Sparse direct solvers

### `SparseCholesky` (SPD)

For symmetric positive definite matrices, `SparseCholesky` factors
`P A P^T = L D L^T` and rejects any non-positive pivot:

```mojo
var F = SparseCholesky(A)
var x = F.solve(b)
```

`SparseCholesky` is a `Preconditioner` (so it can be passed directly to
`cg`, `minres`, or `BlockDiagonal`) and stores no copy of `A` for
refinement since Cholesky is backward stable.

### `SparseLDLT` (symmetric indefinite and saddle-point)

For general symmetric matrices — including indefinite saddle-point
systems `[[M, B^T], [B, 0]]` — use `SparseLDLT`:

```mojo
var F = SparseLDLT(K)
var x = F.solve(b)
print("inertia:", F.inertia(), "nnz(L):", F.factor_nonzeros(), "layout:", F.layout)
```

Key behaviors:

- **Symmetry**: `A` must store both triangles and be symmetric within
  `1e-12 * A.max_abs()`.
- **Zero-diagonal rows ordered last**: `amd_ordering(A)` treats rows
  with an absent or zero diagonal as dense and orders them last. In a
  saddle-point matrix `[[M, B^T], [B, 0]]` with definite `M` and
  full-rank `B`, the constraint block is eliminated from the nonsingular
  Schur complement `-B M^-1 B^T`, so unpivoted `LDL^T` succeeds.
- **Iterative refinement**: because unpivoted indefinite factorizations
  are not backward stable on their own, `SparseLDLT.solve` performs
  `refinement_steps=1` step of `x += F^-1 (b - A x)` by default against
  a stored copy of `A`, restoring machine-precision backward error. Set
  `refinement_steps=0` for bare triangular solves.
- **Dynamic regularization**: if an indefinite matrix has a zero or
  tiny pivot under its ordering, pass `regularization=delta` (typically
  around `sqrt(eps)` times the scale of `A`'s entries, e.g. `1e-8`) and
  optionally `signs=` (`+1` or `-1` per row of `A`), together with
  `refinement_steps=2` or `3`. `F.num_regularized` reports how many
  pivots were adjusted.
- **Inertia**: `F.inertia()` returns `Inertia(positive, negative)` — the
  eigenvalue sign counts of `A` by Sylvester's law of inertia.

### Fill ordering and checking fill in advance

Both `SparseLDLT` and `SparseCholesky` default to
`ordering=FillOrdering.amd` (`amd_ordering`). You can compute the
ordering once and check how large `L` will be before doing any numeric
work:

```mojo
var perm = amd_ordering(A)
var nnz_l = cholesky_nonzeros(A, perm)
if nnz_l <= 10 * A.nnz():
    var F = SparseCholesky(A, perm=perm^)
```

`cholesky_nonzeros` runs only the symbolic elimination-tree analysis
(roughly the cost of reading `A`).

### Simplicial vs. supernodal layout

`layout=FactorLayout.auto` (the default) chooses between:

- `FactorLayout.simplicial`: column-by-column sparse factorization
  (serial). Best for 1D/2D graphs and smaller matrices.
- `FactorLayout.supernodal`: groups columns sharing a sparsity pattern
  into dense panels and factors them with tiled dense kernels in
  parallel across physical cores. Chosen automatically when the symbolic
  analysis estimates more than 20 flops per entry of `L` (typical of 3D
  meshes and larger 2D grids).

Simplicial and supernodal results agree to rounding (differing in the
last bits due to summation order).

### Multiple right-hand sides

Both `SparseLDLT.solve(B)` and `SparseCholesky.solve(B)` accept an
`n x m` `RealArray` `B` as well as a length-`n` vector:

```mojo
var X = F.solve(B)   # B is n x m, X is n x m
```

For multiple right-hand sides, each supernode is loaded once for a block
of columns and column blocks are distributed across physical cores,
giving large speedups over solving one vector at a time while producing
the exact same bits per column.

### `SparseLU` (non-symmetric)

For non-symmetric sparse systems (convection-diffusion, advection,
non-symmetric coupling), use `SparseLU`:

```mojo
var F = SparseLU(A)
var x = F.solve(b)
```

`SparseLU` computes `P A Q = L U` where `Q` is AMD on the pattern of
`A + A^T` (`ordering=FillOrdering.amd`, or a custom `perm=`) and `P` is
chosen by threshold partial pivoting:

- `pivot_threshold=0.1` (default): prefers the diagonal entry `Q[j]`
  when its magnitude is at least `0.1` times the largest candidate in
  the column, preserving AMD's fill on diagonally dominant matrices.
  Set `pivot_threshold=1.0` for strict partial pivoting (always the
  largest entry).
- `refinement_steps=1` (default): iterative refinement against `A`.
- Currently simplicial and serial only. `F.solve(B)` accepts `n x m`
  arrays (solved column by column).

### Convenience one-shot `spsolve`

If you only need a single solve and do not want to keep the factor:

```mojo
var x1 = spsolve(A, b)                                   # DirectMethod.dense_lu (default)
var x2 = spsolve(A, b, method=DirectMethod.sparse_ldlt)  # symmetric sparse
var x3 = spsolve(A, b, method=DirectMethod.sparse_lu)    # general sparse
```

Note that `spsolve`'s default is `DirectMethod.dense_lu` (copies `A` to
a dense matrix), which is only appropriate for small systems (up to a
few thousand unknowns). For larger sparse systems, pass
`DirectMethod.sparse_ldlt` or `DirectMethod.sparse_lu`, or construct
`SparseCholesky` / `SparseLDLT` / `SparseLU` directly.

See [`examples/sparse_direct.mojo`](../examples/sparse_direct.mojo).

---

## Eigenproblems

### Sparse shift-invert Lanczos (`eigsh`)

`eigsh(K, M, nev, sigma=s)` computes the `nev` eigenpairs of
`K x = lambda M x` whose eigenvalues are closest to `sigma`, where `K`
is sparse symmetric and `M` is SPD (`CSRMatrix` or `DiagonalOperator`):

```mojo
# 6 smallest eigenvalues of a singular Neumann Laplacian (0 is an eigenvalue,
# so place sigma slightly below 0 so K - sigma M is nonsingular)
var eig = eigsh(K, M, 6, sigma=-0.1)
var eta = eig.residuals(K, M)
```

- **Standard eigenproblem `K x = lambda x`**: pass
  `M=CSRMatrix.identity(n)` or `M=DiagonalOperator.identity(n)`.
- **Choosing `sigma`**: `eigsh` factors `K - sigma M` once with
  `SparseLDLT`, so `sigma` must not equal an eigenvalue (otherwise
  `K - sigma M` is singular). Any other real shift works, including
  shifts inside the interior of the spectrum.
- **Multiple eigenvalues**: single-vector Lanczos can miss copies of a
  repeated eigenvalue; `eigsh` automatically locks converged pairs and
  searches their `M`-orthogonal complement to find all multiplicities.
- **Deflating a known subspace (`deflate=G`)**: pass a full-column-rank
  `n x p` `CSRMatrix` `G` (for example, discrete gradients when solving
  a curl-curl eigenproblem) to constrain eigenvectors to be
  `M`-orthogonal to `range(G)`. `G^T M G` is factored once with
  `SparseCholesky`.
- **Verifying accuracy**: `eig.residuals(K, M)` returns the normwise
  backward error `||K x - lambda M x|| / ((||K|| + |lambda| ||M||) ||x||)`
  for each eigenpair. Values near machine epsilon (say `< 1e-13`)
  confirm reliable convergence.
- **Reading eigenvectors**: `eig.values` has length `nev` (ascending),
  and `eig.vectors` is `n x nev` (column `j` belongs to `eig.values[j]`
  and is `M`-orthonormal).

See [`examples/eigenvalues.mojo`](../examples/eigenvalues.mojo).

### Small dense eigenproblems

For small matrices where you want the full spectrum:

- `molina.dense.eigh(A)`: all eigenpairs of a dense symmetric matrix
  `A` (Householder tridiagonalization + implicit QL, `O(n^3)`).
- `eigh_generalized(K, M)`: all eigenpairs of `K x = lambda M x` for
  dense symmetric `K` and either dense SPD `M` or a `DiagonalOperator`
  `M` (the diagonal overload avoids dense Cholesky, reducing the
  transformation to `O(n^2)`).
- `molina.dense.tridiagonal_eigenvalues(diag, off_diag)`: eigenvalues
  only of a symmetric tridiagonal matrix in `O(n^2)`.

---

## Small dense linear algebra

`molina.dense` provides self-contained dense routines on `RealArray` for
small problems (local element matrices, coarse operators, small
projections):

- **Square linear systems**: `dense.solve(A, B)` (1-D vector or 2-D
  `n x m` matrix `B`), or `var F = dense.lu_factor(A)` followed by
  `dense.lu_solve(F, B)` when reusing the factors. Also `dense.det(A)`
  and `dense.inv(A)`.
- **SPD systems**: `dense.cholesky(A)` returns lower-triangular `L` with
  `A = L L^T`.
- **Least squares of any rank**: `lstsq(A, b)` or
  `CompleteOrthogonalDecomposition(A)` computes the minimum-norm
  solution of `min ||A x - b||_2` using Householder QR with column
  pivoting and RZ reduction for rank-deficient matrices:

```mojo
from molina import CompleteOrthogonalDecomposition, lstsq

var cod = CompleteOrthogonalDecomposition(A)
var x = cod.solve(b)
print("numerical rank:", cod.rank)
```

The default rank threshold is `eps * min(m, n)` times the largest
diagonal entry of `R`; pass `threshold=...` to override it.

---

## Threads, parallelism, and performance

### Thread pool and `MOLINA_NUM_THREADS`

molina runs parallel loops on its own persistent POSIX-threads pool
(`molina.parallel`). Workers are spawned on first use, spin briefly
(100 microseconds) between loops so consecutive calls have 1–3
microsecond overhead, and then sleep on a condition variable.

Control thread count with the environment variable `MOLINA_NUM_THREADS`:

```sh
MOLINA_NUM_THREADS=1 mojo run -I . my_program.mojo   # force serial execution
MOLINA_NUM_THREADS=4 mojo run -I . my_program.mojo   # cap at 4 threads
```

### What runs in parallel

- **`CSRMatrix.matvec_into`** (and therefore `A @ x`, `cg`, `minres`,
  and `SmoothedAggregation`'s Chebyshev smoother): runs on physical
  cores when `A.nnz() >= 1_000_000` (`molina.sparse.parallel_nnz`).
- **Supernodal `SparseLDLT` / `SparseCholesky` factorization**: runs on
  physical cores above 5 million multiply-adds.
- **Multi-RHS `SparseLDLT.solve(B)` / `SparseCholesky.solve(B)`**:
  distributes column blocks across physical cores once total solve work
  exceeds 4 million operations.

Every parallel path is designed so that its floating-point result
matches serial execution **bit for bit** at every thread count.

### Custom parallel loops

You can use molina's thread pool in your own code via
`molina.parallel.parallel_ranges`:

```mojo
from molina.parallel import chunk_scratch, parallel_ranges

var out = List[Float64](length=n, fill=0.0)
var ptr = out.unsafe_ptr()

def body(chunk: Int, lo: Int, hi: Int) {ptr}:
    for i in range(lo, hi):
        ptr.unsafe_offset(i)[] = Float64(i) * 2.0

parallel_ranges(n, 50_000, body, memory_bound=True)
```

Rules for `parallel_ranges` bodies:

- The body must not `raise` (record errors per chunk index and raise
  after `parallel_ranges` returns).
- Chunks must write to disjoint memory.
- For per-chunk scratch buffers written in inner loops, allocate with
  `chunk_scratch(length, fill)` rather than a plain `List` to avoid
  false sharing across cache lines.
- Pass `memory_bound=True` for bandwidth-limited loops (one chunk per
  physical core); leave it `False` for compute-bound loops (one chunk
  per logical core).

### Release builds and representative timings

When compiling from source with `mojo run` or `mojo build`, pass
`-D ASSERT=none` to strip `debug_assert` bounds checks (the `pixi run
test-release` task tests with this flag). Note that `mojo precompile`
does not accept `-D ASSERT=none`.

To give a rough sense of scale (measured on an 8-core Intel i7-10875H):

- **3D 30×30×30 grid (27k unknowns), supernodal `SparseLDLT` /
  `SparseCholesky`**: supernodal factorization is 3–7× faster than
  simplicial on 1 thread and roughly 4× faster again on 8 cores.
  Solving 64 right-hand sides (no refinement) takes ~915 ms as 64
  separate solves, ~304 ms as one batched `solve(B)` on 1 thread, and
  ~53 ms on 8 cores.
- **2D 200×200 convection-diffusion grid (40k unknowns)**: simplicial
  serial `SparseLU` takes ~260 ms, compared to ~35 ms for the supernodal
  `SparseLDLT` of the symmetric part.

---

## Limitations and what is not here

molina is intentionally focused and compact. Current boundaries:

- **Precision and scalars**: `Float64` real numbers only. There is no
  `Float32` support and no complex arithmetic.
- **Platform**: Linux on x86-64 and ARM, and macOS on Apple silicon, from
  one source.
- **Hardware**: CPU only; there are no GPU kernels.
- **Dense scale**: `molina.dense` is pure Mojo written for small
  problems (tens to a few thousand unknowns). It is not a replacement
  for blocked BLAS/LAPACK on large dense matrices.
- **Matrix sizes**: `RealArray(rows, cols, ...)` and
  `RealArray.zeros(rows, cols)` do not check that `rows * cols` fits in an
  `Int`. `RealArray.zeros(2**32, 2**32)` has size 0, and reading an entry
  crashes.
- **Not implemented**:
  - Singular value decomposition (SVD)
  - General non-symmetric eigensolvers (Arnoldi / Schur)
  - Non-symmetric Krylov solvers (`gmres`, `bicgstab`)
  - Incomplete factorizations (ILU, IC)
  - Supernodal or parallel `SparseLU`
  - Distributed-memory (MPI) parallelism
