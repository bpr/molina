# molina

Linear algebra in pure Mojo:

- `RealArray` vectors and dense matrices, and `CSRMatrix`.
- The `LinearOperator` and `Preconditioner` traits.
- Dense pivoted LU, Cholesky, Householder/QL `eigh`, and minimum-norm
  least squares (`CompleteOrthogonalDecomposition`, `lstsq`).
- AMD ordering, and simplicial and supernodal sparse LDLᵀ and Cholesky,
  the supernodal factor parallel; sparse LU with partial pivoting.
- Krylov solvers: `cg`, `minres` and `lsqr`.
- Shift-invert Lanczos (`eigsh`).
- Smoothed-aggregation algebraic multigrid, and subspace corrections that
  carry it to operators it fails on alone.

Its parallel loops run on its own POSIX-threads pool. molina imports
nothing but Mojo's standard library: no MAX. It runs wherever Mojo does:
Linux on x86-64 and ARM, and macOS on Apple silicon.

It was split from [MojoDEC](https://github.com/bpr/MojoDEC), which builds
on it, as do mogeometry and minigrad. The sparse direct solvers port
[faer](https://codeberg.org/sarah-quinones/faer)'s and the multigrid
ports [amgcl](https://github.com/ddemidov/amgcl)'s aggregation; `NOTICE`
has their licenses.

```mojo
from molina import CSRMatrix, cg, jacobi, real_vector_from_list

def main() raises:
    var A = CSRMatrix.from_coo(
        2, 2, [0, 0, 1, 1], [0, 1, 0, 1], [4.0, 1.0, 1.0, 3.0]
    )
    var b = real_vector_from_list([1.0, 2.0])
    var x = cg(A, b, M=jacobi(A), rtol=1e-12).take_x()
```

## Using it from a pixi project

molina needs Mojo 1.3 or 1.4 and is published on
[Mojo Forge](https://prefix.dev/channels/mojo-forge): add
`https://forge.mojolang.org` to `channels` in your project's `pixi.toml`,
then add `molina`:

```toml
[workspace]
channels = [
    "https://conda.modular.com/max",
    "https://forge.mojolang.org",
    "conda-forge",
]
platforms = ["linux-64"]  # or "linux-aarch64", "osx-arm64"

[dependencies]
mojo = ">=1.3.0,<1.5"
molina = "*"
```

Then `from molina import ...` works with no `-I`.

To work on molina and a project that uses it at once, enable
`preview = ["pixi-build"]` in the consumer's `[workspace]` and point the
dependency at your checkout (`molina = { path = "../molina" }`), and
don't commit that. See `docs/publishing.md` for how releases are
published to Mojo Forge.

## Developing

```sh
pixi run test        # tests/test_*.mojo
pixi run package     # build/molina.mojoc
pixi run doc-check   # every public symbol documented (docs/writing-docs.md)
pixi run docs        # API reference in docs/api/
pixi run format
```

`MOLINA_NUM_THREADS=k` caps the parallel loops at k threads, and
`MOLINA_NUM_THREADS=1` runs them serially.

## License

MIT (see `LICENSE`), with the faer, SuiteSparse AMD and amgcl notices in
`NOTICE`.
