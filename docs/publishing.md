# Publishing molina

molina is packaged as a conda package with
[rattler-build](https://rattler-build.prefix.dev/). The recipe is
`conda.recipe/recipe.yaml`. The package installs one file,
`lib/mojo/molina.mojoc`, which Mojo finds without any `-I` flag.

## Dependencies

- `mojo-compiler`, pinned exactly: a `.mojoc` only loads in the compiler
  that built it. molina imports nothing but the standard library, so it
  needs nothing else, not even MAX.

molina's thread pool makes x86-64 Linux futex syscalls
(`molina/parallel.mojo`), so the recipe skips every platform but
linux-64. The modular-community CI also builds for linux-aarch64 and
osx-arm64; skipped platforms aren't failures.

MojoDEC and mogeometry depend on the molina package, pinned exactly
(`molina_version` in their recipes): their `.mojoc` files are compiled
against `molina.mojoc`. So molina goes on modular-community first, and a
new molina build for a new Mojo release comes before theirs.

## Building locally

```sh
rattler-build build --recipe conda.recipe/recipe.yaml \
  -c conda-forge -c https://conda.modular.com/max-nightly
```

This builds the working tree, runs `conda.recipe/test_package.mojo` against
the installed package (a `cg` and a `SparseLDLT` solve, and a loop on the
thread pool), and writes `output/linux-64/molina-<version>-*.conda`.
MojoDEC's and mogeometry's recipes use `-c ../molina/output` to find it
until molina is published.

## The modular-community channel

Community packages live in
[modular/modular-community](https://github.com/modular/modular-community).
Its CI builds every recipe with the channels `conda-forge`,
`https://conda.modular.com/max` and `https://prefix.dev/modular-community`.
It does **not** use `max-nightly`. A recipe that needs a nightly compiler
can't resolve its dependencies there. The CI records the failure, and a
recipe still failing after four weeks is deleted automatically.

molina needs Mojo 1.3, which is only on the nightly channel so far (its
fourth release candidate, 1.3.0rc4, since 2026-12-17), so it can be
submitted once `mojo-compiler 1.3.0` is on the stable `max` channel. Until
then the recipe pins the newest release candidate.

### Submitting

1. Push the release commit to https://github.com/bpr/molina.
2. In a fork of modular-community, copy `conda.recipe/recipe.yaml` and
   `conda.recipe/test_package.mojo` to `recipes/molina/`.
3. In `recipes/molina/recipe.yaml`:
   - replace the `source` entry with
     ```yaml
     source:
       - git: https://github.com/bpr/molina.git
         rev: <full 40-character commit SHA>
     ```
   - set `mojo_version` to the stable release, e.g. `"1.3.0"`.
4. Build it there with the same channels the CI uses:
   ```sh
   rattler-build build --recipe recipes/molina/recipe.yaml \
     -c conda-forge -c https://conda.modular.com/max \
     -c https://prefix.dev/modular-community
   ```
5. Open a pull request.

molina is pure Mojo, so the CodeQL requirement for packages that contain
Python or other languages doesn't apply. (`RealArray.to_numpy` imports
NumPy through Python interop at run time; the package ships no Python.)

### Releasing a new version

Bump `version` in `conda.recipe/recipe.yaml`, `pixi.toml` and
`__version__` in `molina/__init__.mojo`, set `build.number` back to 0, and
update `rev` in the modular-community recipe. To rebuild the same version
for a new Mojo release, change `mojo_version` and increment
`build.number`; then MojoDEC and mogeometry need rebuilds too.
