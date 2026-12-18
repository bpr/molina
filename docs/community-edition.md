# Submitting molina to modular-community

Wait until Mojo 1.3.0 is released. The modular-community CI builds only
against the stable channel (`https://conda.modular.com/max`), never
`max-nightly`, and molina needs Mojo 1.3. A recipe that fails CI is
deleted automatically after four weeks.

To check whether 1.3.0 is out:

```sh
pixi search -c https://conda.modular.com/max mojo-compiler
```

Status as of 2026-12-17: the stable channel has 1.2.0; the nightly channel
has 1.3.0rc4, which `pixi.toml` and the recipe pin. The recipe builds and
passes its test from the working tree with 1.3.0rc4, and MojoDEC's and
mogeometry's recipes build against that package.

molina goes first: MojoDEC and mogeometry depend on it.

## Checklist

### 1. Update molina

- [ ] In `pixi.toml`, pin the release: `mojo = "==1.3.0"`, and move
      `channels` to `https://conda.modular.com/max`.
- [ ] Run `pixi install`, `pixi run test` and `pixi run doc-check`, and fix
      anything 1.3.0 broke.
- [ ] In `conda.recipe/recipe.yaml`, set `mojo_version: "1.3.0"`. Bump
      `version` too if you're releasing more than 0.1.0, and keep it in
      step with `version` in `pixi.toml` and `__version__` in
      `molina/__init__.mojo`.
- [ ] Build and test the package locally against the stable channel:
      ```sh
      rattler-build build --recipe conda.recipe/recipe.yaml \
        -c conda-forge -c https://conda.modular.com/max
      ```
      The test should print `molina package OK` and `all tests passed!`.
- [ ] Commit and push. Note the full 40-character hash: `git rev-parse HEAD`.
- [ ] Optional: tag it, `git tag v0.1.0 && git push --tags`.

### 2. Add the recipe to your modular-community fork

- [ ] Sync the fork with upstream and create a branch, e.g. `add-molina`.
- [ ] Create `recipes/molina/` with copies of
      `conda.recipe/recipe.yaml` and `conda.recipe/test_package.mojo`.
- [ ] In `recipes/molina/recipe.yaml`:
  - [ ] Replace the `source` entry (`path: ..`) with the pushed commit:
        ```yaml
        source:
          - git: https://github.com/bpr/molina.git
            rev: <full 40-character commit hash>
        ```
  - [ ] Delete the header comment, which refers to files in the molina repo.
- [ ] Build it with the channels the CI uses:
      ```sh
      rattler-build build --recipe recipes/molina/recipe.yaml \
        -c conda-forge -c https://conda.modular.com/max \
        -c https://prefix.dev/modular-community
      ```

### 3. Open the pull request

- [ ] Commit `recipes/molina/` and open a PR against
      `modular/modular-community`.
- [ ] Watch the CI. The recipe skips linux-aarch64 and osx-arm64 (the
      thread pool is x86-64 Linux only), so only linux-64 should build.
- [ ] No CodeQL setup is needed. That is required only for packages
      containing Python or other non-Mojo code, and molina is all Mojo.

### 4. After it's merged

- [ ] In `README.md`, add install instructions above the pixi-build ones:
      add `https://repo.prefix.dev/modular-community` to `channels` in
      `pixi.toml`, then `pixi add molina`.
- [ ] Submit mogeometry and MojoDEC, with `molina_version` set to this
      release.

## Later releases

- New molina version: bump `version` (recipe, `pixi.toml`, `__version__`),
  set `build.number: 0`, push, then update `rev` (and `version`) in
  `recipes/molina/recipe.yaml` and open a new PR. Then raise
  `molina_version` in MojoDEC's and mogeometry's recipes when they need it.
- New Mojo release, same molina: change `mojo_version`, increment
  `build.number`, and open a PR, before MojoDEC's and mogeometry's. The
  compiler is pinned exactly because a `.mojoc` only loads in the compiler
  that built it.

See `docs/publishing.md` for how the recipe works.
