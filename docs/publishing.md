# Publishing molina

molina is published to [Mojo Forge](https://prefix.dev/channels/mojo-forge)
(`https://forge.mojolang.org`) as a `noarch` conda package built with
`pixi-build-mojo`. The package configuration lives in the `[package]`
tables of `pixi.toml` and installs the `.mojo` sources under
`lib/mojo/molina/`, which Mojo finds without any `-I` flag. Because it
ships source rather than a precompiled `.mojoc`, one build works across
Mojo `>=1.3.0,<1.5`, and across `linux-64`, `linux-aarch64` and `osx-arm64`:
nothing in the source depends on the platform. Versions up to 0.2.1 run on
`linux-64` only, though the package installs elsewhere.

## Upper bounds

`[package.run-dependencies]` has an upper bound on `mojo`, because molina uses
library features that Mojo may change in any minor version, and a published
package can't be changed. The packages that use molina likewise stop short of
its next minor version, so a change that breaks them needs a new one: 0.3.0
after 0.2.x. To raise a bound, run the tests with the new version first, then
release. The job `nightly` of `.github/workflows/test.yml` runs them every week
with the newest Mojo nightly.

## Building locally

```sh
pixi publish --path . --target-dir /tmp/molina-build
```

This builds `molina-<version>-*.conda` into `/tmp/molina-build`.

## Publishing to Mojo Forge

Releases are published automatically by `.github/workflows/publish.yml`
whenever a `v*` tag is pushed. The workflow authenticates with prefix.dev
via GitHub Actions OIDC (`id-token: write`, no API key secret), sets the
package version from the tag (`pixi workspace version set`), and runs:

```sh
pixi publish --target-channel https://prefix.dev/mojo-forge --generate-attestation
```

The package name `molina` is claimed on
`https://prefix.dev/channels/mojo-forge/claim` and linked to
`bpr/molina` (`publish.yml`).

### Releasing a new version

1. Run `pixi run test`, `pixi run examples`, and `pixi run doc-check`.
2. Bump `version` in `pixi.toml` and `__version__` in
   `molina/__init__.mojo`, commit, and push to `master`.
3. Tag and push:
   ```sh
   git tag v0.2.0
   git push origin v0.2.0
   ```
4. Once the GitHub Actions workflow completes, smoke-test the published
   package in a clean directory against `https://forge.mojolang.org` by
   running `conda.recipe/test_package.mojo`:
   ```sh
   pixi run mojo run /path/to/molina/conda.recipe/test_package.mojo
   ```

## Legacy rattler-build recipe

`conda.recipe/` holds the older `rattler-build` recipe (precompiled
`.mojoc` for `modular-community`) and the package smoke test
`conda.recipe/test_package.mojo`.
