#!/bin/bash
# Run every molina example. Run from the repository root: pixi run examples
set -e
for f in examples/*.mojo; do
    echo "=== $f ==="
    mojo run $MOJO_FLAGS -I . "$f"
done
