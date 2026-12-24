#!/usr/bin/env bash
# Rebuilds pcc4_wasm.wasm via Emscripten and stages a clean _site/ directory for gh-pages deployment.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
SITE="${1:-$ROOT/_site}"
rm -rf "$SITE"
mkdir -p "$SITE/wasm" "$SITE/paper"
cp "$ROOT/web/index.html" "$ROOT/web/style.css" "$ROOT/web/app.js" "$ROOT/web/worker.js" "$ROOT/web/viewer3d.js" "$SITE/"
cp "$ROOT/paper/"*.pdf "$SITE/paper/"
bash "$ROOT/cpp/wasm/build_wasm.sh" "$SITE/wasm"
touch "$SITE/.nojekyll"
echo "Staged GitHub Pages site at $SITE"
ls -lh "$SITE" "$SITE/wasm"
