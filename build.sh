#!/bin/bash
# Run this after every change to a .jsx file: ./build.sh
# It packs the .jsx files into site.js, which is what the page loads. Needs Node.js.
set -eo pipefail
cd "$(dirname "$0")"
trap 'rm -f site.js.tmp' EXIT
trap 'echo "FAILED: site.js was not changed" >&2' ERR

for f in components/hero.jsx components/sections.jsx components/globe.jsx tweaks-panel.jsx components/app.jsx; do
  cat "$f"
  echo
done | npx --yes esbuild@0.28.2 --loader=jsx --minify --target=es2018 > site.js.tmp

mv site.js.tmp site.js
echo "OK: site.js is up to date"
