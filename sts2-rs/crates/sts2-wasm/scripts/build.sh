#!/bin/bash
# Build the browser package into crates/sts2-wasm/pkg (wasm-bindgen --target web).
# Needs: the wasm32-unknown-unknown target, wasm-bindgen-cli of the version
# Cargo.toml pins; wasm-opt (binaryen) is used when found.
set -euo pipefail
crate=$(cd "$(dirname "$0")/.." && pwd)
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$HOME/sts2/spire-mentor/sts2-rs/target}
export CARGO_BUILD_JOBS=${CARGO_BUILD_JOBS:-6}
# The package is public: keep this machine's paths out of its panic messages.
# (Added to .cargo/config.toml's wasm32 flags; the last matching remap wins.)
root=$(cd "$crate/../../../.." && pwd)
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="--remap-path-prefix=$HOME=home \
 --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=cargo --remap-path-prefix=$root=src"
# From sts2-rs, for its rust-toolchain.toml and .cargo/config.toml.
cd "$crate/../.."
nice -n 10 cargo build --manifest-path "$crate/Cargo.toml" --release --target wasm32-unknown-unknown
rm -rf "$crate/pkg"
wasm-bindgen --target web --out-dir "$crate/pkg" \
    "$CARGO_TARGET_DIR/wasm32-unknown-unknown/release/sts2_wasm.wasm"
wasm=$crate/pkg/sts2_wasm_bg.wasm
if command -v wasm-opt >/dev/null; then
    nice -n 10 wasm-opt -Os --enable-simd --enable-bulk-memory --enable-sign-ext \
        --enable-nontrapping-float-to-int --enable-mutable-globals \
        --enable-reference-types --enable-multivalue -o "$wasm.opt" "$wasm"
    mv "$wasm.opt" "$wasm"
else
    echo "wasm-opt not found: the .wasm is not post-optimized" >&2
fi
if grep -aqF "$HOME" "$wasm"; then
    echo "error: $wasm names $HOME" >&2
    exit 1
fi
ls -l "$crate/pkg"
echo "wasm: $(stat -c %s "$wasm") bytes, gzip -9: $(gzip -9 -c "$wasm" | wc -c) bytes"
