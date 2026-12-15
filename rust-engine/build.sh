#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --manifest-path rust-engine/Cargo.toml --release --target wasm32-unknown-unknown
mkdir -p public
cp rust-engine/target/wasm32-unknown-unknown/release/strata_engine.wasm public/strata_engine.wasm
echo "Built public/strata_engine.wasm ($(du -h public/strata_engine.wasm | cut -f1))"
