#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob dotglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
if (( ${#workflows[@]} )); then
  echo "Hosted workflow detected" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|target/|__pycache__/|.*\.dta|.*\.log)'; then
  echo "Tracked runner or build artifact" >&2
  exit 1
fi
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
RUSTFLAGS="-C target-cpu=native" cargo build --release --locked
RUSTFLAGS="-C target-cpu=native" cargo test --release --locked
clang -O3 -mcpu=native -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference

if [[ -n "${PYTHON:-}" ]]; then
  "$PYTHON" benchmarks/check.py
elif [[ -x "/tmp/sota-venv/bin/python" ]]; then
  /tmp/sota-venv/bin/python benchmarks/check.py
else
  export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv}"
  uv run --no-project --with numpy --with scipy --with pandas --with scikit-learn python benchmarks/check.py
fi
