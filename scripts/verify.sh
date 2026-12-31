#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
shopt -s nullglob dotglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
if (( ${#workflows[@]} )); then
  echo "Hosted workflow detected" >&2
  exit 1
fi
if git ls-files | grep -E '(^|/)(\.status|\.prompt\.txt|\.runner\.sh|\.run\.log|\.events\.jsonl|\.last\.md|.*\.DONE|target/|__pycache__/)'; then
  echo "Tracked runner or build artifact" >&2
  exit 1
fi
cargo fmt --all --check
cargo clippy --locked --all-targets -- -D warnings
cargo build --release --locked
cargo test --release --locked
clang -O3 -Wall -Wextra -Werror benchmarks/reference.c -lm -o target/reference
export UV_CACHE_DIR="${UV_CACHE_DIR:-$PWD/target/uv}"
if [[ -n "${PYTHON:-}" ]]; then
  uv run --no-project --python "$PYTHON" python benchmarks/check.py
else
  uv run --no-project --with numpy --with scipy python benchmarks/check.py
fi
