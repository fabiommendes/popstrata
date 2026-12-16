#!/bin/sh
# The one command that says a change is done. CI runs it too.
set -eu
cd "$(dirname "$0")/.."

step() {
    printf '\n==> %s\n' "$*"
    "$@"
}

step cargo fmt --all --check
step cargo clippy --workspace --all-targets --locked -- -D warnings
step cargo test --locked
step uv run --locked pytest -q
printf '\ncheck: ok\n'
