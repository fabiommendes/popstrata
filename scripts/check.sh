#!/bin/sh
# The one command that says a change is done. CI runs it too.
set -eu
cd "$(dirname "$0")/.."

step() {
    printf '\n==> %s\n' "$*"
    "$@"
}

step cargo fmt --check
step cargo clippy --all-targets --locked -- -D warnings
step cargo test --locked
printf '\ncheck: ok\n'
