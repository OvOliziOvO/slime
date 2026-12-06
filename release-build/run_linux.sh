#!/usr/bin/env bash
set -euo pipefail
app_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${PYTHON:-}" ]]; then
  python_bin="$PYTHON"
elif [[ -x "$app_dir/.venv/bin/python" ]]; then
  python_bin="$app_dir/.venv/bin/python"
else
  python_bin=python3.13
fi
if ! "$python_bin" -c 'import sys; assert sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 13)' >/dev/null 2>&1; then
  printf '%s\n' 'SlimeFinder requires CPython 3.13.x. See README.md: https://www.python.org/downloads/source/' >&2
  exit 1
fi
exec "$python_bin" "$app_dir/SlimeFinder.pyc" "$@"
