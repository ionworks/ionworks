#!/usr/bin/env bash
# Usage: coexistence_smoke.sh <ionworks wheel> [python version, default 3.13]
#                              [ionworks-api spec or wheel, default ionworks-api>=0.41.0]
#
# Installs both into one environment, with pip and with uv, in both orders, and
# checks the guard and the documented recovery.
set -euo pipefail

WHEEL=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
PYVER=${2:-3.13}
API=${3:-ionworks-api>=0.41.0}
HERE=$(cd "$(dirname "$0")" && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT

COEXIST="cannot share an environment"

for tool in pip uv; do
  for order in wheel-first api-first; do
    venv="$WORK/$tool-$order"
    uv venv --quiet --python "$PYVER" "$venv"
    py="$venv/bin/python"
    if [ "$tool" = pip ]; then
      uv pip install --quiet --python "$py" pip
      install=("$py" -m pip install --quiet)
      uninstall=("$py" -m pip uninstall -y)
    else
      install=(uv pip install --quiet --python "$py")
      uninstall=(uv pip uninstall --python "$py")
    fi
    echo "== $tool, $order"
    if [ "$order" = wheel-first ]; then
      "${install[@]}" "$WHEEL"
      "${install[@]}" "$API"
    else
      "${install[@]}" "$API"
      "${install[@]}" "$WHEEL"
    fi

    # ionworks-api 0.41.0 and later carry the guard too, so whichever was
    # installed last, the import must raise the documented error.
    api_version=$("$py" -I -c "import importlib.metadata as m; print(m.version('ionworks-api'))")
    err=0
    out=$("$py" -I -c "import ionworks" 2>&1) || err=$?
    if [ "$err" -ne 0 ] && grep -q "$COEXIST" <<<"$out"; then
      echo "   guard raised (ionworks-api $api_version)"
    else
      echo "FAIL: expected the coexistence error with ionworks-api $api_version, got (exit $err): $out"
      exit 1
    fi

    # Recovery, as documented.
    "${uninstall[@]}" ionworks-api ionworksdata 2>/dev/null || true
    "${install[@]}" --force-reinstall "$WHEEL"
    "$py" -I "$HERE/wheel_smoke.py" >/dev/null
    echo "   recovery ok"
  done
done
echo "coexistence smoke passed"
