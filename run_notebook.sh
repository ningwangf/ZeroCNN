#!/usr/bin/env zsh
set -euo pipefail

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate
export MPLCONFIGDIR="$(pwd)/.matplotlib"
mkdir -p "$MPLCONFIGDIR"
export IPYTHONDIR="$(pwd)/.ipython"
mkdir -p "$IPYTHONDIR"

jupyter notebook "Zero CNN.ipynb"
