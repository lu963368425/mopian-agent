#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
exec .venv/bin/python -B scripts/report_bundle.py ad-verified "$@"
