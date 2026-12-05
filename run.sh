#!/usr/bin/env bash
# Run the local Python benchmark with the arguments supplied by the operator.
python3 "$(dirname -- "$0")/runner/normiebench.py" "$@"
