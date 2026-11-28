#!/usr/bin/env bash
set -e
echo "Installing XenoLocus (v1.0.0) and required dependencies (numpy, scipy, pandas)..."
python3 -m pip install --upgrade pip
python3 -m pip install -e .
echo "Running XenoLocus self-test..."
xenolocus self-test
echo "XenoLocus v1.0.0 is installed and ready to use!"
