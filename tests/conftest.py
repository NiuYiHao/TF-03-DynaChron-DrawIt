"""Configure the Windows test process before collecting NumPy and torch tests."""

import os

if os.name == "nt":
    # Match main.py to avoid loading two incompatible OpenMP runtimes.
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
