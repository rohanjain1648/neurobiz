"""Add the src/ layout to sys.path so scripts run without `pip install -e .`."""
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
