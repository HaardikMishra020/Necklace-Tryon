"""Lets the old experiment scripts keep using `import server` after the trials app moved."""
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_spec = spec_from_file_location(__name__, Path(__file__).resolve().parents[1] / "trials-app" / "server.py")
_real = module_from_spec(_spec)
_spec.loader.exec_module(_real)
sys.modules[__name__] = _real
