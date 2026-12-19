"""Second ACL02 study. All outputs are separate from the original trial."""

# The frozen predictor verifies audit.py itself. Resolve its archive after import.
from idiolects import config as _config
from . import audit as _audit

_audit.BASE = _config.ARCHIVES / _audit.NAME
