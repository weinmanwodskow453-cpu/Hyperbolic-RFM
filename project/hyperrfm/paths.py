"""All paths are anchored to the project, independent of the caller's working directory."""

import os
from pathlib import Path

OUTPUT = Path(os.environ.get("HYPERRFM_OUTPUT", Path(__file__).resolve().parents[1] / "output")).resolve()
DATA = OUTPUT / "data"
FIGURES = OUTPUT / "figures"
