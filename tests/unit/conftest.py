from __future__ import annotations

import os
import tempfile
from pathlib import Path

from hypothesis import Verbosity, settings
from hypothesis.configuration import set_hypothesis_home_dir

set_hypothesis_home_dir(Path(tempfile.gettempdir()) / "qt_ltc_hypothesis")
settings.register_profile("qt_ltc_nodisk", database=None)
settings.load_profile("qt_ltc_nodisk")

DERANDOMIZE: bool = os.environ.get("HYPOTHESIS_DERANDOMIZE", "1") == "1"

PROPERTY_SETTINGS = settings(
    derandomize=DERANDOMIZE,
    database=None,
    deadline=None,
    print_blob=True,
    verbosity=Verbosity.normal,
)

FSM_PROPERTY_SETTINGS = settings(PROPERTY_SETTINGS, max_examples=100)
SIM_PROPERTY_SETTINGS = settings(PROPERTY_SETTINGS, max_examples=50)
