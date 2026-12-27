"""Import isolation for the standalone Collie scripts."""
import sys
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def collie_modules():
    # The scripts use bare imports also used by other regression examples.
    names = ("graph", "model", "tokens", "program")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "Tasks" / "collie"))
            yield
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)
