"""Load the standalone CLEVR task without exposing its short module names."""
import sys

import pytest

from Tasks.clevr_inference_vs_gumbel import clevr_constraints, graph

# The standalone task imports its siblings by short name. Scope those aliases
# and its search path to the import so other examples keep their own graphs.
with pytest.MonkeyPatch.context() as imports:
    imports.setattr(sys, "path", sys.path.copy())
    imports.setitem(sys.modules, "graph", graph)
    imports.setitem(sys.modules, "clevr_constraints", clevr_constraints)
    from Tasks.clevr_inference_vs_gumbel import main as clevr_main
