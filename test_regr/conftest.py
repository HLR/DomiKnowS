import pytest
import os
import domiknows.utils as dk_utils
from domiknows.graph import Graph, Concept, Relation
from domiknows.graph.dataNode import DataNode, DataNodeBuilder
from domiknows.solver.ilpOntSolverFactory import ilpOntSolverFactory


def pytest_addoption(parser):
    parser.addoption(
        "--use-subprocess",
        action="store_true",
        default=False,
        help="Use subprocess for running tests instead of direct calls"
    )


def pytest_configure(config):
    # Set environment variable based on config
    if config.getoption("--use-subprocess"):
        os.environ['USE_SUBPROCESS'] = 'true'


@pytest.fixture(autouse=True)
def clear_domiknows_state(monkeypatch):
    """Automatically clear DomiKnows state before each test"""
    # GBI and inference programs enable process-wide skeleton modes. A
    # later test expecting materialized nodes would silently lose its losses.
    monkeypatch.setattr(dk_utils, "dnSkeletonMode", False)
    monkeypatch.setattr(dk_utils, "dnSkeletonModeFull", False)
    Graph.clear()
    Concept.clear()
    Relation.clear()
    DataNode.clear()
    DataNodeBuilder.clear()
    ilpOntSolverFactory.clear()
    yield
    # Cleanup after test if needed
    Graph.clear()
    Concept.clear()
    Relation.clear()
    DataNode.clear()
    DataNodeBuilder.clear()
    ilpOntSolverFactory.clear()