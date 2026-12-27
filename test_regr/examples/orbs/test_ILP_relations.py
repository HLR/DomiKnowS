import sys
import csp_demo

def test_ILP_exactL(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["csp_demo","--constraint","exactL"])
    assert csp_demo.main() == [2] * 5

