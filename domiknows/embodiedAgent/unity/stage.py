"""Prepare the private Python modules for an isolated legacy player container."""
from pathlib import Path
import shutil
import sys


def stage(repo, target):
    package = repo / "domiknows" / "embodiedAgent"
    runner = repo / "test_regr/EmbodiedAgentInterface/utils/virtualhome_replay.py"
    for src, dst in [(package / "unity/validate.py", "validate12.py"),
                     (package / "unity/prefix.py", "prefix.py"),
                     (package / "unity/proxies.py", "proxies.py"),
                     (package / "unity/extensions.py", "extensions.py"),
                     (package / "unity/live_actions.py", "live_actions.py"),
                     (package / "unity/selection_routes.py", "selection_routes.py"),
                     (package / "unity/fixture_slots.py", "fixture_slots.py"),
                     (package / "virtualhome.py", "phase10_bridge.py"),
                     (package / "instruments.py", "instruments.py")]:
        shutil.copyfile(src, target / dst)
    (target / "instrumented_replay.py").write_text(
        runner.read_text().replace("domiknows.embodiedAgent.virtualhome import", "virtualhome.phase10_bridge import")
                          .replace("domiknows.embodiedAgent.instruments import", "virtualhome.instruments import"))


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
