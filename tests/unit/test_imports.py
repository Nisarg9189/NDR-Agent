"""Every module loads first in a fresh process, as the server loads `ndr_agent.api`.

Within one test run something else is already loaded, which hides two modules importing each other.
"""

import os
import pkgutil
import subprocess
import sys

import ndr_agent

_CODE = """
import importlib, sys
for name in sys.argv[1:]:
    for loaded in [m for m in sys.modules if m.split(".")[0] == "ndr_agent"]:
        del sys.modules[loaded]
    importlib.import_module(name)
"""


def test_every_module_can_be_the_first_one_loaded() -> None:
    names = [m.name for m in pkgutil.walk_packages(ndr_agent.__path__, "ndr_agent.")]
    assert "ndr_agent.api" in names
    done = subprocess.run(
        [sys.executable, "-c", _CODE, *names], capture_output=True, text=True, env=dict(os.environ)
    )
    assert done.returncode == 0, done.stderr[-1500:]
