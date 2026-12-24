from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "avoid_cheap.model",
        "avoid_cheap.utils",
        "avoid_cheap.train_goal",
        "avoid_cheap.train_rl",
        "avoid_cheap.inference",
        "avoid_cheap.inference_apf_astar",
        "avoid_cheap.roadmap_inference",
        "avoid_cheap.astar_planner",
    ],
)
def test_root_shadow_modules_cannot_satisfy_package_imports(tmp_path, module):
    for name in ("model.py", "utils.py", "astar_planner.py", "roadmap_inference.py"):
        (tmp_path / name).write_text(
            "raise RuntimeError('ROOT_SHADOW_MODULE_WAS_IMPORTED')\n",
            encoding="utf-8",
        )
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join((str(tmp_path), str(root)))
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"],
        cwd=tmp_path,
        env=env,
        text=True,
        capture_output=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "ROOT_SHADOW_MODULE_WAS_IMPORTED" not in result.stderr
