"""Load the benchmark-local dual Panda with BiTrajOpt-aligned bases and hand frames."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from curobo.content import get_assets_path

ALIGNED_ROBOT_CONFIG = Path(__file__).parent / "config" / "robot_dual_panda_aligned.yml"


def load_aligned_robot_config(path: str | Path = ALIGNED_ROBOT_CONFIG) -> dict[str, Any]:
    """Resolve a local robot YAML and package meshes without depending on the working directory.

    The left arm is BiTrajOpt arm A at Y=-0.4 m; the right arm is arm B at Y=+0.4 m.
    Both bases have identity orientation, and tool frames are the hands, not offset TCPs.
    """
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    kinematics = config["robot_cfg"]["kinematics"]
    kinematics["urdf_path"] = str((path.parent / kinematics["urdf_path"]).resolve())
    kinematics["asset_root_path"] = str(
        (Path(get_assets_path()) / kinematics["asset_root_path"]).resolve()
    )
    return config
