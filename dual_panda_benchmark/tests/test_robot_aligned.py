"""Model and task reference checks independent of CuRobo CUDA kernels."""

from __future__ import annotations

import xml.etree.ElementTree as xml
from pathlib import Path

import numpy as np
import yourdfpy

from curobo.types import DeviceCfg
from dual_panda_benchmark.example_shelf_scene import load_shelf_scene, shelf_tool_poses
from dual_panda_benchmark.loader_robot import load_aligned_robot_config


def test_aligned_robot_bases_and_tools() -> None:
    """Use identity bases at Y=+-0.4 and unshifted hand frames, exactly as BiTrajOpt."""
    config = load_aligned_robot_config()["robot_cfg"]["kinematics"]
    model = xml.parse(config["urdf_path"]).getroot()
    for arm, y in (("left", -0.4), ("right", 0.4)):
        origin = model.find(f"joint[@name='world_to_{arm}_arm']/origin")
        np.testing.assert_allclose(np.fromstring(origin.get("xyz"), sep=" "), [0, y, 0])
        np.testing.assert_allclose(np.fromstring(origin.get("rpy"), sep=" "), [0, 0, 0])
    assert config["tool_frames"] == ["panda_left_hand", "panda_right_hand"]
    assert all(value == 0.0 for value in config["lock_joints"].values())
    assert Path(config["urdf_path"]).is_file()
    for mesh in model.iter("mesh"):
        assert (Path(config["asset_root_path"]) / mesh.get("filename")).is_file()


def test_hand_fk_matches_bitrajopt_reference() -> None:
    """Check a non-neutral hand FK against an independently computed Pinocchio reference."""
    config = load_aligned_robot_config()["robot_cfg"]["kinematics"]
    model = yourdfpy.URDF.load(config["urdf_path"], load_meshes=False)
    q = [0.1, -0.7, 0.2, -2.1, 0.3, 1.5, 0.7]
    reference = np.array(
        [
            [0.926865226, 0.373529875, 0.037366901, 0.294918873],
            [0.360823416, -0.913928161, 0.185854186, 0.156390158],
            [0.103572754, -0.158778929, -0.981866557, 0.671383906],
            [0, 0, 0, 1],
        ],
        dtype=np.float32,
    )
    for arm, y in (("left", -0.4), ("right", 0.4)):
        model.update_cfg({f"panda_{arm}_joint{i}": value for i, value in enumerate(q, 1)})
        expected = reference.copy()
        expected[1, 3] += y
        np.testing.assert_allclose(
            model.get_transform(f"panda_{arm}_hand"),
            expected,
            atol=2e-7,
        )


def test_shelf_task_matches_fixed_reference() -> None:
    """Keep all six panels and both start/goal hand poses from BiTrajOpt's example."""
    import torch

    scene = load_shelf_scene()
    assert len(scene["cuboid"]) == 6
    assert scene["cuboid"]["top_divider"]["pose"][2] == 0.7
    device = DeviceCfg(device=torch.device("cpu"))
    for height in (0.85, 0.5):
        targets = shelf_tool_poses(device, height)
        np.testing.assert_allclose(targets["panda_left_hand"].position, [[0.3, -0.25, height]])
        np.testing.assert_allclose(targets["panda_right_hand"].position, [[0.3, 0.25, height]])
