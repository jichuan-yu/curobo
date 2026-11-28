"""End-to-end CUDA validation of the aligned shelf planning task."""

from __future__ import annotations

import torch
import warp as wp

from curobo._src.util.logging import setup_logger
from dual_panda_benchmark.example_shelf_scene import (
    LEFT_HAND,
    RIGHT_HAND,
    create_shelf_planner,
    load_shelf_scene,
    plan_shelf_task,
    shelf_tool_poses,
    solve_endpoint,
    trajectory_errors,
)


def test_complete_shelf_plan_with_relative_pose() -> None:
    """Require collision-free IK endpoints and a valid dense trajectory, with CUDA graphs."""
    wp.init()
    setup_logger("error")
    planner = create_shelf_planner(load_shelf_scene())
    try:
        planner.warmup(enable_graph=False, num_warmup_iterations=1)
        start = solve_endpoint(planner, 0.85)
        solve_endpoint(planner, 0.5)
        result = plan_shelf_task(planner, start)
        assert bool(result.success.any())
        trajectory = result.get_interpolated_plan()
        position_error, rotation_error = trajectory_errors(planner, trajectory)
        assert position_error <= 0.01
        assert rotation_error <= 0.05
        active = planner.kinematics.get_active_js(trajectory)
        position = active.position.reshape(-1, active.position.shape[-1])
        from curobo.types import JointState

        for index, height in ((0, 0.85), (-1, 0.5)):
            poses = planner.compute_kinematics(
                JointState.from_position(
                    position[index : index + 1] if index == 0 else position[-1:],
                    active.joint_names,
                )
            ).tool_poses.to_dict()
            targets = shelf_tool_poses(planner.config.device_cfg, height)
            for frame in (LEFT_HAND, RIGHT_HAND):
                assert (
                    torch.linalg.vector_norm(
                        poses[frame].position - targets[frame].position
                    ).item()
                    < 0.001
                )
    finally:
        planner.destroy()
