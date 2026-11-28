"""Plan BiTrajOpt's fixed dual-arm shelf task using CuRobo and local relative-pose costs.

Run ``python -m dual_panda_benchmark.example_shelf_scene --headless`` for validation,
or omit ``--headless`` for Viser and terminal-controlled playback.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import warp as wp
import yaml

from curobo._src.cost.cost_relative_pose_cfg import RelativePoseCostCfg
from curobo._src.solver.solver_trajopt_result import TrajOptSolverResult
from curobo._src.state.state_robot import RobotState
from curobo._src.util.logging import log_info, setup_logger
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Scene
from curobo.types import DeviceCfg, GoalToolPose, JointState, Pose

from .dual_arm_relative_pose import (
    _set_relative_pose_tracking,
    add_relative_pose_to_solver_core,
    install_relative_pose_cost,
)
from .loader_robot import load_aligned_robot_config
from .pose_relative import (
    quaternion_angle,
    quaternion_conjugate,
    quaternion_multiply,
    relative_pose,
)

DEFAULT_SCENE = Path(__file__).parent / "config" / "scene_shelf.yml"
LEFT_HAND = "panda_left_hand"
RIGHT_HAND = "panda_right_hand"
POSITION_TOLERANCE = 0.01
ROTATION_TOLERANCE = 0.05
SEEDS = {
    "left": [0.2488, -0.7184, 0.0672, -2.0507, -0.8929, 2.7536, 0.1158],
    "right": [-0.2488, -0.7184, -0.0672, -2.0507, 0.8929, 2.7536, 1.4550],
}


def load_shelf_scene(path: str | Path = DEFAULT_SCENE) -> dict[str, Any]:
    """Load the resolved six-panel shelf without a runtime BiTrajOpt dependency."""
    with Path(path).open(encoding="utf-8") as stream:
        scene = yaml.safe_load(stream)
    if not isinstance(scene, dict) or set(scene) != {"cuboid"}:
        raise ValueError("This shelf task expects a resolved cuboid-only scene YAML")
    return scene


def shelf_tool_poses(device_cfg: DeviceCfg, height: float) -> dict[str, Pose]:
    """Return the original hand targets at X=0.3, Y=+-0.25, and fixed orientations."""
    return {
        LEFT_HAND: Pose.from_list([0.3, -0.25, height, 0.5, 0.5, 0.5, 0.5], device_cfg),
        RIGHT_HAND: Pose.from_list([0.3, 0.25, height, 0.5, -0.5, 0.5, -0.5], device_cfg),
    }


def cooperative_seed(planner: MotionPlanner, start: JointState) -> tuple[torch.Tensor, JointState]:
    """Seed one global optimization by withdrawing in front of the shelf divider.

    Each seed knot is solved with CuRobo IK; this is not an executed waypoint script.
    The complete trajectory is still optimized and collision/relative-pose checked.
    """
    positions = []
    current = start
    horizon = planner.trajopt_solver.core.action_horizon
    for fraction in np.linspace(0.0, 1.0, horizon):
        goals = shelf_tool_poses(planner.config.device_cfg, 0.85 - 0.35 * fraction)
        for pose in goals.values():
            pose.position[..., 0] = 0.3 - 0.2 * np.sin(np.pi * fraction)
        result = planner.ik_solver.solve_pose(
            GoalToolPose.from_poses(goals, num_goalset=1),
            current_state=current,
            seed_config=current.position[:, None].repeat(1, 32, 1),
            return_seeds=1,
        )
        if not bool(result.success.any()):
            raise ValueError(
                f"Collision-free cooperative seed IK failed at fraction={fraction:.3f}"
            )
        current = planner.kinematics.get_active_js(result.js_solution[:, 0])
        positions.append(current.position[0].clone())
    return torch.stack(positions)[None, None], current


def create_shelf_planner(
    scene: dict[str, Any],
    use_cuda_graph: bool = True,
    num_seeds: int = 8,
) -> MotionPlanner:
    """Build a collision-aware planner using only benchmark-local robot/cost overrides."""
    device_cfg = DeviceCfg()
    start = shelf_tool_poses(device_cfg, 0.85)
    target_relative_pose = relative_pose(start[LEFT_HAND], start[RIGHT_HAND])
    relative_cfg = RelativePoseCostCfg(
        device_cfg=device_cfg,
        weight=[1000000.0, 100000.0],
        primary_tool_frame=LEFT_HAND,
        secondary_tool_frame=RIGHT_HAND,
        target_relative_pose=target_relative_pose,
        position_tolerance=POSITION_TOLERANCE,
        orientation_tolerance=ROTATION_TOLERANCE,
    )
    config = MotionPlannerCfg.create(
        robot=load_aligned_robot_config(),
        scene_model=scene,
        device_cfg=device_cfg,
        self_collision_check=True,
        use_cuda_graph=use_cuda_graph,
        num_ik_seeds=32,
        num_trajopt_seeds=num_seeds,
        position_tolerance=0.001,
        orientation_tolerance=0.01,
        collision_cache={"cuboid": max(20, len(scene["cuboid"]))},
    )
    add_relative_pose_to_solver_core(config.trajopt_solver_config.core_cfg, relative_cfg)
    planner = MotionPlanner(config)
    install_relative_pose_cost(planner)
    _set_relative_pose_tracking(planner, enabled=False)
    return planner


def solve_endpoint(planner: MotionPlanner, height: float) -> JointState:
    """Solve collision-aware endpoint IK using the same seed branches as BiTrajOpt."""
    current = planner.default_joint_state.clone().unsqueeze(0)
    for arm, values in SEEDS.items():
        for index, value in enumerate(values, start=1):
            current.position[..., current.joint_names.index(f"panda_{arm}_joint{index}")] = value
    result = planner.ik_solver.solve_pose(
        GoalToolPose.from_poses(
            shelf_tool_poses(planner.config.device_cfg, height), num_goalset=1
        ),
        current_state=current,
        return_seeds=1,
    )
    if not bool(result.success.any()):
        raise ValueError(f"No collision-free IK solution for shelf endpoint Z={height}")
    endpoint = planner.kinematics.get_active_js(result.js_solution[:, 0])
    validate_states(planner, endpoint.unsqueeze(1), f"endpoint Z={height}")
    return endpoint


def validate_states(planner: MotionPlanner, states: JointState, label: str) -> None:
    """Reject joint-limit, self/inter-arm or shelf collisions before execution."""
    states = planner.kinematics.get_active_js(states)
    robot_state = RobotState(states, cuda_robot_model_state=planner.compute_kinematics(states))
    manager = planner.ik_solver.core.metrics_rollout.metrics_constraint_manager
    constraints = manager.compute_costs(robot_state)
    violated = [
        name
        for name, value in zip(constraints.names, constraints.values)
        if bool((value > 0).any())
    ]
    if violated:
        raise ValueError(f"{label} violates constraints: {', '.join(violated)}")


def trajectory_errors(
    planner: MotionPlanner,
    trajectory: JointState,
) -> tuple[float, float]:
    """Measure worst relative translation/rotation errors on every dense trajectory sample."""
    active = planner.kinematics.get_active_js(trajectory)
    position = active.position.reshape(-1, active.position.shape[-1])
    poses = planner.compute_kinematics(
        JointState.from_position(position, joint_names=active.joint_names)
    ).tool_poses.to_dict()
    actual = relative_pose(poses[LEFT_HAND], poses[RIGHT_HAND])
    start = shelf_tool_poses(planner.config.device_cfg, 0.85)
    target = relative_pose(start[LEFT_HAND], start[RIGHT_HAND])
    position_error = torch.linalg.vector_norm(actual.position - target.position, dim=-1)
    rotation_error = quaternion_angle(
        quaternion_multiply(actual.quaternion, quaternion_conjugate(target.quaternion))
    )
    return position_error.max().item(), rotation_error.max().item()


def plan_shelf_task(planner: MotionPlanner, start: JointState) -> TrajOptSolverResult:
    """Plan the complete upper-to-middle-shelf motion and reject infeasible dense output."""
    _set_relative_pose_tracking(planner, enabled=True)
    seed, goal = cooperative_seed(planner, start)
    result = planner.trajopt_solver.solve_pose(
        GoalToolPose.from_poses(shelf_tool_poses(planner.config.device_cfg, 0.5), num_goalset=1),
        start,
        seed_config=goal.position[:, None].repeat(1, planner.trajopt_solver.config.num_seeds, 1),
        seed_traj=seed,
        use_implicit_goal=True,
        finetune_attempts=1,
        initial_iters=200,
        time_optimal_iters=200,
    )
    if result is None or not bool(result.success.any()):
        raise RuntimeError("CuRobo did not find a feasible relative-pose shelf trajectory")
    trajectory = result.get_interpolated_plan()
    dense = planner.kinematics.get_active_js(trajectory)
    dense.position = dense.position.reshape(1, -1, dense.position.shape[-1])
    for name in ("velocity", "acceleration", "jerk"):
        value = getattr(dense, name)
        if value is not None:
            setattr(dense, name, value.reshape_as(dense.position))
    validate_states(planner, dense, "interpolated trajectory")
    position_error, rotation_error = trajectory_errors(planner, trajectory)
    log_info(f"Relative-pose errors: {position_error:.6f} m, {rotation_error:.6f} rad")
    if position_error > POSITION_TOLERANCE or rotation_error > ROTATION_TOLERANCE:
        raise RuntimeError("Interpolated trajectory violates the relative-pose tolerances")
    return result


def create_viewer(
    planner: MotionPlanner,
    scene: dict[str, Any],
    goal: JointState,
    port: int,
) -> tuple[Any, Any]:
    """Display native materials, shelf panels, and semi-transparent green goal arms."""
    import yourdfpy
    from viser.extras import ViserUrdf

    from curobo.viewer import ViserVisualizer

    viewer = ViserVisualizer(
        content_path=load_aligned_robot_config(),
        connect_port=port,
        add_robot_to_scene=True,
        add_control_frames=True,
    )
    viewer.add_scene(Scene.create(scene), add_control_frames=False)
    for name, pose in shelf_tool_poses(planner.config.device_cfg, 0.5).items():
        handle = viewer._control_frames[name]
        handle.position = pose.position[0].cpu().numpy()
        handle.wxyz = pose.quaternion[0].cpu().numpy()
    config = load_aligned_robot_config()["robot_cfg"]["kinematics"]
    goal_urdf = yourdfpy.URDF.load(
        config["urdf_path"],
        filename_handler=lambda fname: str(Path(config["asset_root_path"]) / fname),
    )
    target_root = viewer._server.scene.add_frame("/goal_robot", show_axes=False)
    target_robot = ViserUrdf(
        viewer._server,
        goal_urdf,
        root_node_name="/goal_robot",
        mesh_color_override=(0.0, 1.0, 0.0, 0.15),
    )
    full_goal = planner.kinematics.get_full_js(goal)
    target_robot.update_cfg(
        np.array(
            [
                full_goal.position[0, full_goal.joint_names.index(name)].item()
                for name in target_robot.get_actuated_joint_names()
            ]
        )
    )
    return viewer, target_root


def main() -> None:
    """Warm up, validate both endpoints, plan and optionally play the shelf task."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, default=DEFAULT_SCENE)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--no-cuda-graph", action="store_true")
    args = parser.parse_args()
    setup_logger("info")
    wp.init()
    if not torch.cuda.is_available():
        raise RuntimeError("The shelf benchmark requires a CUDA-capable GPU")
    scene = load_shelf_scene(args.scene)
    planner = create_shelf_planner(scene, use_cuda_graph=not args.no_cuda_graph)
    try:
        planner.warmup(enable_graph=False, num_warmup_iterations=1)
        start = solve_endpoint(planner, 0.85)
        goal = solve_endpoint(planner, 0.5)
        log_info("Start and goal IK, joint limits and collision checks passed")
        viewer = None
        if not args.headless:
            viewer, target_root = create_viewer(planner, scene, goal, args.port)
            viewer.set_joint_state(start)
            input("Press Enter to start planning ...")
        result = plan_shelf_task(planner, start)
        log_info(f"Shelf planning succeeded in {result.total_time:.4f} s")
        if viewer is not None:
            target_root.visible = False
            trajectory = result.get_interpolated_plan()
            positions = trajectory.position.reshape(-1, trajectory.position.shape[-1])
            for _ in range(3):
                for position in positions:
                    waypoint = JointState.from_position(position[None], trajectory.joint_names)
                    viewer.set_joint_state(waypoint)
                    poses = planner.compute_kinematics(
                        planner.kinematics.get_active_js(waypoint)
                    ).tool_poses.to_dict()
                    points = np.stack(
                        [poses[name].position[0].cpu().numpy() for name in (LEFT_HAND, RIGHT_HAND)]
                    )
                    viewer._server.scene.add_line_segments(
                        "/ee_line",
                        points=points[None],
                        colors=(0, 0, 255),
                        thickness=3.0,
                    )
                    time.sleep(0.025)
            input("Playback complete. Press Enter to close the viewer ...")
    finally:
        planner.destroy()


if __name__ == "__main__":
    main()
