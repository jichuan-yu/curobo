"""CUDA integration checks for the benchmark cost and interactive graph updates."""

from __future__ import annotations

import torch

from curobo._src.cost.cost_relative_pose_cfg import RelativePoseCostCfg
from curobo.types import DeviceCfg, Pose, ToolPose
from dual_panda_benchmark.cost_relative_pose import RelativePoseCost


def test_cost_through_curobo_fk_matches_joint_finite_differences() -> None:
    """Verify the FK angular adjoint using all 14 actual Panda joint derivatives."""
    from curobo._src.robot.kinematics.kinematics import Kinematics
    from curobo._src.robot.kinematics.kinematics_cfg import KinematicsCfg
    from curobo.types import JointState
    from dual_panda_benchmark.example_shelf_scene import LEFT_HAND, RIGHT_HAND, SEEDS
    from dual_panda_benchmark.loader_robot import load_aligned_robot_config
    from dual_panda_benchmark.pose_relative import relative_pose

    model = Kinematics(KinematicsCfg.from_data_dict(load_aligned_robot_config()))
    device = DeviceCfg()
    position = model.default_joint_position.reshape(1, -1).clone()
    for arm, values in SEEDS.items():
        for index, value in enumerate(values, 1):
            position[0, model.joint_names.index(f"panda_{arm}_joint{index}")] = value
    poses = model.compute_kinematics(JointState.from_position(position, model.joint_names))
    pose_dict = poses.tool_poses.to_dict()
    target = relative_pose(pose_dict[LEFT_HAND], pose_dict[RIGHT_HAND]).clone()
    cost = RelativePoseCost(
        RelativePoseCostCfg(
            device_cfg=device,
            weight=[2.0, 3.0],
            primary_tool_frame=LEFT_HAND,
            secondary_tool_frame=RIGHT_HAND,
            target_relative_pose=target,
        ),
        curobo_rotation_adjoint=True,
    )
    position[0, 0] += 0.2
    position.requires_grad_()

    def evaluate(q: torch.Tensor) -> torch.Tensor:
        state = model.compute_kinematics(JointState.from_position(q, model.joint_names))
        return cost.forward(state.tool_poses).sum()

    actual = torch.autograd.grad(evaluate(position), position)[0]
    expected = torch.zeros_like(actual)
    for index in range(position.shape[-1]):
        delta = torch.zeros_like(position)
        delta[0, index] = 1e-3
        expected[0, index] = (
            evaluate(position.detach() + delta).item() - evaluate(position.detach() - delta).item()
        ) / 2e-3
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)


def test_graph_replays_after_enabling_and_target_update() -> None:
    """Capture disabled, enable later, then change the target without recapturing."""
    assert torch.cuda.is_available(), "Run CUDA integration tests on the robotlab GPU"
    device = DeviceCfg()
    cost = RelativePoseCost(
        RelativePoseCostCfg(
            device_cfg=device,
            weight=[2.0, 3.0],
            primary_tool_frame="a",
            secondary_tool_frame="b",
            target_relative_pose=Pose.from_list([0, 0.5, 0, 1, 0, 0, 0], device),
        )
    )
    poses = ToolPose(
        ["a", "b"],
        device.to_device([[[[0, 0, 0], [0, 0.6, 0]]]]),
        device.to_device([[[[1, 0, 0, 0], [1, 0, 0, 0]]]]),
    )
    cost.disable_cost()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            cost.forward(poses)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = cost.forward(poses)
    graph.replay()
    assert result.item() == 0.0
    cost.enable_cost()
    graph.replay()
    torch.testing.assert_close(result, device.to_device([[[0.01]]]))
    cost.set_target_relative_pose(Pose.from_list([0, 0.6, 0, 1, 0, 0, 0], device))
    graph.replay()
    assert result.item() == 0.0
