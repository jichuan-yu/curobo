"""Regression tests for public relative-pose cost behavior, not Warp kernels."""

from __future__ import annotations

import pytest
import torch

from curobo._src.cost.cost_relative_pose_cfg import RelativePoseCostCfg
from curobo.types import DeviceCfg, Pose, ToolPose
from dual_panda_benchmark.cost_relative_pose import RelativePoseCost


def make_cost(
    weight: tuple[float, float] = (1.0, 1.0),
    tolerance: float = 0.0,
    binary: bool = False,
) -> RelativePoseCost:
    """Build a CPU float32 cost with a nonzero relative translation target."""
    config = RelativePoseCostCfg(
        device_cfg=DeviceCfg(device=torch.device("cpu")),
        weight=list(weight),
        primary_tool_frame="left",
        secondary_tool_frame="right",
        target_relative_pose=Pose(
            position=torch.tensor([0.0, 0.5, 0.0]),
            quaternion=torch.tensor([1.0, 0.0, 0.0, 0.0]),
        ),
        position_tolerance=tolerance,
        orientation_tolerance=tolerance,
        convert_to_binary=binary,
    )
    cost = RelativePoseCost(config)
    cost.setup_batch_tensors(1, 1)
    return cost


def make_poses(angle: torch.Tensor, offset: float = 1.0) -> ToolPose:
    """Rotate the primary frame around Z while leaving the secondary fixed."""
    zero = torch.zeros_like(angle)
    q1 = torch.stack([torch.cos(angle / 2), zero, zero, torch.sin(angle / 2)])
    q2 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    return ToolPose(
        tool_frames=["left", "right"],
        position=torch.tensor([[[[0.0, 0.0, 0.0], [offset, 0.0, 0.0]]]]),
        quaternion=torch.stack([q1, q2]).reshape(1, 1, 2, 4),
    )


@pytest.mark.parametrize("weights", [(1.0, 0.0), (0.0, 1.0), (2.0, 3.0)])
def test_primary_rotation_gradient_matches_finite_difference(weights: tuple[float, float]) -> None:
    """Primary rotation changes both relative translation and relative orientation."""
    angle = torch.tensor(0.6, requires_grad=True)
    cost = make_cost(weight=weights)
    value = cost.forward(make_poses(angle))
    actual = torch.autograd.grad(value.sum(), angle)[0]
    epsilon = 1e-3
    upper = make_cost(weight=weights).forward(make_poses(angle.detach() + epsilon)).item()
    lower = make_cost(weight=weights).forward(make_poses(angle.detach() - epsilon)).item()
    assert actual.item() == pytest.approx((upper - lower) / (2 * epsilon), abs=2e-3)


def test_binary_constraint_uses_geometric_tolerance() -> None:
    """Feasibility depends on metres/radians, never the optimizer penalty weight."""
    cost = make_cost(weight=(50000.0, 5000.0), tolerance=0.01, binary=True)
    poses = make_poses(torch.tensor(0.0))
    poses.position[0, 0, 1] = torch.tensor([0.0, 0.505, 0.0])
    assert cost.forward(poses).item() == 0.0
    poses.position[0, 0, 1, 1] = 0.52
    assert cost.forward(poses).item() == 1.0


def test_error_reporting_is_independent_of_weights() -> None:
    """Raw distances stay nonzero even if an axis group is disabled or inside tolerance."""
    cost = make_cost(weight=(0.0, 0.0), tolerance=2.0)
    assert cost.forward(make_poses(torch.tensor(0.6))).item() == 0.0
    assert cost.position_error.item() > 0.5
    assert cost.orientation_error.item() == pytest.approx(0.6, abs=1e-6)


def test_exact_match_has_finite_zero_gradient() -> None:
    """Avoid NaNs at the identity relative rotation and zero translation residual."""
    cost = make_cost()
    angle = torch.tensor(0.0, requires_grad=True)
    poses = make_poses(angle)
    poses.position[0, 0, 1] = torch.tensor([0.0, 0.5, 0.0])
    value = cost.forward(poses)
    gradient = torch.autograd.grad(value.sum(), angle)[0]
    assert value.item() == 0.0
    assert gradient.item() == 0.0


def test_batch_broadcast_and_quaternion_sign() -> None:
    """Targets broadcast over batch/time and equivalent quaternion signs give equal costs."""
    cost = make_cost()
    poses = make_poses(torch.tensor(0.6))
    poses.position = poses.position.repeat(2, 3, 1, 1)
    poses.quaternion = poses.quaternion.repeat(2, 3, 1, 1)
    first = cost.forward(poses).clone()
    poses.quaternion[:, :, 0] *= -1
    assert first.shape == (2, 3, 1)
    torch.testing.assert_close(cost.forward(poses), first)


def test_disable_enable_preserves_graph_component_and_target_buffers() -> None:
    """Disabled warmup must still capture the component for later interactive enabling."""
    cost = make_cost()
    pointer = cost.target_relative_pose.position.data_ptr()
    cost.disable_cost()
    assert cost.enabled
    assert cost.forward(make_poses(torch.tensor(0.6))).item() == 0.0
    cost.enable_cost()
    assert cost.forward(make_poses(torch.tensor(0.6))).item() > 0.0
    target = cost.target_relative_pose.clone()
    target.position += 0.1
    cost.set_target_relative_pose(target)
    assert cost.target_relative_pose.position.data_ptr() == pointer


def test_full_pose_gradients_float32() -> None:
    """Check translation and non-axis-aligned quaternion derivatives with float32 differences."""
    position = torch.tensor([[[[0.1, -0.2, 0.3], [0.4, 0.5, 0.2]]]], requires_grad=True)
    quaternion = torch.tensor(
        [[[[0.9, 0.2, -0.1, 0.3], [0.8, -0.3, 0.2, 0.1]]]],
        requires_grad=True,
    )
    cost = make_cost(weight=(2.0, 3.0))

    def evaluate(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        return cost.forward(ToolPose(["left", "right"], p, q))

    assert torch.autograd.gradcheck(
        evaluate, (position, quaternion), eps=1e-3, atol=3e-3, rtol=1e-2
    )
