"""Benchmark-local relative-pose cost with complete pose gradients and metric tolerances."""

from __future__ import annotations

from typing import Any

import torch

from curobo._src.cost.cost_base import BaseCost
from curobo._src.cost.cost_relative_pose_cfg import RelativePoseCostCfg
from curobo.types import Pose, ToolPose

from .pose_relative import (
    quaternion_angle,
    quaternion_conjugate,
    quaternion_multiply,
    relative_pose,
    rotate_vector,
)


class _CuroboQuaternionAdjoint(torch.autograd.Function):
    """Adapt Euclidean quaternion gradients to CuRobo's body-angular FK backward convention.

    CuRobo interprets q-conjugate times the quaternion gradient as a world angular gradient.
    Rotate that angular component to world coordinates before handing it back to FK.
    This adapter is only installed on CuRobo rollout costs, not on standalone pose inputs.
    """

    @staticmethod
    def forward(ctx: Any, quaternion: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(quaternion)
        return quaternion.view_as(quaternion)

    @staticmethod
    def backward(ctx: Any, gradient: torch.Tensor) -> tuple[torch.Tensor]:
        (quaternion,) = ctx.saved_tensors
        body = quaternion_multiply(quaternion_conjugate(quaternion), gradient)[..., 1:]
        world = rotate_vector(body, quaternion)
        pure = torch.cat([torch.zeros_like(world[..., :1]), world], dim=-1)
        return (quaternion_multiply(quaternion, pure),)


class RelativePoseCost(BaseCost):
    """Evaluate a GPU-compatible PyTorch cost without modifying CuRobo's Warp implementation.

    Autograd includes the effect of primary rotation on relative translation. Soft costs
    use squared geometric residuals beyond the specified metre/radian tolerances. Binary
    constraints test those tolerances directly, independently of penalty magnitudes.
    """

    def __init__(
        self,
        config: RelativePoseCostCfg,
        curobo_rotation_adjoint: bool = False,
    ) -> None:
        """Validate and retain one shared target pose for all batch/horizon elements."""
        super().__init__(config)
        self._curobo_rotation_adjoint = curobo_rotation_adjoint
        if self._weight.numel() != 2 or bool((self._weight < 0).any()):
            raise ValueError("Relative-pose weight must contain two nonnegative values")
        if config.position_tolerance < 0 or config.orientation_tolerance < 0:
            raise ValueError("Relative-pose tolerances must be nonnegative")
        if config.rotation_method != "quat":
            raise ValueError("The benchmark relative-pose cost supports rotation_method='quat'")
        self.target_relative_pose = config.target_relative_pose.clone()
        if self.target_relative_pose.position.numel() != 3:
            raise ValueError("One shared target relative pose is required")
        self._position_error: torch.Tensor | None = None
        self._orientation_error: torch.Tensor | None = None

    def disable_cost(self) -> None:
        """Zero weights but keep this component in captured CUDA graphs."""
        self._weight.zero_()

    def enable_cost(self) -> None:
        """Restore weights in place, including after a disabled warmup capture."""
        self._weight.copy_(self.config.weight)

    def set_target_relative_pose(self, target: Pose) -> None:
        """Copy target values without replacing buffers referenced by CUDA graphs."""
        with torch.no_grad():
            self.target_relative_pose.copy_(target)
            self.config.target_relative_pose.copy_(target)

    def forward(self, current_tool_poses: ToolPose, **kwargs: Any) -> torch.Tensor:
        """Return costs ``(batch, horizon, 1)`` for tool poses ``(batch, horizon, tools, 3/4)``."""
        frames = current_tool_poses.tool_frames
        primary = frames.index(self.config.primary_tool_frame)
        secondary = frames.index(self.config.secondary_tool_frame)
        quaternion = current_tool_poses.quaternion
        if self._curobo_rotation_adjoint:
            quaternion = _CuroboQuaternionAdjoint.apply(quaternion)
        pose = relative_pose(
            Pose(current_tool_poses.position[:, :, primary], quaternion=quaternion[:, :, primary]),
            Pose(
                current_tool_poses.position[:, :, secondary],
                quaternion=quaternion[:, :, secondary],
            ),
        )
        position_error = torch.linalg.vector_norm(
            pose.position - self.target_relative_pose.position,
            dim=-1,
            keepdim=True,
        )
        rotation_error = quaternion_angle(
            quaternion_multiply(
                pose.quaternion, quaternion_conjugate(self.target_relative_pose.quaternion)
            )
        ).unsqueeze(-1)
        self._position_error = position_error.detach()
        self._orientation_error = rotation_error.detach()
        if self.config.convert_to_binary:
            violated = (
                (position_error > self.config.position_tolerance) & (self._weight[0] > 0)
            ) | ((rotation_error > self.config.orientation_tolerance) & (self._weight[1] > 0))
            return violated.to(position_error.dtype)
        position_residual = (position_error - self.config.position_tolerance).clamp_min(0)
        rotation_residual = (rotation_error - self.config.orientation_tolerance).clamp_min(0)
        return (
            0.5 * self._weight[0] * position_residual.square()
            + self._weight[1] * rotation_residual.square()
        )

    @property
    def position_error(self) -> torch.Tensor | None:
        """Return raw translation error in metres, independent of weights and tolerances."""
        return self._position_error

    @property
    def orientation_error(self) -> torch.Tensor | None:
        """Return raw shortest-angle error in radians, independent of weights and tolerances."""
        return self._orientation_error
