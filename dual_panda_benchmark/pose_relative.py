"""Differentiable, broadcast-safe relative-pose operations in wxyz convention."""

from __future__ import annotations

import torch
import torch.nn.functional as functional

from curobo.types import Pose


def quaternion_conjugate(q: torch.Tensor) -> torch.Tensor:
    """Return conjugates of quaternions shaped ``(..., 4)``."""
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quaternion_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Compute Hamilton products with broadcasting over leading dimensions."""
    q1, q2 = torch.broadcast_tensors(q1, q2)
    w1, v1 = q1[..., :1], q1[..., 1:]
    w2, v2 = q2[..., :1], q2[..., 1:]
    return torch.cat(
        [
            w1 * w2 - (v1 * v2).sum(dim=-1, keepdim=True),
            w1 * v2 + w2 * v1 + torch.cross(v1, v2, dim=-1),
        ],
        dim=-1,
    )


def rotate_vector(v: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Rotate vectors ``(..., 3)`` by normalized quaternions ``(..., 4)``."""
    q = functional.normalize(q, dim=-1)
    pure = torch.cat([torch.zeros_like(v[..., :1]), v], dim=-1)
    return quaternion_multiply(quaternion_multiply(q, pure), quaternion_conjugate(q))[..., 1:]


def quaternion_angle(q: torch.Tensor) -> torch.Tensor:
    """Return shortest rotation angles in radians; q and -q have identical errors."""
    return 2.0 * torch.atan2(torch.linalg.vector_norm(q[..., 1:], dim=-1), q[..., 0].abs())


def relative_pose(primary: Pose, secondary: Pose) -> Pose:
    """Return secondary expressed in primary coordinates, preserving autograd."""
    inverse = quaternion_conjugate(functional.normalize(primary.quaternion, dim=-1))
    return Pose(
        position=rotate_vector(secondary.position - primary.position, inverse),
        quaternion=quaternion_multiply(
            inverse, functional.normalize(secondary.quaternion, dim=-1)
        ),
    )
