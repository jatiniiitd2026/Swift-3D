from __future__ import annotations
import torch


def normalize(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return v / torch.linalg.vector_norm(v, dim=-1, keepdim=True).clamp_min(eps)


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return normalize(q)


def quat_mul(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    # wxyz convention
    qw, qx, qy, qz = q.unbind(-1)
    rw, rx, ry, rz = r.unbind(-1)
    return torch.stack((
        qw*rw - qx*rx - qy*ry - qz*rz,
        qw*rx + qx*rw + qy*rz - qz*ry,
        qw*ry - qx*rz + qy*rw + qz*rx,
        qw*rz + qx*ry - qy*rx + qz*rw,
    ), dim=-1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    out = q.clone()
    out[..., 1:] = -out[..., 1:]
    return out


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    qv = torch.cat((torch.zeros_like(v[..., :1]), v), dim=-1)
    return quat_mul(quat_mul(q, qv), quat_conj(q))[..., 1:]


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q)
    w, x, y, z = q.unbind(-1)
    ww, xx, yy, zz = w*w, x*x, y*y, z*z
    return torch.stack((
        ww+xx-yy-zz, 2*(x*y-z*w), 2*(x*z+y*w),
        2*(x*y+z*w), ww-xx+yy-zz, 2*(y*z-x*w),
        2*(x*z-y*w), 2*(y*z+x*w), ww-xx-yy+zz,
    ), dim=-1).reshape(q.shape[:-1] + (3, 3))


def axis_angle_to_quat(rotvec: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.vector_norm(rotvec, dim=-1, keepdim=True)
    half = 0.5 * angle
    scale = torch.where(angle > 1e-8, torch.sin(half) / angle, 0.5 - angle*angle/48.0)
    return quat_normalize(torch.cat((torch.cos(half), rotvec * scale), dim=-1))


def quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    h = 0.5 * yaw
    z = torch.zeros_like(h)
    return torch.stack((torch.cos(h), z, z, torch.sin(h)), dim=-1)


def integrate_quat(q: torch.Tensor, omega_body: torch.Tensor, dt: float) -> torch.Tensor:
    zero = torch.zeros_like(omega_body[..., :1])
    omega_q = torch.cat((zero, omega_body), dim=-1)
    qdot = 0.5 * quat_mul(q, omega_q)
    return quat_normalize(q + dt * qdot)


def safe_acos(x: torch.Tensor) -> torch.Tensor:
    return torch.acos(x.clamp(-1.0, 1.0))
