from __future__ import annotations
import torch
from .math3d import quat_to_matrix, integrate_quat


class QuadrotorDynamics:
    """Vectorized 6-DoF quadrotor dynamics.

    Action semantics follow Swift: normalized collective thrust + body-rate commands.
    The internal low-level controller mixes these into four rotor thrusts.
    This is a re-engineered simulator; paper-specific identified Betaflight/aero coefficients
    are not public, so all coefficients are configurable and should be system-identified.
    """

    def __init__(self, cfg: dict, device: torch.device, num_envs: int):
        self.cfg = cfg
        self.device = device
        self.n = num_envs
        v = cfg["vehicle"]
        self.mass_nom = float(v["mass"])
        self.max_total_thrust_nom = float(v["max_total_thrust"])
        self.arm = float(v["arm_length"])
        self.max_motor_omega = float(v["max_motor_omega"])
        self.motor_tau_nom = float(v["motor_time_constant"])
        self.kappa = float(v["yaw_moment_ratio"])
        self.rate_kp = torch.tensor(v["rate_kp"], device=device)
        self.rate_damping = torch.tensor(v["rate_damping"], device=device)
        self.max_body_rate = torch.tensor(v["max_body_rate"], device=device)
        self.max_rate_torque = torch.tensor(v["max_rate_torque"], device=device)
        self.drag_lin_nom = torch.tensor(v["linear_drag"], device=device)
        self.drag_quad_nom = torch.tensor(v["quadratic_drag"], device=device)
        self.angular_drag = torch.tensor(v["angular_drag"], device=device)
        self.J_nom = torch.tensor(v["inertia_diag"], device=device)
        self.g = torch.tensor([0.0, 0.0, -9.81], device=device)

        # X geometry. Rotor positions body-frame: x forward, y left, z up.
        a = self.arm / (2.0 ** 0.5)
        self.rotor_xy = torch.tensor([[a,a], [a,-a], [-a,-a], [-a,a]], dtype=torch.float32, device=device)
        self.spin = torch.tensor([1.0, -1.0, 1.0, -1.0], device=device)

        # [Fz, tau_x, tau_y, tau_z] = A @ rotor_thrusts
        x, y = self.rotor_xy[:, 0], self.rotor_xy[:, 1]
        A = torch.stack((torch.ones(4, device=device), y, -x, self.spin * self.kappa), dim=0)
        self.mixer_inv = torch.linalg.inv(A)

        # Choose cl so omega=max produces stated total static thrust.
        self.cl_nom = self.max_total_thrust_nom / (4.0 * self.max_motor_omega**2)
        self.reset_randomization(torch.ones(num_envs, dtype=torch.bool, device=device))

    def reset_randomization(self, mask: torch.Tensor):
        m = int(mask.sum().item())
        if m == 0:
            return
        robust = self.cfg.get("robustness", {})
        enabled = bool(robust.get("domain_randomization", False))
        def sample_range(name, default=(1.0, 1.0)):
            lo, hi = robust.get(name, default)
            if not enabled:
                lo = hi = 1.0
            return lo + (hi-lo) * torch.rand(m, device=self.device)

        if not hasattr(self, "mass"):
            self.mass = torch.full((self.n,), self.mass_nom, device=self.device)
            self.max_total_thrust = torch.full((self.n,), self.max_total_thrust_nom, device=self.device)
            self.motor_tau = torch.full((self.n,), self.motor_tau_nom, device=self.device)
            self.drag_lin = self.drag_lin_nom.repeat(self.n, 1)
            self.drag_quad = self.drag_quad_nom.repeat(self.n, 1)
            self.J = self.J_nom.repeat(self.n, 1)
            self.cl = torch.full((self.n,), self.cl_nom, device=self.device)

        self.mass[mask] = self.mass_nom * sample_range("mass_scale_range")
        thrust_scale = sample_range("thrust_scale_range")
        self.max_total_thrust[mask] = self.max_total_thrust_nom * thrust_scale
        self.cl[mask] = self.cl_nom * thrust_scale
        self.motor_tau[mask] = self.motor_tau_nom * sample_range("motor_tau_scale_range")
        ds = sample_range("drag_scale_range")[:, None]
        self.drag_lin[mask] = self.drag_lin_nom * ds
        self.drag_quad[mask] = self.drag_quad_nom * ds

    def action_to_command(self, action: torch.Tensor):
        a = action.clamp(-1.0, 1.0)
        # Map normalized thrust to [0, max mass-normalized thrust].
        max_accel = self.max_total_thrust / self.mass
        thrust_accel = 0.5 * (a[:, 0] + 1.0) * max_accel
        omega_cmd = a[:, 1:] * self.max_body_rate
        return thrust_accel, omega_cmd

    def step(self, state: dict, action: torch.Tensor, dt: float, substeps: int = 2,
             residual_force_body: torch.Tensor | None = None,
             residual_torque_body: torch.Tensor | None = None):
        h = dt / substeps
        pos = state["pos"]
        quat = state["quat"]
        vel = state["vel"]
        omega = state["omega"]
        motor_omega = state["motor_omega"]

        thrust_accel_cmd, omega_cmd = self.action_to_command(action)
        for _ in range(substeps):
            # Simple body-rate loop with damping, then allocation to rotors.
            tau_cmd = self.rate_kp * (omega_cmd - omega) - self.rate_damping * omega
            tau_cmd = torch.max(torch.min(tau_cmd, self.max_rate_torque), -self.max_rate_torque)
            total_force_cmd = self.mass * thrust_accel_cmd
            wrench = torch.cat((total_force_cmd[:, None], tau_cmd), dim=-1)
            rotor_f_cmd = wrench @ self.mixer_inv.T
            rotor_f_cmd = rotor_f_cmd.clamp_min(0.0)
            per_rotor_max = self.max_total_thrust[:, None] / 4.0
            rotor_f_cmd = torch.minimum(rotor_f_cmd, per_rotor_max)

            omega_ss = torch.sqrt((rotor_f_cmd / self.cl[:, None].clamp_min(1e-12)).clamp_min(0.0))
            omega_ss = omega_ss.clamp_max(self.max_motor_omega)
            motor_omega = motor_omega + h * (omega_ss - motor_omega) / self.motor_tau[:, None].clamp_min(1e-4)
            motor_omega = motor_omega.clamp(0.0, self.max_motor_omega)

            rotor_f = self.cl[:, None] * motor_omega.square()
            total_f = rotor_f.sum(-1)
            tau_x = (self.rotor_xy[:, 1][None, :] * rotor_f).sum(-1)
            tau_y = (-self.rotor_xy[:, 0][None, :] * rotor_f).sum(-1)
            tau_z = (self.spin[None, :] * self.kappa * rotor_f).sum(-1)
            tau = torch.stack((tau_x, tau_y, tau_z), dim=-1)

            R = quat_to_matrix(quat)
            vel_body = torch.einsum("bij,bj->bi", R.transpose(1,2), vel)
            f_aero_body = -self.drag_lin * vel_body - self.drag_quad * vel_body.abs() * vel_body
            if residual_force_body is not None:
                f_aero_body = f_aero_body + residual_force_body
            force_body = f_aero_body + torch.stack((torch.zeros_like(total_f), torch.zeros_like(total_f), total_f), dim=-1)
            force_world = torch.einsum("bij,bj->bi", R, force_body)
            accel = force_world / self.mass[:, None] + self.g

            tau = tau - self.angular_drag * omega
            if residual_torque_body is not None:
                tau = tau + residual_torque_body
            Jomega = self.J * omega
            coriolis = torch.cross(omega, Jomega, dim=-1)
            omega_dot = (tau - coriolis) / self.J

            vel = vel + h * accel
            pos = pos + h * vel
            omega = omega + h * omega_dot
            quat = integrate_quat(quat, omega, h)

        state["pos"] = pos
        state["quat"] = quat
        state["vel"] = vel
        state["omega"] = omega
        state["motor_omega"] = motor_omega
        return state
