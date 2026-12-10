from __future__ import annotations
from pathlib import Path
import math
import torch
from .dynamics import QuadrotorDynamics
from .track import Track, MultiTrack
from .math3d import quat_from_yaw, quat_to_matrix, axis_angle_to_quat, quat_mul, normalize, safe_acos
from .normalizer import RunningNormalizer


class SwiftVecEnv:
    """GPU-vectorized Swift-inspired racing environment.

    Policy observation is exactly 31D:
      estimated position(3), velocity(3), rotation matrix(9),
      next gate corners in body frame(12), previous normalized action(4).
    Critic receives the 31D observation plus exact 15D state as privileged input.
    """
    OBS_DIM = 31
    PRIV_DIM = 46
    ACT_DIM = 4

    def __init__(self, cfg: dict, device: torch.device, num_envs: int | None = None, training: bool = True):
        self.cfg = cfg
        self.demo = cfg.get("demo")
        if self.demo:
            self.OBS_DIM = 43
            self.PRIV_DIM = 58
        self.device = device
        self.n = int(num_envs or cfg["sim"]["num_envs"])
        self.training = training
        root = Path(cfg["_project_root"])
        track_cfg = cfg["track"]
        if training and "train_files" in track_cfg:
            paths = [root / f for f in track_cfg["train_files"]]
            allowed = ("tracks/train/", "tracks/train_diverse/")
            if self.demo:
                allowed += ("tracks/demo/",)
            if not all(
                any(str(f).startswith(prefix) for prefix in allowed)
                for f in track_cfg["train_files"]
            ):
                raise ValueError("Training tracks must be in approved training directories")
            self.track = MultiTrack(paths, device, self.n)
        else:
            track_path = root / track_cfg["file"]
            self.track = Track(track_path, device)
        self.dyn = QuadrotorDynamics(cfg, device, self.n)
        self.dt = float(cfg["sim"]["dt"])
        self.substeps = int(cfg["sim"]["substeps"])
        self.max_steps = int(cfg["sim"]["episode_steps"])
        self.world_min = torch.tensor(cfg["sim"]["world_min"], device=device)
        self.world_max = torch.tensor(cfg["sim"]["world_max"], device=device)
        self.body_radius = float(cfg["sim"]["body_radius"])
        self.prev_action = torch.zeros(self.n, 4, device=device)
        if self.demo:
            delay = int(self.demo.get("command_delay_steps", 0))
            self.command_history = torch.zeros(delay, self.n, 4, device=device)
        self.gate_idx = torch.zeros(self.n, dtype=torch.long, device=device)
        self.gates_passed = torch.zeros(self.n, dtype=torch.long, device=device)
        self.steps = torch.zeros(self.n, dtype=torch.long, device=device)
        self.episode_return = torch.zeros(self.n, device=device)
        self.episode_gate_margin_sum = torch.zeros(self.n, device=device)
        self.episode_gate_margin_min = torch.full((self.n,), float("inf"), device=device)
        self.episode_gate_count = torch.zeros(self.n, device=device)
        self.state = {
            "pos": torch.zeros(self.n, 3, device=device),
            "quat": torch.zeros(self.n, 4, device=device),
            "vel": torch.zeros(self.n, 3, device=device),
            "omega": torch.zeros(self.n, 3, device=device),
            "motor_omega": torch.zeros(self.n, 4, device=device),
        }
        self.state["quat"][:, 0] = 1.0
        obs_cfg = cfg["observation"]
        self.obs_norm = RunningNormalizer(self.OBS_DIM, device, float(obs_cfg.get("normalizer_clip", 10.0)))
        self.use_norm = bool(obs_cfg.get("use_running_normalizer", True))
        self.reset(torch.ones(self.n, dtype=torch.bool, device=device))

    @torch.no_grad()
    def reset(self, mask: torch.Tensor | None = None):
        if mask is None:
            mask = torch.ones(self.n, dtype=torch.bool, device=self.device)
        m = int(mask.sum().item())
        if m == 0:
            return self.observe(update_normalizer=False)
        ids = torch.where(mask)[0]
        self.dyn.reset_randomization(mask)
        if isinstance(self.track, MultiTrack):
            self.track.reset_tracks(ids)

        gate = torch.randint(0, self.track.num_gates, (m,), device=self.device)
        if self.demo and self.demo.get("fixed_start", False):
            gate.zero_()
        self.gate_idx[ids] = gate
        self.gates_passed[ids] = 0
        if isinstance(self.track, MultiTrack):
            c, n, r, u, _, _, _ = self.track.gather(gate, env_ids=ids)
        else:
            c, n, r, u, _, _, _ = self.track.gather(gate)
        pos_noise = float(self.cfg["sim"]["init_pos_noise"])
        side = (torch.rand(m, device=self.device)-0.5) * 2 * pos_noise
        vert = (torch.rand(m, device=self.device)-0.5) * 2 * pos_noise
        near, far = self.cfg["sim"].get("init_distance", (2.0, 4.0))
        behind = near + torch.rand(m, device=self.device) * (far - near)
        pos = c - n * behind[:, None] + r * side[:, None] + u * vert[:, None]
        self.state["pos"][ids] = pos

        speed_min = float(self.cfg["sim"]["init_speed_min"])
        speed_max = float(self.cfg["sim"]["init_speed_max"])
        speed = speed_min + (speed_max-speed_min) * torch.rand(m, device=self.device)
        vel = n * speed[:, None] + float(self.cfg["sim"].get("init_vel_noise", 0.25)) * torch.randn(m, 3, device=self.device)
        self.state["vel"][ids] = vel

        yaw = torch.atan2(n[:, 1], n[:, 0])
        yaw_noise = math.radians(float(self.cfg["sim"]["init_yaw_noise_deg"]))
        yaw = yaw + (2*torch.rand(m, device=self.device)-1) * yaw_noise
        self.state["quat"][ids] = quat_from_yaw(yaw)
        self.state["omega"][ids] = 0.15 * torch.randn(m, 3, device=self.device)

        # Hover motor speed to avoid an artificial zero-RPM drop at reset.
        hover_f = self.dyn.mass[ids] * 9.81 / 4.0
        hover_omega = torch.sqrt(hover_f / self.dyn.cl[ids].clamp_min(1e-12))
        self.state["motor_omega"][ids] = hover_omega[:, None].repeat(1,4).clamp_max(self.dyn.max_motor_omega)
        self.prev_action[ids] = 0.0
        if self.demo:
            hover_action = 2.0 * 9.81 * self.dyn.mass[ids] / self.dyn.max_total_thrust[ids] - 1.0
            self.prev_action[ids, 0] = hover_action
            self.command_history[:, ids] = self.prev_action[ids]
        self.steps[ids] = 0
        self.episode_return[ids] = 0.0
        self.episode_gate_margin_sum[ids] = 0.0
        self.episode_gate_margin_min[ids] = float("inf")
        self.episode_gate_count[ids] = 0.0
        return self.observe(update_normalizer=False)

    def _estimated_state(self):
        p = self.state["pos"]
        v = self.state["vel"]
        q = self.state["quat"]
        oc = self.cfg["observation"]
        if self.training or (self.demo and self.demo.get("evaluation_noise", False)):
            p = p + float(oc["position_noise_std"]) * torch.randn_like(p)
            v = v + float(oc["velocity_noise_std"]) * torch.randn_like(v)
            std = math.radians(float(oc["attitude_noise_deg"]))
            dq = axis_angle_to_quat(std * torch.randn(self.n, 3, device=self.device))
            q = quat_mul(q, dq)
        return p, v, q

    def _raw_observation(self):
        p, v, q = self._estimated_state()
        R = quat_to_matrix(q)
        _, _, _, _, _, _, corners_w = self.track.gather(self.gate_idx)
        rel_w = corners_w - p[:, None, :]
        corners_b = torch.einsum("bij,bkj->bki", R.transpose(1,2), rel_w).reshape(self.n, 12)
        parts = (p, v, R.reshape(self.n, 9), corners_b, self.prev_action)
        if self.demo:
            next_index = self.gate_idx + 1
            if self.demo.get("fixed_start", False):
                next_index = next_index.clamp_max(self.track.num_gates - 1)
            next_corners = self.track.gather(next_index)[-1]
            next_body = torch.einsum("bij,bkj->bki", R.transpose(1, 2), next_corners - p[:, None])
            parts += (next_body.reshape(self.n, 12),)
        return torch.cat(parts, dim=-1)

    def privileged(self, policy_obs: torch.Tensor | None = None):
        if policy_obs is None:
            policy_obs = self.observe(update_normalizer=False)
        R = quat_to_matrix(self.state["quat"])
        exact15 = torch.cat((self.state["pos"] / 20.0, self.state["vel"] / 15.0, R.reshape(self.n,9)), dim=-1)
        return torch.cat((policy_obs, exact15), dim=-1)

    def observe(self, update_normalizer: bool = False):
        raw = self._raw_observation()
        if self.use_norm:
            if update_normalizer:
                self.obs_norm.update(raw)
            return self.obs_norm.normalize(raw)
        return raw

    @torch.no_grad()
    def step(self, action: torch.Tensor):
        action = action.clamp(-1.0, 1.0)
        old_pos = self.state["pos"].clone()
        old_action = self.prev_action.clone()
        c0, n0, _, _, _, _, _ = self.track.gather(self.gate_idx)
        d_prev = torch.linalg.vector_norm(c0 - old_pos, dim=-1)

        applied = action
        if self.demo and self.command_history.shape[0]:
            applied = self.command_history[0].clone()
            self.command_history = torch.cat((self.command_history[1:], action.unsqueeze(0)))
        self.state = self.dyn.step(self.state, applied, self.dt, self.substeps)
        self.steps += 1
        new_pos = self.state["pos"]

        # Gate plane crossing in the intended direction.
        c, n, r, u, width, height, _ = self.track.gather(self.gate_idx)
        prev_sd = ((old_pos - c) * n).sum(-1)
        curr_sd = ((new_pos - c) * n).sum(-1)
        crossed_plane = (prev_sd < 0.0) & (curr_sd >= 0.0)
        denom = (curr_sd - prev_sd).clamp_min(1e-6)
        alpha = (-prev_sd / denom).clamp(0.0, 1.0)
        p_cross = old_pos + alpha[:, None] * (new_pos-old_pos)
        local = p_cross - c
        xoff = (local * r).sum(-1).abs()
        yoff = (local * u).sum(-1).abs()
        half_w = width/2.0 - self.body_radius
        half_h = height/2.0 - self.body_radius
        gate_pass = crossed_plane & (xoff <= half_w) & (yoff <= half_h)

        # Approximate frame collision when crossing plane but missing the opening.
        near_frame_extent = (xoff <= width/2.0 + 0.25) & (yoff <= height/2.0 + 0.25)
        gate_collision = crossed_plane & (~gate_pass) & near_frame_extent

        if self.demo:
            gate_collision = self._frame_contact(old_pos, new_pos)
            gate_pass = gate_pass & ~gate_collision

        margin = torch.minimum(half_w - xoff, half_h - yoff)
        if gate_pass.any():
            self.episode_gate_margin_sum[gate_pass] += margin[gate_pass]
            self.episode_gate_margin_min[gate_pass] = torch.minimum(self.episode_gate_margin_min[gate_pass], margin[gate_pass])
            self.episode_gate_count[gate_pass] += 1.0
            self.gate_idx[gate_pass] = (self.gate_idx[gate_pass] + 1) % self.track.num_gates
            self.gates_passed[gate_pass] += 1

        # Reward uses current target after pass; progress is computed to pre-step gate.
        d_now = torch.linalg.vector_norm(c - new_pos, dim=-1)
        rw = self.cfg["reward"]
        r_progress = float(rw["lambda_progress"]) * (d_prev - d_now)

        R = quat_to_matrix(self.state["quat"])
        camera_axis = R[:, :, 0]  # body +x
        to_gate = normalize(c - new_pos)
        delta_cam = safe_acos((camera_axis * to_gate).sum(-1))
        r_perc = float(rw["lambda_perception"]) * torch.exp(float(rw["lambda_perception_angle"]) * delta_cam.pow(4))
        _, body_rate_cmd = self.dyn.action_to_command(action)
        r_cmd = float(rw["lambda_body_rate"]) * body_rate_cmd.square().sum(-1)
        r_cmd += float(rw["lambda_action_smoothness"]) * (action-old_action).square().sum(-1)

        outside = (new_pos < self.world_min).any(-1) | (new_pos > self.world_max).any(-1)
        ground = new_pos[:, 2] < self.world_min[2]
        crash = gate_collision | outside | ground | (~torch.isfinite(new_pos).all(-1))
        r_crash = float(rw["crash_penalty"]) * crash.float()
        reward = r_progress + r_perc + r_cmd - r_crash + float(rw["gate_bonus"]) * gate_pass.float()
        complete = torch.zeros_like(crash)
        if self.demo:
            lap = gate_pass & (self.gates_passed % self.track.num_gates == 0)
            reward += float(self.demo["lap_bonus"]) * (lap & ~crash)
            excess_speed = (self.state["vel"].norm(dim=-1) - self.demo["max_speed"]).clamp_min(0)
            reward -= self.dt * (excess_speed.square() + self.demo.get("time_cost", 0.0))
            complete = (self.gates_passed >= self.demo.get("target_laps", 1) * self.track.num_gates) & ~crash
        self.episode_return += reward
        self.prev_action = action

        terminated = crash | complete
        truncated = self.steps >= self.max_steps
        done = terminated | truncated
        obs = self.observe(update_normalizer=self.training)
        priv = self.privileged(obs)
        info = {
            "gate_pass": gate_pass,
            "crash": crash,
            "complete": complete,
            "gate_collision": gate_collision,
            "gates_passed": self.gates_passed.clone(),
            "episode_return": self.episode_return.clone(),
            "episode_steps": self.steps.clone(),
            "episode_gate_margin_sum": self.episode_gate_margin_sum.clone(),
            "episode_gate_margin_min": self.episode_gate_margin_min.clone(),
            "episode_gate_count": self.episode_gate_count.clone(),
        }
        return obs, priv, reward, terminated, truncated, info

    def _frame_contact(self, old_pos, new_pos):
        """Sweep the center against four clearance-expanded frame bars per gate."""
        hit = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        depth = float(self.cfg["sim"]["gate_frame_radius"])
        clearance = self.body_radius + depth
        for index in range(self.track.num_gates):
            ids = torch.full_like(self.gate_idx, index)
            center, normal, right, up, width, height, _ = self.track.gather(ids)
            axes = torch.stack((normal, right, up), dim=1)
            start = (axes * (old_pos - center)[:, None]).sum(-1)
            end = (axes * (new_pos - center)[:, None]).sum(-1)
            delta = end - start
            half_w, half_h = width / 2, height / 2
            zero = torch.zeros_like(half_w)
            pad = torch.full_like(half_w, clearance)
            centers = torch.stack((
                torch.stack((zero, half_w + depth, zero), dim=-1),
                torch.stack((zero, -half_w - depth, zero), dim=-1),
                torch.stack((zero, zero, half_h + depth), dim=-1),
                torch.stack((zero, zero, -half_h - depth), dim=-1),
            ), dim=1)
            vertical = torch.stack((pad, pad, half_h + clearance), dim=-1)
            horizontal = torch.stack((pad, half_w + clearance, pad), dim=-1)
            extent = torch.stack((vertical, vertical, horizontal, horizontal), dim=1)
            origin = start[:, None] - centers
            stationary = delta.abs() < 1e-8
            divisor = torch.where(stationary, 1.0, delta)[:, None]
            lo = (-extent - origin) / divisor
            hi = (extent - origin) / divisor
            entry = torch.where(stationary[:, None], -torch.inf, torch.minimum(lo, hi))
            exit = torch.where(stationary[:, None], torch.inf, torch.maximum(lo, hi))
            inside = (~stationary[:, None] | (origin.abs() <= extent)).all(dim=-1)
            hit |= (inside & (entry.amax(dim=-1).clamp_min(0) <= exit.amin(dim=-1).clamp_max(1))).any(dim=1)
        return hit
