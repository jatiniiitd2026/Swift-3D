from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
import torch


@dataclass
class PhysicalCommand:
    mass_normalized_thrust: float
    body_rates_rad_s: np.ndarray


class PolicyRuntime:
    """Hardware-agnostic policy runtime.

    This class NEVER talks to ESCs or motors. It only produces the same high-level
    command modality used by Swift: collective mass-normalized thrust + body rates.
    An independently tested flight controller must track these commands.
    """
    def __init__(self, torchscript_path: str, max_thrust_accel: float, max_body_rate=(10.0,10.0,6.0),
                 stale_timeout_s: float=0.05):
        self.model=torch.jit.load(torchscript_path,map_location="cpu").eval()
        self.max_thrust_accel=float(max_thrust_accel)
        self.max_body_rate=np.asarray(max_body_rate,dtype=np.float32)
        self.stale_timeout_s=float(stale_timeout_s)

    def command(self, raw_obs31: np.ndarray, observation_timestamp: float) -> PhysicalCommand:
        if time.monotonic()-observation_timestamp > self.stale_timeout_s:
            raise RuntimeError("Stale state estimate: do not send a racing command.")
        x=np.asarray(raw_obs31,dtype=np.float32)
        if x.shape != (31,) or not np.isfinite(x).all():
            raise ValueError("Policy observation must be a finite 31-vector.")
        with torch.inference_mode():
            a=self.model(torch.from_numpy(x).unsqueeze(0)).squeeze(0).numpy()
        a=np.clip(a,-1.0,1.0)
        thrust=0.5*(float(a[0])+1.0)*self.max_thrust_accel
        rates=a[1:]*self.max_body_rate
        return PhysicalCommand(thrust,rates.astype(np.float32))
