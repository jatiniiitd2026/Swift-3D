from __future__ import annotations
import argparse, json
from pathlib import Path
import torch
import torch.nn as nn
from src.swift3d.config import load_config
from src.swift3d.networks import ActorCritic


class DeployActor(nn.Module):
    def __init__(self, actor: nn.Module, mean: torch.Tensor, var: torch.Tensor, clip: float):
        super().__init__(); self.actor=actor
        self.register_buffer("obs_mean",mean.clone().float()); self.register_buffer("obs_var",var.clone().float())
        self.clip=float(clip)
    def forward(self, raw_obs: torch.Tensor):
        x=((raw_obs-self.obs_mean)/torch.sqrt(self.obs_var+1e-8)).clamp(-self.clip,self.clip)
        return torch.tanh(self.actor(x))

ap=argparse.ArgumentParser(); ap.add_argument("checkpoint"); ap.add_argument("--config",default="configs/swift_base.yaml"); ap.add_argument("--out",default="exported_policy")
a=ap.parse_args(); cfg=load_config(a.config); ck=torch.load(a.checkpoint,map_location="cpu"); p=cfg["ppo"]
ac=ActorCritic(hidden=tuple(p["hidden_sizes"]),slope=float(p["leaky_relu_slope"])); ac.load_state_dict(ck["model"]); ac.eval()
n=ck["normalizer"]; wrapper=DeployActor(ac.actor,n["mean"].cpu(),n["var"].cpu(),float(n.get("clip",10.0))).eval()
script=torch.jit.script(wrapper); out=Path(a.out); out.mkdir(parents=True,exist_ok=True); script.save(str(out/"policy.ts"))
v=cfg["vehicle"]; metadata={"obs_dim":31,"action_dim":4,"mass_kg":v["mass"],"max_total_thrust_N":v["max_total_thrust"],"max_thrust_accel_mps2":v["max_total_thrust"]/v["mass"],"max_body_rate_rad_s":v["max_body_rate"],"checkpoint":a.checkpoint}
(out/"metadata.json").write_text(json.dumps(metadata,indent=2)); print(out/"policy.ts")
