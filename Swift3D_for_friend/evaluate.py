from __future__ import annotations
import argparse, json, torch
from src.swift3d.config import load_config
from src.swift3d.networks import ActorCritic
from src.swift3d.evaluation import evaluate
from train import get_device

ap=argparse.ArgumentParser(); ap.add_argument("checkpoint"); ap.add_argument("--config",default="configs/swift_base.yaml"); ap.add_argument("--episodes",type=int,default=1024)
a=ap.parse_args(); cfg=load_config(a.config); dev=get_device(cfg.get("device","auto"))
ck=torch.load(a.checkpoint,map_location=dev); p=cfg["ppo"]
model=ActorCritic(hidden=tuple(p["hidden_sizes"]),slope=float(p["leaky_relu_slope"])).to(dev); model.load_state_dict(ck["model"]); model.eval()
print(json.dumps(evaluate(model,cfg,dev,ck.get("normalizer"),a.episodes),indent=2))
