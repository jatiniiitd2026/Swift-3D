"""Freeze the policy selected by analyze_validation.py into a self-contained package (CPU only).

Creates final_model/<policy>/ (refuses to overwrite) containing:
  checkpoint.pt (byte copy; the original is never modified), normalizer.pt, train_config.yaml,
  eval_config.yaml, inference.py, EVALUATION_PROTOCOL.md, SELECTION.md, LIMITATIONS.md,
  versions.json, SHA256SUMS
"""
from __future__ import annotations
import argparse, hashlib, json, platform, shutil, sys
from pathlib import Path
import torch, yaml

from evalkit.protocol import PROJECT_ROOT, POLICIES, CANONICAL_CONFIG, CANDIDATES

SEL = PROJECT_ROOT / "results/final_validation/summary/selection.json"

INFERENCE = '''"""Standalone deterministic inference for the frozen Swift3D policy (no simulator dependency).

    pol = FrozenPolicy("final_model/<name>")
    action = pol.act(raw_obs31)       # raw (un-normalised) 31-D observation -> 4-D action in [-1, 1]

Observation layout (31): position(3), velocity(3), rotation matrix row-major(9),
current-gate corners in body frame(12), previous action(4). No next-gate lookahead.
Action: [collective thrust, roll rate, pitch rate, yaw rate], tanh-squashed, deterministic (mean).
"""
import hashlib
from pathlib import Path
import torch
import torch.nn as nn


def _mlp(i, hidden, o, slope):
    layers, d = [], i
    for h in hidden:
        layers += [nn.Linear(d, h), nn.LeakyReLU(slope)]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class FrozenPolicy:
    def __init__(self, package_dir, device="cpu", verify_hash=True):
        p = Path(package_dir)
        ck_path = p / "checkpoint.pt"
        if verify_hash:
            want = (p / "CHECKPOINT_SHA256").read_text().split()[0]
            got = hashlib.sha256(ck_path.read_bytes()).hexdigest()
            if got != want:
                raise RuntimeError(f"checkpoint hash mismatch: {got} != {want}")
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        ppo = ck["config"]["ppo"]
        self.actor = _mlp(31, list(ppo["hidden_sizes"]), 4, float(ppo["leaky_relu_slope"])).to(device)
        self.actor.load_state_dict({k[len("actor."):]: v for k, v in ck["model"].items() if k.startswith("actor.")})
        self.actor.eval()
        n = ck["normalizer"]
        self.mean, self.std = n["mean"].to(device), torch.sqrt(n["var"].to(device) + 1e-8)
        self.clip = float(n.get("clip", 10.0))
        self.device = device

    @torch.no_grad()
    def act(self, raw_obs):
        x = torch.as_tensor(raw_obs, dtype=torch.float32, device=self.device)
        squeeze = x.dim() == 1
        x = x[None] if squeeze else x
        z = ((x - self.mean) / self.std).clamp(-self.clip, self.clip)
        a = torch.tanh(self.actor(z))
        return a[0] if squeeze else a
'''


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default=None, help="defaults to the rule-selected policy in selection.json")
    a = ap.parse_args()
    sel = json.loads(SEL.read_text())
    if sel.get("status") != "complete":
        sys.exit("selection incomplete")
    name = a.policy or sel["selected"]
    if name != sel["selected"]:
        sys.exit(f"Refusing: {name} is not the rule-selected policy ({sel['selected']}).")
    if name not in CANDIDATES:
        sys.exit("only general-purpose candidates can be frozen")
    src = PROJECT_ROOT / POLICIES[name][0]
    out = PROJECT_ROOT / "final_model" / name
    if out.exists():
        sys.exit(f"{out} exists; refusing to overwrite a frozen package")
    out.mkdir(parents=True)
    shutil.copy2(src, out / "checkpoint.pt")
    h = sha(out / "checkpoint.pt")
    assert h == sha(src)
    ck = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    torch.save(ck["normalizer"], out / "normalizer.pt")
    cfg = {k: v for k, v in ck["config"].items() if not k.startswith("_")}
    (out / "train_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    shutil.copy2(PROJECT_ROOT / CANONICAL_CONFIG, out / "eval_config.yaml")
    shutil.copy2(PROJECT_ROOT / "configs/swift_base.yaml", out / "eval_config_base_swift_base.yaml")
    (out / "inference.py").write_text(INFERENCE)
    (out / "CHECKPOINT_SHA256").write_text(f"{h}  checkpoint.pt  (source: {POLICIES[name][0]})\n")
    shutil.copy2(PROJECT_ROOT / "reports/MODEL_SELECTION_PROTOCOL.md", out / "EVALUATION_PROTOCOL.md")
    c = sel["candidates"]
    lines = [f"# Selection of `{name}`", "", f"Source checkpoint: `{POLICIES[name][0]}` (step {ck['step']:,})",
             f"SHA-256: `{h}`", "", "Rule: reports/MODEL_SELECTION_PROTOCOL.md (pre-registered 2026-11-26).", "",
             "| policy | S | 95% CI | L_CCW | L_CW | L_Mixed | pre-lap crash | crash | median lap s | track SD |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for p in sel["ranking"]:
        v = c[p]
        lines.append(f"| {p} | {100*v['S']:.2f} | [{100*v['S_ci95'][0]:.1f}, {100*v['S_ci95'][1]:.1f}] | {100*v['L_ccw']:.2f} | "
                     f"{100*v['L_cw']:.2f} | {100*v['L_mixed']:.2f} | {100*v['pre_lap_crash']:.2f} | {100*v['crash']:.2f} | "
                     f"{v['median_lap_time_s']:.2f} | {100*v['track_sd']:.1f} |")
    lines += ["", "Decision trail:"] + [f"* {t}" for t in sel["trail"]]
    (out / "SELECTION.md").write_text("\n".join(lines) + "\n")
    (out / "LIMITATIONS.md").write_text(LIMITATIONS)
    vers = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda_build": torch.version.cuda,
            "numpy": __import__("numpy").__version__, "platform": platform.platform()}
    (out / "versions.json").write_text(json.dumps(vers, indent=2))
    sums = [f"{sha(f)}  {f.name}" for f in sorted(out.iterdir()) if f.is_file() and f.name != "SHA256SUMS"]
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    for f in out.iterdir():
        f.chmod(0o444)
    print(f"frozen {name} -> {out}  sha256={h}")


LIMITATIONS = """# Known limitations (simulation-only policy)

* Simulation only. The simulator is a re-engineered quadrotor model whose aerodynamic, motor and
  low-level-controller coefficients are not system-identified for any physical drone. Not ready for physical deployment.
* Collision model is approximate: a crash is registered only when the drone crosses the *current target* gate's
  plane outside the opening but within 0.25 m of the frame extent. Non-target gates are not physical obstacles.
  The configured gate_frame_radius is unused.
* The 31-D actor observation contains only the current gate (no next-gate lookahead); gate-frame collisions on
  transitions between gates remain the dominant failure mode.
* Nominal evaluation has no observation noise, no domain randomisation, no latency and no wind.
* Validation uses 30 tracks (10 per category) from one geometry generator family; the track, not the episode,
  is the unit of generalisation.
* The validation set guided the selection of this checkpoint; validation numbers are therefore optimistic.
  Only the fresh test suite (tracks/final_test_v1, evaluated once after approval) gives an unbiased estimate.
"""

if __name__ == "__main__":
    main()
