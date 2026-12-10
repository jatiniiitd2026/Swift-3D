import unittest
from pathlib import Path

import torch

from src.swift3d.config import load_config
from src.swift3d.track import Track
from train_demo import make_env


class DemoGeometryTest(unittest.TestCase):
    def test_mirrored_course_has_reflected_corner_order(self):
        reflection = torch.tensor([1.0, -1.0, 1.0])
        paths = sorted(Path("tracks/demo").glob("*_ccw.yaml"))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(path=path):
                original = Track(path, torch.device("cpu"))
                mirrored = Track(path.with_name(path.name.replace("_ccw", "_cw")), torch.device("cpu"))
                torch.testing.assert_close(mirrored.center, original.center * reflection)
                torch.testing.assert_close(mirrored.normal, original.normal * reflection)
                torch.testing.assert_close(mirrored.corners, original.corners[:, [1, 0, 3, 2]] * reflection)

    def test_first_gate_spawns_behind_and_has_direction(self):
        cfg = load_config("configs/demo_crazyflie.yaml")
        for direction in ("ccw", "cw"):
            with self.subTest(direction=direction):
                env = make_env(cfg, torch.device("cpu"), 1, 16, False, direction)
                center, normal, *_ = env.track.gather(env.gate_idx)
                signed_distance = ((env.state["pos"] - center) * normal).sum(-1)
                self.assertTrue((env.gate_idx == 0).all())
                self.assertTrue((signed_distance < -0.6).all())
                self.assertTrue((normal.norm(dim=-1) > 0.99).all())


if __name__ == "__main__":
    unittest.main()
