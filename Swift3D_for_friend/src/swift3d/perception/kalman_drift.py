from __future__ import annotations
import numpy as np


class TranslationalDriftKalman:
    """Six-state VIO drift filter matching the paper's Eqs. 12-14.

    x = [position drift(3), drift velocity(3)].
    The paper uses sigma_pos=0.05 and sigma_vel=0.1.
    """
    def __init__(self, dt: float=0.01, sigma_pos: float=0.05, sigma_vel: float=0.1):
        I=np.eye(3); Z=np.zeros((3,3))
        self.F=np.block([[I,dt*I],[Z,I]])
        self.Q=np.block([[sigma_pos*I,Z],[Z,sigma_vel*I]])
        self.x=np.zeros(6); self.P=np.zeros((6,6))

    def predict(self):
        self.x=self.F@self.x
        self.P=self.F@self.P@self.F.T+self.Q
        return self.x.copy()

    def update(self, z: np.ndarray, H: np.ndarray, R: np.ndarray):
        z=np.asarray(z,float); H=np.asarray(H,float); R=np.asarray(R,float)
        S=H@self.P@H.T+R
        K=self.P@H.T@np.linalg.inv(S)
        self.x=self.x+K@(z-H@self.x)
        self.P=(np.eye(6)-K@H)@self.P
        return self.x.copy()

    def correct_vio(self, position: np.ndarray, velocity: np.ndarray):
        return np.asarray(position)-self.x[:3], np.asarray(velocity)-self.x[3:]
