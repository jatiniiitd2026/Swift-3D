from __future__ import annotations
import numpy as np


def estimate_gate_pose_ippe(image_corners: np.ndarray, gate_size_m: tuple[float,float], K: np.ndarray, dist=None):
    """Optional IPPE bridge. Requires OpenCV installed on the deployment computer.

    image_corners: 4x2 pixels in consistent clockwise order.
    Returns (rvec, tvec). This is deliberately separate from policy training.
    """
    try:
        import cv2
    except ImportError as e:
        raise RuntimeError("Install an OpenCV build appropriate for your platform to use IPPE.") from e
    w,h=gate_size_m
    object_pts=np.array([[-w/2,-h/2,0],[w/2,-h/2,0],[w/2,h/2,0],[-w/2,h/2,0]],dtype=np.float32)
    img=np.asarray(image_corners,dtype=np.float32)
    dist=np.zeros(5) if dist is None else np.asarray(dist)
    ok,rvec,tvec=cv2.solvePnP(object_pts,img,np.asarray(K,float),dist,flags=cv2.SOLVEPNP_IPPE)
    if not ok: raise RuntimeError("IPPE pose solve failed")
    return rvec.reshape(3),tvec.reshape(3)
