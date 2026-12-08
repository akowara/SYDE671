"""Compare LK and HS flow on the sphere against the ground truth in sphere/sphere.1.pcm."""
import sys
import types
from pathlib import Path

import numpy as np
import cv2

# hs.py imports matplotlib at module level for plotting; it isn't needed here
try:
    import matplotlib  # noqa: F401
except ImportError:
    stub = types.ModuleType("matplotlib")
    stub.use = lambda *a, **k: None
    sys.modules["matplotlib"] = stub
    sys.modules["matplotlib.pyplot"] = types.ModuleType("matplotlib.pyplot")

from lk import lucas_kanade
from hs import horn_schunk


def read_pcm(path: Path):
    # Barron et al. ground truth format: "PC\n<w> <h>\n<max>\n" then float32 (u, v) pairs, little-endian
    lines = path.read_bytes().split(b"\n", 3)
    w, h = map(int, lines[1].split())
    flow = np.frombuffer(lines[3], dtype="<f4", count=w * h * 2).reshape(h, w, 2)
    return flow[..., 0].astype(np.float64), flow[..., 1].astype(np.float64)


def errors(u, v, gu, gv):
    epe = np.hypot(u - gu, v - gv)
    # Barron angular error: angle between (u, v, 1) and (gu, gv, 1)
    cos = (u * gu + v * gv + 1) / np.sqrt((u**2 + v**2 + 1) * (gu**2 + gv**2 + 1))
    ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return epe, ang


def main():
    cur_dir = Path(__file__).resolve().parent
    gray = [cv2.imread(str(cur_dir / "sphere" / f), cv2.IMREAD_GRAYSCALE).astype(np.float32)
            for f in ("sphere.0.ppm", "sphere.1.ppm")]
    gu, gv = read_pcm(cur_dir / "sphere" / "sphere.1.pcm")
    sphere = np.hypot(gu, gv) > 1e-6  # background ground truth is ~0

    rows = []
    for ws in [(9, 9), (15, 15), (21, 21), (25, 25)]:
        u, v = lucas_kanade(gray[0] / 255.0, gray[1] / 255.0, ws)
        # LK sets flow to 0 where it is not computed, so score only the pixels it computed
        valid = (u != 0) | (v != 0)
        rows.append((f"LK {ws[0]}x{ws[1]}", u, v, valid))
    for lam in [1, 10, 100, 150, 200]:
        u, v = horn_schunk(gray[0], gray[1], lam=lam, num_iters=200)
        rows.append((f"HS lambda={lam}", u, v, np.ones_like(sphere)))
    # convergence check: larger lambda needs more iterations to spread the flow
    for lam in [10, 150]:
        u, v = horn_schunk(gray[0], gray[1], lam=lam, num_iters=2000)
        rows.append((f"HS lambda={lam} (2000 it)", u, v, np.ones_like(sphere)))

    print(f"{'method':<28}{'sphere EPE (px)':>17}{'sphere AE (deg)':>17}{'sphere density':>16}{'bg EPE (px)':>13}")
    for name, u, v, valid in rows:
        epe, ang = errors(u, v, gu, gv)
        s = sphere & valid
        b = ~sphere & valid
        print(f"{name:<28}{epe[s].mean():>17.2f}{ang[s].mean():>17.1f}{100 * s.sum() / sphere.sum():>15.0f}%"
              f"{epe[b].mean():>13.2f}")


if __name__ == "__main__":
    main()
