import numpy as np
import cv2
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def horn_schunk(image0, image1, lam=150, num_iters=100):
    Ix = (image0[:, 2:] - image0[:, :-2]) / 2
    Iy = (image0[2:, :] - image0[:-2, :]) / 2
    It = image1 - image0
    Ix = np.pad(Ix, ((0, 0), (1, 1)), mode='constant')
    Iy = np.pad(Iy, ((1, 1), (0, 0)), mode='constant')

    u = np.zeros_like(image0)
    v = np.zeros_like(image0)

    denom = 4 * lam + Ix**2 + Iy**2

    average_kernel = np.array([[0, 0.25, 0],
                               [0.25, 0, 0.25],
                               [0, 0.25, 0]], dtype=np.float32)

    for _ in range(num_iters):
        u_bar = cv2.filter2D(u, -1, average_kernel)
        v_bar = cv2.filter2D(v, -1, average_kernel)
        frac = (Ix * u_bar + Iy * v_bar + It) / denom
        u = u_bar - Ix * frac
        v = v_bar - Iy * frac
    return u, v


def plot_quiver(image, u, v, title, out_path: Path, step=None):
    h, w = image.shape
    if step is None:
        step = max(1, min(h, w) // 40)
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
    us, vs = u[ys, xs], v[ys, xs]

    fig, ax = plt.subplots(figsize=(8, 8 * h / w))
    ax.imshow(image, cmap="gray")
    # angles="xy" with imshow's downward y-axis makes +v point down, matching image coords
    ax.quiver(xs, ys, us, vs, color="red", angles="xy", scale_units="xy", scale=None, width=0.003)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    cur_dir = Path(__file__).resolve().parent
    out_dir = cur_dir / "quiver_plots"
    out_dir.mkdir(exist_ok=True)

    experiments = [
        ("synth", "synth_000.pgm", "synth_001.pgm"),
        ("sphere", "sphere.0.ppm", "sphere.1.ppm"),
        ("corridor", "bt.000.pgm", "bt.001.pgm"),
    ]
    lams = [1, 10, 100, 150, 200]
    num_iters = 200

    for folder, f0, f1 in experiments:
        imgs = []
        for f in (f0, f1):
            gray = cv2.imread(str(cur_dir / folder / f), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(cur_dir / folder / f)
            # keep 0-255 intensity scale so lambda values are meaningful
            imgs.append(gray.astype(np.float32))

        for lam in lams:
            u, v = horn_schunk(imgs[0], imgs[1], lam=lam, num_iters=num_iters)
            name = f"hs_{folder}_lam{lam}"
            plot_quiver(imgs[0], u, v,
                        f"{folder.upper()}: {f0} -> {f1}, Horn-Schunck λ={lam}, {num_iters} iters",
                        out_dir / f"{name}.png")
            print(f"Saved {name}.png  (max |flow| = {np.hypot(u, v).max():.2f} px)")


if __name__ == "__main__":
    main()
