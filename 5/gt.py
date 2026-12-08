import numpy as np
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_pnm_gray(path: Path) -> np.ndarray:
    # minimal P5/P6 reader so this script only needs numpy + matplotlib
    data = path.read_bytes()
    tokens, pos = [], 0
    while len(tokens) < 4:
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        tokens.append(data[pos:end])
        pos = end
    pos += 1
    magic, w, h, maxval = tokens[0], int(tokens[1]), int(tokens[2]), int(tokens[3])
    dtype = ">u2" if maxval > 255 else "u1"
    channels = 3 if magic == b"P6" else 1
    img = np.frombuffer(data[pos:], dtype=dtype, count=w * h * channels).astype(np.float32)
    img = img.reshape(h, w, channels)
    if channels == 3:
        img = img @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    else:
        img = img[..., 0]
    return img / maxval


def read_pcm(path: Path):
    # Barron et al. ground truth format: "PC\n<w> <h>\n<max>\n" then float32 (u, v) pairs, little-endian
    data = path.read_bytes()
    lines = data.split(b"\n", 3)
    w, h = map(int, lines[1].split())
    flow = np.frombuffer(lines[3], dtype="<f4", count=w * h * 2).reshape(h, w, 2)
    return flow[..., 0], flow[..., 1]


def plot_quiver(image, u, v, title, out_path: Path, step=None):
    h, w = image.shape
    if step is None:
        step = max(1, min(h, w) // 40)
    ys, xs = np.mgrid[step // 2:h:step, step // 2:w:step]
    us, vs = u[ys, xs], v[ys, xs]

    fig, ax = plt.subplots(figsize=(8, 8 * h / w))
    ax.imshow(image, cmap="gray")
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

    image = read_pnm_gray(cur_dir / "sphere" / "sphere.0.ppm")
    u, v = read_pcm(cur_dir / "sphere" / "sphere.1.pcm")
    plot_quiver(image, u, v, "SPHERE: ground truth flow (sphere.1.pcm)", out_dir / "sphere_ground_truth.png")
    print(f"Saved sphere_ground_truth.png  (max |flow| = {np.hypot(u, v).max():.2f} px)")


if __name__ == "__main__":
    main()
