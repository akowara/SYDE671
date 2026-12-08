import re
import numpy as np
import cv2
from pathlib import Path

VALID_EXTENSIONS = {".pgm", ".ppm"}

def natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]

def read_images(folder: Path) -> np.ndarray:
    images = []
    for file in sorted(folder.iterdir(), key=natural_key):
        if file.is_file() and file.suffix.lower() in VALID_EXTENSIONS:
            gray = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                print(f"Warning: Could not read {file}")
                continue
            images.append(gray.astype(np.float32) / 255.0)
    return np.array(images)

def get_optical_flow_folder(images, window_size):
    n = len(images)
    flows = []
    for i in range(n-1):
        optical_flow = lucas_kanade(images[i], images[i+1], window_size)
        flows.append(optical_flow)
    return np.array(flows)
    
def lucas_kanade(image0, image1, window_size, threshold = 0.01):
    q = (window_size[0]//2, window_size[1]//2)
    Ix = (image0[:,2:] - image0[:, :-2])/2
    Iy = (image0[2:,:] - image0[:-2, :])/2
    It = image1 - image0
    Ix = np.pad(Ix, ((0,0), (1,1)), mode='constant')
    Iy = np.pad(Iy, ((1,1), (0,0)), mode='constant')

    Ixx = Ix*Ix
    Ixy = Ix*Iy
    Iyy = Iy*Iy
    Ixt = Ix*It
    Iyt = Iy*It

    sum_Ixx = cv2.boxFilter(Ixx, ddepth=-1, ksize =window_size, normalize=False, borderType=cv2.BORDER_CONSTANT)
    sum_Ixy = cv2.boxFilter(Ixy, ddepth=-1, ksize =window_size, normalize=False, borderType=cv2.BORDER_CONSTANT)
    sum_Iyy = cv2.boxFilter(Iyy, ddepth=-1, ksize =window_size, normalize=False, borderType=cv2.BORDER_CONSTANT)
    sum_Ixt = cv2.boxFilter(Ixt, ddepth=-1, ksize =window_size, normalize=False, borderType=cv2.BORDER_CONSTANT)
    sum_Iyt = cv2.boxFilter(Iyt, ddepth=-1, ksize =window_size, normalize=False, borderType=cv2.BORDER_CONSTANT)

    lambda_min = smallest_eigenvalue(sum_Ixx, sum_Ixy, sum_Iyy)

    valid = lambda_min >= threshold
    valid[:q[1], :] = False
    valid[-q[1]:, :] = False
    valid[:, :q[0]] = False
    valid[:, -q[0]:] = False

    det = sum_Ixx * sum_Iyy - sum_Ixy ** 2
    safe_det = np.where(valid, det, 1.0)
    u = -(sum_Iyy * sum_Ixt - sum_Ixy * sum_Iyt) / safe_det
    v = -(sum_Ixx * sum_Iyt - sum_Ixy * sum_Ixt) / safe_det

    u[~valid] = 0
    v[~valid] = 0
    return u, v

def smallest_eigenvalue(a, b, c):
    trace = a + c
    det = a * c - b * b
    disc = np.maximum((trace / 2) ** 2 - det, 0)
    return trace / 2 - np.sqrt(disc)

def plot_quiver(image, u, v, title, out_path: Path, step=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
        ("synth", "synth_000.pgm", "synth_001.pgm", [(5, 5), (9, 9), (15, 15), (21, 21)]),
        ("sphere", "sphere.0.ppm", "sphere.1.ppm", [(9, 9), (15, 15), (21, 21), (25, 25)]),
        ("corridor", "bt.000.pgm", "bt.001.pgm", [(9, 9), (15, 15), (21, 21), (25, 25)]),
    ]

    for folder, f0, f1, window_sizes in experiments:
        imgs = []
        for f in (f0, f1):
            gray = cv2.imread(str(cur_dir / folder / f), cv2.IMREAD_GRAYSCALE)
            if gray is None:
                raise FileNotFoundError(cur_dir / folder / f)
            imgs.append(gray.astype(np.float32) / 255.0)

        for ws in window_sizes:
            u, v = lucas_kanade(imgs[0], imgs[1], ws)
            name = f"{folder}_{ws[0]}x{ws[1]}"
            plot_quiver(imgs[0], u, v, f"{folder.upper()}: {f0} -> {f1}, window {ws[0]}x{ws[1]}",
                        out_dir / f"{name}.png")
            print(f"Saved {name}.png  (max |flow| = {np.hypot(u, v).max():.2f} px)")


if __name__ == "__main__":
    main()
