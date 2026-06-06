#!/usr/bin/env python3
# pip install numpy matplotlib

import os
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save to file without opening a GUI window.
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np

BG = "#050816"


def get_desktop_dir() -> Path:
    """Best-effort Desktop detection for Windows/macOS/Linux."""
    home = Path.home()
    candidates = [
        home / "Desktop",
        home / "OneDrive" / "Desktop",
    ]

    if os.name == "nt":
        userprofile = os.environ.get("USERPROFILE")
        if userprofile:
            candidates.append(Path(userprofile) / "Desktop")

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate

    # Fallback: create ~/Desktop if it doesn't exist.
    fallback = home / "Desktop"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def sieve(limit: int) -> np.ndarray:
    """Simple sieve of Eratosthenes."""
    prime = np.ones(limit + 1, dtype=bool)
    prime[:2] = False
    for p in range(2, int(limit**0.5) + 1):
        if prime[p]:
            prime[p * p : limit + 1 : p] = False
    return prime


def mandelbrot(width=1000, height=700, max_iter=170):
    """Smooth Mandelbrot escape-time image."""
    xmin, xmax, ymin, ymax = -2.3, 1.0, -1.35, 1.35

    x = np.linspace(xmin, xmax, width, dtype=np.float32)
    y = np.linspace(ymin, ymax, height, dtype=np.float32)
    C = (x[None, :] + 1j * y[:, None]).astype(np.complex64)
    Z = np.zeros_like(C)
    smooth = np.full(C.shape, float(max_iter), dtype=np.float32)
    mask = np.ones(C.shape, dtype=bool)

    for i in range(max_iter):
        Z[mask] = Z[mask] * Z[mask] + C[mask]
        abs2 = Z.real * Z.real + Z.imag * Z.imag
        escaped = (abs2 > 4.0) & mask

        if np.any(escaped):
            abs_z = np.sqrt(abs2[escaped])
            smooth[escaped] = i + 1 - np.log(np.log(abs_z)) / np.log(2.0)

        mask[escaped] = False
        if not mask.any():
            break

    return smooth, (xmin, xmax, ymin, ymax)


def newton_fractal(width=640, height=640, max_iter=30, tol=1e-6):
    """Newton fractal for z^4 - 1."""
    x = np.linspace(-1.8, 1.8, width, dtype=np.float32)
    y = np.linspace(-1.8, 1.8, height, dtype=np.float32)
    Z = (x[None, :] + 1j * y[:, None]).astype(np.complex64)

    roots = np.array([1 + 0j, 1j, -1 + 0j, -1j], dtype=np.complex64)
    steps = np.full(Z.shape, max_iter, dtype=np.int16)

    for i in range(max_iter):
        f = Z**4 - 1
        df = 4 * Z**3
        delta = np.divide(f, df, out=np.zeros_like(f), where=np.abs(df) > 1e-12)
        Z -= delta

        newly_converged = (steps == max_iter) & (np.abs(f) < tol)
        steps[newly_converged] = i

        if not (steps == max_iter).any():
            break

    root_index = np.argmin(
        np.abs(Z[..., None] - roots[None, None, :]),
        axis=-1,
    )

    palette = np.array(
        [
            [0.15, 0.90, 1.00],
            [1.00, 0.35, 0.80],
            [1.00, 0.92, 0.25],
            [0.35, 1.00, 0.55],
        ],
        dtype=np.float64,
    )

    rgb = palette[root_index]
    shade = 0.22 + 0.78 * (1.0 - steps / max_iter)
    rgb *= shade[..., None]

    return rgb, (-1.8, 1.8, -1.8, 1.8)


def lorenz_attractor(n=30000, dt=0.005):
    """RK4 integration of the Lorenz system."""
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    def f(state):
        x, y, z = state
        return np.array(
            [sigma * (y - x), x * (rho - z) - y, x * y - beta * z],
            dtype=np.float64,
        )

    pts = np.empty((n, 3), dtype=np.float64)
    pts[0] = np.array([0.1, 0.0, 0.0], dtype=np.float64)

    for i in range(1, n):
        s = pts[i - 1]
        k1 = f(s)
        k2 = f(s + 0.5 * dt * k1)
        k3 = f(s + 0.5 * dt * k2)
        k4 = f(s + dt * k3)
        pts[i] = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # Remove the early transient.
    return pts[1000:]


def sierpinski_chaos(n=70000, seed=7):
    """Chaos game Sierpiński triangle."""
    rng = np.random.default_rng(seed)
    vertices = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.5, np.sqrt(3.0) / 2.0],
        ],
        dtype=np.float32,
    )

    p = np.array([0.25, 0.2], dtype=np.float32)
    points = np.empty((n, 2), dtype=np.float32)

    for i in range(n):
        v = vertices[rng.integers(0, 3)]
        p = 0.5 * (p + v)
        points[i] = p

    return points[100:]


def hilbert_curve(order=7):
    """Generate a Hilbert curve as a point list."""
    pts = []

    def rec(x0, y0, xi, xj, yi, yj, n):
        if n <= 0:
            pts.append((x0 + (xi + yi) * 0.5, y0 + (xj + yj) * 0.5))
        else:
            rec(x0, y0, yi * 0.5, yj * 0.5, xi * 0.5, xj * 0.5, n - 1)
            rec(
                x0 + xi * 0.5,
                y0 + xj * 0.5,
                xi * 0.5,
                xj * 0.5,
                yi * 0.5,
                yj * 0.5,
                n - 1,
            )
            rec(
                x0 + xi * 0.5 + yi * 0.5,
                y0 + xj * 0.5 + yj * 0.5,
                xi * 0.5,
                xj * 0.5,
                yi * 0.5,
                yj * 0.5,
                n - 1,
            )
            rec(
                x0 + xi * 0.5 + yi,
                y0 + xj * 0.5 + yj,
                -yi * 0.5,
                -yj * 0.5,
                -xi * 0.5,
                -xj * 0.5,
                n - 1,
            )

    rec(0.0, 0.0, 1.0, 0.0, 0.0, 1.0, order)
    return np.array(pts, dtype=np.float64)


def ulam_spiral(size=301):
    """Ulam prime spiral."""
    limit = size * size
    prime = sieve(limit)
    grid = np.zeros((size, size), dtype=np.float64)

    x = y = size // 2
    num = 1

    directions = [(1, 0), (0, 1), (-1, 0), (0, -1)]
    d = 0
    step = 1

    while num < limit:
        for _ in range(2):
            dx, dy = directions[d % 4]
            for _ in range(step):
                if num >= limit:
                    break
                x += dx
                y += dy
                num += 1
                if prime[num]:
                    grid[y, x] = num
            d += 1
        step += 1

    return grid, limit


def build_figure():
    fig = plt.figure(figsize=(24, 14), dpi=220, facecolor=BG)
    gs = fig.add_gridspec(
        2,
        3,
        left=0.03,
        right=0.97,
        bottom=0.04,
        top=0.90,
        wspace=0.05,
        hspace=0.16,
    )

    # 1) Mandelbrot set
    ax = fig.add_subplot(gs[0, 0])
    mandel, extent = mandelbrot()
    ax.imshow(
        mandel,
        cmap="turbo",
        origin="lower",
        extent=extent,
        interpolation="bilinear",
        vmin=0,
        vmax=170,
    )
    ax.set_title("Mandelbrot Set", fontsize=14, fontweight="bold", pad=8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.set_facecolor(BG)

    # 2) Newton fractal
    ax = fig.add_subplot(gs[0, 1])
    newton, extent = newton_fractal()
    ax.imshow(
        newton,
        origin="lower",
        extent=extent,
        interpolation="bilinear",
    )
    ax.set_title("Newton Fractal: z^4 - 1", fontsize=14, fontweight="bold", pad=8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.set_facecolor(BG)

    # 3) Lorenz attractor
    ax = fig.add_subplot(gs[0, 2], projection="3d")
    pts = lorenz_attractor()
    segs = np.stack([pts[:-1], pts[1:]], axis=1)

    lc = Line3DCollection(segs, cmap="plasma", linewidth=0.6, alpha=0.95)
    lc.set_array(np.linspace(0, 1, len(segs), dtype=np.float32))
    lc.set_clim(0, 1)
    ax.add_collection3d(lc)

    mins = pts.min(axis=0)
    maxs = pts.max(axis=0)
    span = maxs - mins
    pad = span * 0.08 + 1e-9

    ax.set_xlim(mins[0] - pad[0], maxs[0] + pad[0])
    ax.set_ylim(mins[1] - pad[1], maxs[1] + pad[1])
    ax.set_zlim(mins[2] - pad[2], maxs[2] + pad[2])
    ax.view_init(elev=24, azim=135)

    ax.set_title("Lorenz Attractor", fontsize=14, fontweight="bold", pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    ax.set_facecolor(BG)

    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((0, 0, 0, 0))
        pane.set_edgecolor((1, 1, 1, 0.08))

    try:
        ax.set_box_aspect((1, 1, 0.75))
    except Exception:
        pass

    # 4) Sierpiński triangle via chaos game
    ax = fig.add_subplot(gs[1, 0])
    pts = sierpinski_chaos()
    colors = np.linspace(0, 1, len(pts), dtype=np.float32)
    ax.scatter(
        pts[:, 0],
        pts[:, 1],
        c=colors,
        cmap="cool",
        s=0.7,
        marker=".",
        linewidths=0,
        alpha=0.9,
    )
    ax.set_title("Chaos Game: Sierpiński Triangle", fontsize=14, fontweight="bold", pad=8)
    ax.set_aspect("equal", adjustable="box")
    ax.set_axis_off()
    ax.set_facecolor(BG)

    # 5) Hilbert curve
    ax = fig.add_subplot(gs[1, 1])
    pts = hilbert_curve()
    segs = np.stack([pts[:-1], pts[1:]], axis=1)

    lc = LineCollection(segs, cmap="hsv", linewidth=1.2, alpha=0.95)
    lc.set_array(np.linspace(0, 1, len(segs), dtype=np.float32))
    lc.set_clim(0, 1)
    ax.add_collection(lc)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Hilbert Curve (Order 7)", fontsize=14, fontweight="bold", pad=8)
    ax.set_axis_off()
    ax.set_facecolor(BG)

    # 6) Ulam prime spiral
    ax = fig.add_subplot(gs[1, 2])
    grid, limit = ulam_spiral()
    masked = np.ma.masked_equal(grid, 0)
    cmap = plt.get_cmap("inferno")
    cmap.set_bad(color=BG)

    ax.imshow(
        masked,
        cmap=cmap,
        norm=LogNorm(vmin=2, vmax=limit),
        origin="lower",
        interpolation="nearest",
    )
    ax.set_title("Ulam Prime Spiral", fontsize=14, fontweight="bold", pad=8)
    ax.set_axis_off()
    ax.set_facecolor(BG)

    fig.suptitle(
        "Mathematical Algorithm Visualisation Gallery",
        fontsize=24,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.935,
        "Fractals • Chaos • Recursion • Number Theory",
        ha="center",
        color="#9fb3c8",
        fontsize=11,
    )

    return fig


def main():
    desktop = get_desktop_dir()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = desktop / f"math_algorithm_gallery_{stamp}.png"

    fig = build_figure()
    fig.savefig(
        out_path,
        dpi=220,
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.08,
    )
    plt.close(fig)

    print(f"Saved image to:\n{out_path}")


if __name__ == "__main__":
    main()