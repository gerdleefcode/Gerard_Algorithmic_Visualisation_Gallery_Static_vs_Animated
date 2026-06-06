#!/usr/bin/env python3
# pip install numpy matplotlib pillow
# Optional for MP4 output: install ffmpeg

import os
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save files without opening a GUI
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.collections import LineCollection
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.colors import LogNorm
import numpy as np

BG = "#050816"
TITLE = "#f4f7fb"
SUB = "#9fb3c8"

FRAMES = 90
FPS = 20
SAVE_DPI_MP4 = 120
SAVE_DPI_GIF = 90


def get_desktop_dir() -> Path:
    home = Path.home()
    candidates = [
        home / "Desktop",
        home / "OneDrive" / "Desktop",
    ]

    if os.name == "nt":
        userprofile = os.environ.get("USERPROFILE")
        if userprofile:
            candidates.append(Path(userprofile) / "Desktop")
            candidates.append(Path(userprofile) / "OneDrive" / "Desktop")

    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate

    fallback = home / "Desktop"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def smoothstep(t: float) -> float:
    return t * t * (3.0 - 2.0 * t)


def sieve(limit: int) -> np.ndarray:
    prime = np.ones(limit + 1, dtype=bool)
    prime[:2] = False
    for p in range(2, int(limit**0.5) + 1):
        if prime[p]:
            prime[p * p : limit + 1 : p] = False
    return prime


def mandelbrot(width=840, height=560, max_iter=100):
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


def newton_fractal(width=560, height=560, max_iter=28, tol=1e-6):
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

        converged = (steps == max_iter) & (np.abs(f) < tol)
        steps[converged] = i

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
        dtype=np.float32,
    )

    rgb = palette[root_index]
    shade = 0.22 + 0.78 * (1.0 - steps.astype(np.float32) / max_iter)
    rgb = np.clip(rgb * shade[..., None], 0.0, 1.0)

    return rgb.astype(np.float32), (-1.8, 1.8, -1.8, 1.8)


def lorenz_attractor(n=18000, dt=0.005):
    sigma, rho, beta = 10.0, 28.0, 8.0 / 3.0

    def f(state):
        x, y, z = state
        return np.array(
            [
                sigma * (y - x),
                x * (rho - z) - y,
                x * y - beta * z,
            ],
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

    return pts[1000:]


def sierpinski_chaos(n=55000, seed=7):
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
    limit = size * size
    prime = sieve(limit)
    grid = np.zeros((size, size), dtype=np.float32)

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


def hide_2d_axes(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def style_3d_ax(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    ax.set_facecolor(BG)

    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        try:
            axis.line.set_color((1, 1, 1, 0.08))
        except Exception:
            pass

    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor((0, 0, 0, 0))
        pane.set_edgecolor((1, 1, 1, 0.08))


def build_animation():
    desktop = get_desktop_dir()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = f"math_algorithm_animation_{stamp}"
    base_path = desktop / base_name

    print("Precomputing visuals...")

    mandel_img, mandel_extent = mandelbrot()
    newton_img, newton_extent = newton_fractal()
    lorenz_pts = lorenz_attractor()
    lorenz_segs = np.stack([lorenz_pts[:-1], lorenz_pts[1:]], axis=1)
    sier_pts = sierpinski_chaos()
    hilbert_pts = hilbert_curve(order=7)
    hilbert_segs = np.stack([hilbert_pts[:-1], hilbert_pts[1:]], axis=1)
    ulam_grid, ulam_limit = ulam_spiral(size=301)

    fig = plt.figure(figsize=(16, 9), dpi=120, facecolor=BG)
    fig.patch.set_facecolor(BG)

    gs = fig.add_gridspec(
        2,
        3,
        left=0.03,
        right=0.97,
        bottom=0.07,
        top=0.88,
        wspace=0.06,
        hspace=0.22,
    )

    ax_m = fig.add_subplot(gs[0, 0])
    ax_n = fig.add_subplot(gs[0, 1])
    ax_l = fig.add_subplot(gs[0, 2], projection="3d")
    ax_s = fig.add_subplot(gs[1, 0])
    ax_h = fig.add_subplot(gs[1, 1])
    ax_u = fig.add_subplot(gs[1, 2])

    # --- Mandelbrot ---
    im_m = ax_m.imshow(
        mandel_img,
        cmap="turbo",
        origin="lower",
        extent=mandel_extent,
        interpolation="bicubic",
        vmin=0,
        vmax=100,
    )
    ax_m.set_title(
        "Mandelbrot Set",
        fontsize=13,
        fontweight="bold",
        color=TITLE,
        pad=8,
    )
    ax_m.set_aspect("equal", adjustable="box")
    ax_m.set_facecolor(BG)
    hide_2d_axes(ax_m)

    # --- Newton ---
    im_n = ax_n.imshow(
        newton_img,
        origin="lower",
        extent=newton_extent,
        interpolation="bicubic",
    )
    ax_n.set_title(
        "Newton Fractal: z^4 - 1",
        fontsize=13,
        fontweight="bold",
        color=TITLE,
        pad=8,
    )
    ax_n.set_aspect("equal", adjustable="box")
    ax_n.set_facecolor(BG)
    hide_2d_axes(ax_n)

    # --- Lorenz ---
    lc_l = Line3DCollection(lorenz_segs[:1], cmap="plasma", linewidth=0.75, alpha=0.96)
    lc_l.set_array(np.array([0.0], dtype=np.float32))
    ax_l.add_collection3d(lc_l)

    mins = lorenz_pts.min(axis=0)
    maxs = lorenz_pts.max(axis=0)
    span = maxs - mins
    pad = span * 0.08 + 1e-9

    ax_l.set_xlim(mins[0] - pad[0], maxs[0] + pad[0])
    ax_l.set_ylim(mins[1] - pad[1], maxs[1] + pad[1])
    ax_l.set_zlim(mins[2] - pad[2], maxs[2] + pad[2])

    head_l = ax_l.scatter(
        [lorenz_pts[0, 0]],
        [lorenz_pts[0, 1]],
        [lorenz_pts[0, 2]],
        s=18,
        c="#ffffff",
        edgecolors="none",
        alpha=0.95,
    )

    ax_l.view_init(elev=24, azim=130)
    ax_l.set_title(
        "Lorenz Attractor",
        fontsize=13,
        fontweight="bold",
        color=TITLE,
        pad=8,
    )
    style_3d_ax(ax_l)

    try:
        ax_l.set_box_aspect((1, 1, 0.75))
    except Exception:
        pass

    # --- Sierpiński ---
    scat_s = ax_s.scatter(
        sier_pts[:1, 0],
        sier_pts[:1, 1],
        c=[0.0],
        cmap="cool",
        s=0.7,
        marker=".",
        linewidths=0,
        alpha=0.95,
    )
    ax_s.set_title(
        "Chaos Game: Sierpiński Triangle",
        fontsize=13,
        fontweight="bold",
        color=TITLE,
        pad=8,
    )
    ax_s.set_xlim(-0.05, 1.05)
    ax_s.set_ylim(-0.05, 0.95)
    ax_s.set_aspect("equal", adjustable="box")
    ax_s.set_facecolor(BG)
    hide_2d_axes(ax_s)

    # --- Hilbert ---
    lc_h = LineCollection(hilbert_segs[:1], cmap="hsv", linewidth=1.15, alpha=0.95)
    lc_h.set_array(np.array([0.0], dtype=np.float32))
    ax_h.add_collection(lc_h)

    head_h = ax_h.scatter(
        [hilbert_pts[0, 0]],
        [hilbert_pts[0, 1]],
        s=28,
        c="#ffffff",
        edgecolors="none",
        alpha=0.98,
    )

    ax_h.set_title(
        "Hilbert Curve",
        fontsize=13,
        fontweight="bold",
        color=TITLE,
        pad=8,
    )
    ax_h.set_xlim(-0.03, 1.03)
    ax_h.set_ylim(-0.03, 1.03)
    ax_h.set_aspect("equal", adjustable="box")
    ax_h.set_facecolor(BG)
    hide_2d_axes(ax_h)

    # --- Ulam ---
    ulam_cmap = plt.get_cmap("inferno")
    if hasattr(ulam_cmap, "copy"):
        ulam_cmap = ulam_cmap.copy()
    ulam_cmap.set_bad(BG)

    initial_threshold = 2
    initial_mask = (ulam_grid > 0) & (ulam_grid <= initial_threshold)
    im_u = ax_u.imshow(
        np.ma.masked_array(ulam_grid, mask=~initial_mask),
        cmap=ulam_cmap,
        norm=LogNorm(vmin=2, vmax=ulam_limit),
        origin="lower",
        interpolation="nearest",
    )
    ax_u.set_title(
        f"Ulam Prime Spiral  •  primes ≤ {initial_threshold}",
        fontsize=13,
        fontweight="bold",
        color=TITLE,
        pad=8,
    )
    ax_u.set_facecolor(BG)
    ax_u.set_aspect("equal", adjustable="box")
    hide_2d_axes(ax_u)

    fig.suptitle(
        "Animated Mathematical Algorithm Gallery",
        fontsize=22,
        fontweight="bold",
        color=TITLE,
        y=0.965,
    )
    fig.text(
        0.5,
        0.935,
        "Fractals • Chaos • Recursion • Number Theory",
        ha="center",
        color=SUB,
        fontsize=11,
    )
    status = fig.text(
        0.5,
        0.02,
        "",
        ha="center",
        va="bottom",
        color=SUB,
        fontsize=10,
        fontfamily="monospace",
    )

    start_center = (-0.5, 0.0)
    target_center = (-0.743643887037151, 0.13182590420533)

    def update(frame):
        p = frame / (FRAMES - 1)
        e = smoothstep(p)
        grow = 0.03 + 0.97 * e

        # Mandelbrot: zoom + pan
        cx = start_center[0] * (1.0 - e) + target_center[0] * e
        cy = start_center[1] * (1.0 - e) + target_center[1] * e
        zoom = 1.0 + 4.8 * (e**1.3)
        xw = (mandel_extent[1] - mandel_extent[0]) / zoom
        yw = (mandel_extent[3] - mandel_extent[2]) / zoom
        ax_m.set_xlim(cx - xw * 0.5, cx + xw * 0.5)
        ax_m.set_ylim(cy - yw * 0.5, cy + yw * 0.5)

        # Newton: breathing zoom
        pulse = 0.5 - 0.5 * np.cos(4.0 * np.pi * p)
        n_zoom = 1.0 + 0.85 * pulse
        half = 1.8 / n_zoom
        ax_n.set_xlim(-half, half)
        ax_n.set_ylim(-half, half)

        # Lorenz: reveal the attractor + rotate camera
        k_l = max(2, min(len(lorenz_segs), int(len(lorenz_segs) * grow)))
        lc_l.set_segments(lorenz_segs[:k_l])
        lc_l.set_array(np.linspace(0, 1, k_l, dtype=np.float32))

        head_idx_l = min(k_l, len(lorenz_pts) - 1)
        head_l._offsets3d = (
            [lorenz_pts[head_idx_l, 0]],
            [lorenz_pts[head_idx_l, 1]],
            [lorenz_pts[head_idx_l, 2]],
        )
        ax_l.view_init(
            elev=24 + 6.0 * np.sin(2.0 * np.pi * p),
            azim=130 + 340.0 * p,
        )

        # Sierpiński: point cloud grows
        k_s = max(10, min(len(sier_pts), int(len(sier_pts) * grow)))
        scat_s.set_offsets(sier_pts[:k_s])
        scat_s.set_array(np.linspace(0, 1, k_s, dtype=np.float32))

        # Hilbert: draw the curve progressively
        k_h = max(2, min(len(hilbert_segs), int(len(hilbert_segs) * grow)))
        lc_h.set_segments(hilbert_segs[:k_h])
        lc_h.set_array(np.linspace(0, 1, k_h, dtype=np.float32))

        head_idx_h = min(k_h, len(hilbert_pts) - 1)
        head_h.set_offsets(
            np.array(
                [[hilbert_pts[head_idx_h, 0], hilbert_pts[head_idx_h, 1]]],
                dtype=np.float64,
            )
        )

        # Ulam: reveal more primes over time
        ulam_progress = 0.002 + 0.998 * (e**1.8)
        threshold = int(2 + (ulam_limit - 2) * ulam_progress)
        visible = (ulam_grid > 0) & (ulam_grid <= threshold)
        im_u.set_data(np.ma.masked_array(ulam_grid, mask=~visible))
        ax_u.set_title(
            f"Ulam Prime Spiral  •  primes ≤ {threshold:,}",
            fontsize=13,
            fontweight="bold",
            color=TITLE,
            pad=8,
        )

        status.set_text(f"Frame {frame + 1:03d}/{FRAMES:03d}")

        return [im_m, im_n, lc_l, head_l, scat_s, lc_h, head_h, im_u, status]

    anim = animation.FuncAnimation(
        fig,
        update,
        frames=FRAMES,
        interval=1000 // FPS,
        blit=False,
        repeat=False,
    )

    print("Rendering animation... this may take a minute.")
    try:
        if shutil.which("ffmpeg"):
            out_path = base_path.with_suffix(".mp4")
            writer = animation.FFMpegWriter(
                fps=FPS,
                bitrate=4000,
                extra_args=["-pix_fmt", "yuv420p"],
            )
            anim.save(str(out_path), writer=writer, dpi=SAVE_DPI_MP4)
            print(f"Saved MP4 to:\n{out_path}")
            return

        out_path = base_path.with_suffix(".gif")
        writer = animation.PillowWriter(fps=FPS)
        anim.save(str(out_path), writer=writer, dpi=SAVE_DPI_GIF)
        print(f"Saved GIF to:\n{out_path}")

    except Exception as exc:
        print(f"MP4/GIF save failed: {exc}")
        raise
    finally:
        plt.close(fig)


def main():
    desktop = get_desktop_dir()
    print(f"Desktop folder: {desktop}")
    build_animation()


if __name__ == "__main__":
    main()