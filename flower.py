#!/usr/bin/env python3
"""
Photorealistic rotating 3D rose  (numpy + PyVista/VTK)

Install:
    pip install numpy pyvista imageio imageio-ffmpeg

Run:
    python photoreal_flower.py                 # renders rose.mp4 (offscreen)
    python photoreal_flower.py --gif rose.gif  # renders a GIF instead
    python photoreal_flower.py --live          # interactive rotating window
    python photoreal_flower.py --frames 240 --size 1920 1080 --seed 7

Everything geometric (petals, veins, colors, leaves, stem, dew) is generated
procedurally with numpy; PyVista only does the physically based rendering.
"""
import argparse
import warnings
import numpy as np

warnings.filterwarnings("ignore", message=".*extract_surface.*")
import pyvista as pv

GOLDEN_ANGLE = np.deg2rad(137.50776405)


# --------------------------------------------------------------------------
# small numpy helpers
# --------------------------------------------------------------------------
def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def mix(c0, c1, t):
    c0, c1 = np.asarray(c0, float), np.asarray(c1, float)
    return c0 + (c1 - c0) * t[..., None]


def value_noise(shape, rng, octaves=4):
    """Cheap fractal noise on a grid (bilinear-upsampled random lattices)."""
    out = np.zeros(shape)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        n = 3 * 2 ** o
        lat = rng.random((n + 1, n + 1))
        ys = np.linspace(0, n, shape[0])
        xs = np.linspace(0, n, shape[1])
        y0, x0 = np.floor(ys).astype(int).clip(0, n - 1), np.floor(xs).astype(int).clip(0, n - 1)
        fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
        a = lat[y0][:, x0]
        b = lat[y0][:, x0 + 1]
        c = lat[y0 + 1][:, x0]
        d = lat[y0 + 1][:, x0 + 1]
        out += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        total += amp
        amp *= 0.5
    return out / total


def to_polydata(X, Y, Z, rgb):
    """(nu,nv) coordinate grids + (nu,nv,3) colors -> triangulated PolyData."""
    grid = pv.StructuredGrid(X, Y, Z)
    grid.point_data["RGB"] = (np.clip(rgb, 0, 1).transpose(1, 0, 2).reshape(-1, 3) * 255).astype(np.uint8)
    return grid.extract_surface().triangulate()


def place(local, tilt, yaw, base_r, base_h):
    """Put a petal (local x=width, y=length, z=outward normal) onto the flower."""
    x, y, z = local
    ey = np.array([0, np.sin(tilt), np.cos(tilt)])    # length direction
    ez = np.array([0, np.cos(tilt), -np.sin(tilt)])   # outward normal
    P = x[..., None] * np.array([1, 0, 0]) + y[..., None] * ey + z[..., None] * ez
    P = P + np.array([0, base_r, base_h])
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    P = P @ R.T
    return P[..., 0], P[..., 1], P[..., 2]


# --------------------------------------------------------------------------
# organ generators
# --------------------------------------------------------------------------
def rose_petal(length, width, cup, curl, ripple, frac, rng, nu=44, nv=37, pal=None):
    u = np.linspace(0, 1, nu)[:, None] * np.ones((1, nv))
    v = np.linspace(-1, 1, nv)[None, :] * np.ones((nu, 1))

    # outline: narrow claw at the base, broad rounded shoulders, round tip
    w = width * (u ** 0.55) * (1 - u ** 5) ** 0.55
    x = v * w
    y = length * u
    # cupping across the width (edges bend inward) + curl at tip (outward)
    z = -cup * (v ** 2) * w * (0.4 + u)
    z += curl * length * u ** 2.2
    # ruffled, wavy margin
    phase = rng.uniform(0, 2 * np.pi)
    z += ripple * length * np.sin(4.5 * np.pi * v + phase) * np.abs(v) ** 2.5 * u ** 2
    z += 0.03 * length * (value_noise(u.shape, rng, 3) - 0.5)  # organic irregularity

    # --- procedural velvet color ---
    base, mid, tip = (np.array(c, float) for c in (pal or PALETTES['red']))
    t = smoothstep(0.0, 1.0, u) * 0.85 + 0.15 * frac
    col = mix(mid, tip, smoothstep(0.35, 1.0, t))
    col = mix(base, col, smoothstep(0.0, 0.35, u))
    # venation (fan of fine veins from the base)
    ang = np.arctan2(v * 0.6, u + 0.05)
    veins = 0.5 + 0.5 * np.cos(ang * 38 + 3 * value_noise(u.shape, rng, 2))
    col *= (1 - 0.18 * veins * smoothstep(0.1, 0.6, u))[..., None]
    # edge lightening / translucency & mottling
    col = col + 0.10 * (np.abs(v) ** 6 * u)[..., None] * np.array([1.0, 0.4, 0.4])
    col *= (0.88 + 0.24 * value_noise(u.shape, rng, 4))[..., None]
    # inner petals deeper/darker (self-shadowing look)
    col *= (0.55 + 0.45 * frac)
    return (x, y, z), col


def leaf_shape(length, width, rng, nu=50, nv=25):
    u = np.linspace(0, 1, nu)[:, None] * np.ones((1, nv))
    v = np.linspace(-1, 1, nv)[None, :] * np.ones((nu, 1))
    w = width * np.sin(np.pi * u ** 0.8) ** 0.9 * (1 - 0.4 * u)
    x = v * w
    y = length * u
    z = 0.18 * length * u ** 2 * 1.0 - 0.35 * np.abs(v) * w  # arch + V-fold along midrib
    # serrated margin
    x = x * (1 + 0.07 * np.sin(u * 55) * np.abs(v) ** 3)
    # color
    col = mix([0.04, 0.20, 0.04], [0.14, 0.40, 0.10], smoothstep(0, 1, u) * (0.6 + 0.4 * (1 - np.abs(v))))
    mid = np.exp(-(v * 7) ** 2)
    sec = np.abs(np.sin((u * 14 - np.abs(v) * 3) * np.pi)) ** 8 * (np.abs(v) > 0.05)
    col = mix(col, np.array([0.45, 0.62, 0.30]), np.clip(mid * 0.8 + sec * 0.25, 0, 1))
    col *= (0.85 + 0.3 * value_noise(u.shape, rng, 4))[..., None]
    return (x, y, z), col


def sepal_shape(length, width, rng):
    (x, y, z), col = leaf_shape(length, width, rng, 40, 17)
    x = x * 0.6
    col = col * 0.9
    return (x, y, z), col


# --------------------------------------------------------------------------
# build the whole scene
# --------------------------------------------------------------------------
PALETTES = {
    "red":   ([0.30, 0.00, 0.03], [0.62, 0.02, 0.09], [0.93, 0.18, 0.28]),
    "pink":  ([0.55, 0.12, 0.25], [0.90, 0.38, 0.55], [1.00, 0.72, 0.80]),
    "sun":   ([0.60, 0.30, 0.03], [0.95, 0.65, 0.10], [1.00, 0.88, 0.40]),
    "cream": ([0.65, 0.50, 0.40], [0.95, 0.88, 0.80], [1.00, 0.97, 0.93]),
}


def build_rose_head(rng, n_petals, pal, nu=38, nv=31):
    """One rose head in local coords (z up, base near origin).
    Returns (mesh parts, dew candidates as [(center, radius), ...])."""
    parts, outer, dew = [], [], []

    for k in range(n_petals):
        frac = k / (n_petals - 1)
        f = frac ** 1.1
        length = 0.55 + 0.95 * frac ** 0.8 + rng.normal(0, 0.02)
        width = length * (0.82 + 0.1 * (1 - frac))
        tilt = np.deg2rad(4 + 82 * f ** 1.25 + rng.normal(0, 2))
        cup = 1.6 - 1.0 * frac
        curl = 0.04 + 0.55 * frac ** 2.2
        ripple = 0.015 + 0.10 * frac
        yaw = k * GOLDEN_ANGLE + rng.normal(0, 0.03)
        base_r = 0.03 + 0.20 * frac
        base_h = 0.12 * (1 - frac) - 0.03 * frac

        local, col = rose_petal(length, width, cup, curl, ripple, frac, rng, nu=nu, nv=nv, pal=pal)
        X, Y, Z = place(local, tilt, yaw, base_r, base_h)
        m = to_polydata(X, Y, Z, col)
        parts.append(m)
        if frac > 0.55:
            outer.append(m)

    for i in range(5):  # sepals
        local, col = sepal_shape(1.0 + rng.normal(0, 0.05), 0.28, rng)
        tilt = np.deg2rad(125 + rng.normal(0, 6))
        X, Y, Z = place(local, tilt, i * 2 * np.pi / 5 + 0.3, 0.22, -0.06)
        parts.append(to_polydata(X, Y, Z, col))

    # receptacle
    t = np.linspace(0, 1, 30)[:, None]
    a = np.linspace(0, 2 * np.pi, 40)[None, :]
    r = 0.27 * np.sin(np.pi * (0.15 + 0.85 * t) * 0.9) ** 0.6 * (1 - 0.3 * t)
    X = r * np.cos(a); Y = r * np.sin(a); Z = -0.05 - 0.55 * t * np.ones_like(a)
    col = mix([0.08, 0.28, 0.07], [0.12, 0.38, 0.09], t * np.ones_like(a))
    parts.append(to_polydata(X, Y, Z, col))

    # dew candidates on outer petals
    for m in outer:
        m = m.compute_normals(inplace=False, auto_orient_normals=False)
        nrm, pts = m.point_data["Normals"], m.points
        cand = np.where((np.abs(nrm[:, 2]) > 0.6) & (pts[:, 2] > 0.1))[0]
        if len(cand) and rng.random() < 0.5:
            for _ in range(rng.integers(1, 3)):
                i = rng.choice(cand)
                rad = rng.uniform(0.018, 0.05)
                dew.append((pts[i] + np.sign(nrm[i, 2]) * nrm[i] * rad * 0.6, rad))
    return parts, dew


def frame_from_dir(d, roll):
    """Rows e1,e2,d: maps local (x,y,z) -> x*e1 + y*e2 + z*d."""
    d = d / np.linalg.norm(d)
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(a, d); e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    c, s = np.cos(roll), np.sin(roll)
    return np.array([c * e1 + s * e2, -s * e1 + c * e2, d])


def rgb_fill(mesh, color):
    mesh.clear_data()
    mesh.point_data["RGB"] = np.tile((np.array(color) * 255).astype(np.uint8), (mesh.n_points, 1))
    return mesh


def build_bouquet(rng, n_petals=56, n_flowers=4):
    C = np.array([0.0, 0.0, -6.5])            # where all stems converge
    names = ["red", "pink", "sun", "cream"]
    heights = [0.5, -0.3, 0.7, -0.5]
    R, scale, z_rib = 1.9, 0.85, -4.3
    parts, drops, stem_pts = [], [], []

    for i in range(n_flowers):
        theta = i * 2 * np.pi / n_flowers + 0.5 + rng.normal(0, 0.12)
        H = np.array([R * np.cos(theta), R * np.sin(theta), heights[i % 4] + rng.normal(0, 0.1)])
        d = (H - C) / np.linalg.norm(H - C)
        M = frame_from_dir(d, rng.uniform(0, 2 * np.pi))

        head, dew = build_rose_head(rng, n_petals, PALETTES[names[i % 4]])
        for m in head:
            m = m.copy()
            m.points = (m.points @ M) * scale + H
            parts.append(m)
        for c, rad in dew:
            drops.append(pv.Sphere(radius=rad * scale, center=(c @ M) * scale + H,
                                   theta_resolution=24, phi_resolution=24))

        # curved stem from the bundle point up into the flower
        T = H - d * 0.55 * scale
        sway = np.array([-d[1], d[0], 0.0]) * rng.uniform(-0.3, 0.3)
        Q = (C + T) / 2 + sway
        s = np.linspace(0, 1, 50)[:, None]
        pts = (1 - s) ** 2 * C + 2 * (1 - s) * s * Q + s ** 2 * T
        spline = pv.Spline(pts, 120)
        stem = rgb_fill(spline.tube(radius=0.075, n_sides=16).triangulate(),
                        np.array([0.07, 0.25, 0.06]) * rng.uniform(0.9, 1.2))
        parts.append(stem)
        stem_pts.append(spline.points)

        # leaves along the stem, drooping outward
        for sf, side in [(0.50, 0.9), (0.68, -0.9), (0.84, 0.6)]:
            p = spline.points[int(sf * (spline.n_points - 1))]
            sc = rng.uniform(0.75, 1.0)
            (x, y, z), col = leaf_shape(1.9 * sc, 0.65 * sc, rng)
            X, Y, Z = place((x, y, z), np.deg2rad(rng.uniform(52, 68)),
                            theta - np.pi / 2 + side + rng.normal(0, 0.15), 0.0, 0.0)
            parts.append(to_polydata(X + p[0], Y + p[1], Z + p[2], col))

    # ribbon tying the stems
    rad = 0.0
    for sp in stem_pts:
        k = np.argmin(np.abs(sp[:, 2] - z_rib))
        rad = max(rad, np.linalg.norm(sp[k, :2]))
    ribbon = pv.Cylinder(center=(0, 0, z_rib), direction=(0, 0, 1), radius=rad + 0.12,
                         height=0.45, resolution=64, capping=False).triangulate()
    parts.append(rgb_fill(ribbon, [0.55, 0.03, 0.18]))

    flower = pv.merge(parts, merge_points=False)
    dew = pv.merge(drops) if drops else None
    return flower, dew


# --------------------------------------------------------------------------
# procedural HDR-ish environment (equirectangular) for image-based lighting
# --------------------------------------------------------------------------
def make_environment(h=256, w=512):
    th = np.linspace(0, np.pi, h)[:, None]          # 0 top .. pi bottom
    ph = np.linspace(0, 2 * np.pi, w)[None, :]
    up = np.cos(th) * np.ones_like(ph)
    sky = mix([0.55, 0.62, 0.72], [0.95, 0.88, 0.80], smoothstep(-0.3, 1.0, up))
    sky = np.clip(sky * 0.9, 0, 1)
    # big warm softbox (key) + cool fill + dark ground bounce
    def blob(theta0, phi0, size):
        d = np.arccos(np.clip(np.cos(th) * np.cos(theta0) +
                              np.sin(th) * np.sin(theta0) * np.cos(ph - phi0), -1, 1))
        return np.exp(-(d / size) ** 4)
    sky += blob(0.9, 0.8, 0.45)[..., None] * np.array([1.0, 0.85, 0.65]) * 1.2
    sky += blob(1.4, 3.9, 0.55)[..., None] * np.array([0.45, 0.6, 0.9]) * 0.5
    ground = smoothstep(0.0, -0.5, up)[..., None]
    sky = sky * (1 - ground) + np.array([0.08, 0.07, 0.06]) * ground
    return pv.Texture(np.clip(sky * 255, 0, 255).astype(np.uint8))


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
def setup_plotter(flower, dew, size, off_screen):
    pl = pv.Plotter(off_screen=off_screen, window_size=list(size), lighting="none")
    pl.set_background("#07080b", top="#2b3040")

    # Image-based lighting (needs a recent VTK/PyVista; fall back gracefully)
    try:
        pl.set_environment_texture(make_environment(), is_srgb=True)
    except Exception as e:
        print("Environment lighting unavailable:", e)

    pl.add_mesh(
        flower, scalars="RGB", rgb=True, smooth_shading=True,
        pbr=True, metallic=0.0, roughness=0.42, diffuse=1.0,
    )
    if dew is not None:
        pl.add_mesh(dew, color="white", pbr=True, metallic=0.0, roughness=0.03,
                    opacity=0.35, smooth_shading=True)

    # Key + rim lights (soft, warm/cool split)
    key = pv.Light(position=(10, -8, 10), focal_point=(0, 0, -1.5), color=(1.0, 0.93, 0.82), intensity=0.9)
    rim = pv.Light(position=(-10, 10, 4), focal_point=(0, 0, -1.5), color=(0.6, 0.72, 1.0), intensity=0.5)
    pl.add_light(key); pl.add_light(rim)

    # Post effects (each wrapped: availability depends on VTK version)
    for fn, kw in [("enable_depth_peeling", dict(number_of_peels=8)),
                   ("enable_ssao", dict(radius=0.5, bias=0.01, kernel_size=256, blur=True)),
                   ("enable_anti_aliasing", dict(aa_type="fxaa")),
                   ("enable_shadows", {})]:
        try:
            getattr(pl, fn)(**kw)
        except Exception as e:
            print(f"{fn} skipped: {e}")
    return pl


def orbit_position(angle, radius=11.5, height=3.0, target=(0, 0, -1.5)):
    t = np.array(target)
    return (t[0] + radius * np.cos(angle), t[1] + radius * np.sin(angle), t[2] + height)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", action="store_true", help="render to a video file instead of a live window")
    ap.add_argument("--speed", type=float, default=0.5, help="live rotation speed (degrees per frame)")
    ap.add_argument("--gif", default=None, help="write a GIF to this path")
    ap.add_argument("--out", default="rose.mp4", help="mp4 output path")
    ap.add_argument("--frames", type=int, default=180)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", type=int, nargs=2, default=[1280, 960])
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--petals", type=int, default=56, help="petals per flower")
    ap.add_argument("--flowers", type=int, default=4)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    print("Generating geometry...")
    flower, dew = build_bouquet(rng, args.petals, args.flowers)
    print(f"  {flower.n_points:,} vertices, {flower.n_cells:,} triangles")

    live = not (args.video or args.gif)
    pl = setup_plotter(flower, dew, args.size, off_screen=not live)
    target = (0, 0, -1.5)
    pl.camera.focal_point = target
    pl.camera.up = (0, 0, 1)
    pl.camera.view_angle = 30

    if live:
        pl.camera.position = orbit_position(0)
        pl.add_text("Drag = orbit/zoom  |  Q or close window = quit", font_size=8, color="white")
        pl.show(auto_close=False, interactive_update=True, title="Photoreal Rose")
        print("Spinning forever - close the window to stop.")
        try:
            while not getattr(pl, "_closed", False):
                pl.camera.Azimuth(args.speed)      # relative spin: mouse dragging still works
                pl.renderer.ResetCameraClippingRange()
                pl.update()
        except KeyboardInterrupt:
            pass
        finally:
            pl.close()
        return

    out_path = args.gif or args.out
    if args.gif:
        pl.open_gif(args.gif, fps=args.fps)
    else:
        try:
            pl.open_movie(args.out, framerate=args.fps, quality=9)
        except Exception as e:
            print(f"MP4 writer unavailable ({e.__class__.__name__}). "
                  "Run: pip install imageio-ffmpeg   -- falling back to GIF.")
            out_path = args.out.rsplit(".", 1)[0] + ".gif"
            pl.open_gif(out_path, fps=min(args.fps, 25))
    pl.camera.position = orbit_position(0)
    pl.show(auto_close=False)
    for i in range(args.frames):
        a = 2 * np.pi * i / args.frames
        pl.camera.position = orbit_position(a, height=3.0 + 0.8 * np.sin(a))  # gentle bob
        pl.write_frame()
        if i % 20 == 0:
            print(f"  frame {i}/{args.frames}")
    pl.close()
    print("Saved:", out_path)


if __name__ == "__main__":
    main()
