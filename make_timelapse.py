"""Turn a folder of PlantEye 3D scans (.ply) into a time-lapse video, represented as one scan per day.

    python make_timelapse.py my_scans --benches 2 6 --labels "water stress" "control"

Scans keep the names HortControl gives them (bench_dateTtime_full.ply, for example 2_20261124T100239_full.ply). Each bench
gets a row in the video, which ends by tilting up over the last scan. The plants are drawn in the same colours that the scanner measured.
"""
import argparse
import re
from datetime import datetime, timedelta
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from view_scan import BRIGHTNESS, read_scan, true_colour

SCANS = ""                       # optional: put the path to your scan folder here instead of typing it on the command line
WIDTH, MAX_HEIGHT, FPS = 1600, 960, 30
SIDE, TOP = 20, 80               # viewing angle above the bench, in degrees: during growth, and at the top of the tilt
CAMERA = 1.4                     # camera distance, in bench lengths
SMOOTH = 2                       # each frame is drawn this many times larger, then shrunk, for clean edges
MIN_PIECE = 40                   # loose pieces with fewer points than this are left out
BACKGROUND, BENCH, SHADOW, INK = (246, 247, 248), (223, 232, 235), 26, (36, 72, 140)


def choose_scans(folder, benches, hour, max_hours, utc_offset, start, end):
    """[(day, [one file per bench])], using the scan nearest `hour` local time and only days that every bench has."""
    best = {}
    for f in folder.glob("*.ply"):
        m = re.fullmatch(r"(\d+)_(\d{8}T\d{6})_\w+\.ply", f.name)
        if not m:
            continue
        when = datetime.strptime(m[2], "%Y%m%dT%H%M%S") + timedelta(hours=utc_offset)
        off, key = abs(when.hour + when.minute / 60 - hour), (when.date(), m[1])
        if off <= max_hours and (key not in best or off < best[key][0]):
            best[key] = (off, f)
    benches = benches or sorted({b for _, b in best}, key=int)
    days = [d for d in sorted({d for d, _ in best}) if all((d, b) in best for b in benches)]
    days = [d for d in days if (not start or str(d) >= start) and (not end or str(d) <= end)]
    return benches, [(d, [best[d, b][1] for b in benches]) for d in days]


def load(path, brightness):
    """Points in mm as (along the bench, away from the viewer, up), and their colours."""
    t = read_scan(path)
    if "segment_id" in t.dtype.names and len(t):
        _, piece, size = np.unique(t["segment_id"], return_inverse=True, return_counts=True)
        t = t[size[piece] >= MIN_PIECE]
    return np.stack([t["y"], -t["x"], t["z"]], 1).astype("f4"), true_colour(t, brightness)


class Camera:
    """Projects points onto the picture, scaled so that the whole box stays in view from SIDE to TOP."""

    def __init__(self, low, high, rows):
        self.low, self.high, self.centre = low, high, (low + high) / 2
        self.far = CAMERA * float(high[0] - low[0])
        box = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])], "f4")
        ends = np.abs([self.flat(box, a)[:2] for a in np.linspace(SIDE, TOP, 13)]).max(axis=(0, 2))
        self.scale = min(WIDTH * 0.48 / ends[0], MAX_HEIGHT / rows * 0.46 / ends[1])
        self.height = max(int(np.ceil(ends[1] * self.scale * 2 / 0.92 / 16)) * 16, 96)

    def flat(self, p, angle):
        a = np.radians(angle)
        q = p - self.centre
        away = q[:, 1] * np.cos(a) - q[:, 2] * np.sin(a)
        k = self.far / (self.far + away)
        return q[:, 0] * k, (q[:, 2] * np.cos(a) + q[:, 1] * np.sin(a)) * k, away

    def pixels(self, p, angle, zoom=1.0):
        x, y, away = self.flat(p, angle)
        return (WIDTH / 2 + x * self.scale) * zoom, (self.height / 2 - y * self.scale) * zoom, away


def draw(scan, cam, angle):
    """One bench as a picture."""
    points, colours = scan
    w, h = WIDTH * SMOOTH, cam.height * SMOOTH
    (x0, y0, z0), (x1, y1, _) = cam.low, cam.high
    corners = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0]], "f4")
    cx, cy, _ = cam.pixels(corners, angle, SMOOTH)
    picture = Image.new("RGB", (w, h), BACKGROUND)
    ImageDraw.Draw(picture).polygon(list(zip(cx.tolist(), cy.tolist())), fill=BENCH)
    if len(points):
        ground = points.copy()
        ground[:, 2] = z0
        sx, sy, _ = cam.pixels(ground, angle, 0.5)
        sw, sh = WIDTH // 2, cam.height // 2
        ok = (sx >= 0) & (sx < sw) & (sy >= 0) & (sy < sh)
        hits = np.bincount(sy[ok].astype(int) * sw + sx[ok].astype(int), minlength=sw * sh)
        shade = Image.fromarray(np.minimum(hits * 24, 255).astype("u1").reshape(sh, sw)).filter(ImageFilter.GaussianBlur(5))
        shade = shade.point([255 - min(v // 5, SHADOW) for v in range(256)]).resize((w, h), Image.BILINEAR)
        picture = ImageChops.multiply(picture, Image.merge("RGB", [shade] * 3))

        x, y, away = cam.pixels(points, angle, SMOOTH)
        x, y = x.astype(int), y.astype(int)
        ok = (x >= 0) & (x < w - 1) & (y >= 0) & (y < h - 1)
        order = np.flatnonzero(ok)[np.argsort(-away[ok])]                      # far to near, so near points are drawn last
        haze = np.clip((away[order] - away.min()) / (np.ptp(away) + 1), 0, 1)[:, None] * 0.25
        c = (colours[order] * (1 - haze) + np.array(BACKGROUND, "f4") * haze).astype("u1")
        spots = (y[order] * w + x[order])[:, None] + np.array([0, 1, w, w + 1])
        canvas = np.array(picture).reshape(-1, 3)
        canvas[spots.ravel()] = np.repeat(c, 4, axis=0)
        picture = Image.fromarray(canvas.reshape(h, w, 3))
    return picture.reduce(SMOOTH)


def main():
    ap = argparse.ArgumentParser(description="Turn a folder of PlantEye 3D scans into a time-lapse video.")
    ap.add_argument("scans", nargs="?", default=SCANS, help="folder with the .ply files")
    ap.add_argument("--out", type=Path, default=Path("timelapse.mp4"), help="video to write (default: %(default)s)")
    ap.add_argument("--benches", nargs="+", help="benches to show, top to bottom (default: all)")
    ap.add_argument("--labels", nargs="+", default=[], help="a name for each bench, in the same order")
    ap.add_argument("--start", help="first day, as 2026-10-27")
    ap.add_argument("--end", help="last day, as 2026-12-07")
    ap.add_argument("--hour", type=float, default=12, help="use the scan nearest this hour, local time (default: %(default)s)")
    ap.add_argument("--max-hours", type=float, default=3, help="skip days with no scan this close to it (default: %(default)s)")
    ap.add_argument("--utc-offset", type=float, default=2, help="local time minus UTC; file names are in UTC (default: %(default)s)")
    ap.add_argument("--seconds-per-day", type=float, default=0.4, help="(default: %(default)s)")
    ap.add_argument("--no-tilt", action="store_true", help="stop at the last scan, without the tilt")
    ap.add_argument("--brightness", type=float, default=BRIGHTNESS, help="lower is brighter (default: %(default)s)")
    args = ap.parse_args()
    folder = Path(args.scans).expanduser() if args.scans else None
    if not folder or not folder.is_dir():
        ap.error("give the folder that holds your .ply scans")
    benches, days = choose_scans(folder, args.benches, args.hour, args.max_hours, args.utc_offset, args.start, args.end)
    if not days:
        ap.error("no day has a suitable scan for every bench; check --benches, --hour, --start and --end")
    if args.labels and len(args.labels) != len(benches):
        ap.error(f"{len(args.labels)} labels for {len(benches)} benches")
    print(f"bench {', '.join(benches)}: {len(days)} days, {days[0][0]} to {days[-1][0]}")

    limits = [np.percentile(p, [0.05, 99.95], axis=0) for d in (days[0], days[-1]) for f in d[1]
              for p, _ in [load(f, args.brightness)] if len(p)]
    if not limits:
        ap.error("the first and last scans are empty")
    limits = np.array(limits)
    low, high = limits[:, 0].min(0) - [60, 40, 20], limits[:, 1].max(0) + [60, 40, 20]
    cam = Camera(low.astype("f4"), high.astype("f4"), len(benches))
    font, head = ImageFont.load_default(30), 56
    size = (WIDTH, (head + cam.height * len(benches) + 15) // 16 * 16)

    def picture(scans, day, angle):
        page = Image.new("RGB", size, BACKGROUND)
        pen = ImageDraw.Draw(page)
        for i, scan in enumerate(scans):
            page.paste(draw(scan, cam, angle), (0, head + i * cam.height))
            if args.labels:
                pen.text((24, head + i * cam.height), args.labels[i], font=font, fill=INK)
        pen.text((WIDTH - 24, 16), f"{day.day} {day:%B}", font=font, fill=INK, anchor="ra")
        return page

    args.out.parent.mkdir(parents=True, exist_ok=True)
    video = imageio_ffmpeg.write_frames(str(args.out), size, fps=FPS, codec="libx264", quality=None, macro_block_size=1, output_params=[
        "-crf", "20", "-vf", "scale=out_color_matrix=bt709", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-movflags", "+faststart"])
    video.send(None)
    per_day, before = max(round(args.seconds_per_day * FPS), 1), None
    fade = per_day // 2
    for n, (day, files) in enumerate(days, 1):
        scans = [load(f, args.brightness) for f in files]
        now = picture(scans, day, SIDE)
        for k in range(per_day):
            page = Image.blend(before, now, (k + 1) / (fade + 1)) if before and k < fade else now
            video.send(page.tobytes())
        before = now
        print(f"\rday {n} of {len(days)}", end="", flush=True)
    for _ in range(FPS):
        video.send(now.tobytes())
    if not args.no_tilt:
        ease = [(1 - np.cos(np.pi * k / (3 * FPS))) / 2 for k in range(1, 3 * FPS + 1)]
        frames = []
        for k, e in enumerate(ease, 1):
            frames.append(picture(scans, day, SIDE + (TOP - SIDE) * e).tobytes())
            video.send(frames[-1])
            print(f"\rtilt {k} of {len(ease)}   ", end="", flush=True)
        for frame in [frames[-1]] * FPS + frames[::-1] + [now.tobytes()] * FPS:
            video.send(frame)
    video.close()
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
