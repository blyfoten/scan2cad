"""What happens to a drawing on its way back into a computer: scanners, copiers, folds, binders and phones.

Every effect that moves ink is one function from paper (mm from the top left) to picture (px), a Warp. The
picture is made by inverting it, so the ground truth can be laid over the damaged picture exactly.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator

Points = np.ndarray  # N x 2


@dataclass
class Warp:
    forward: Callable[[Points], Points]  # paper mm -> px
    size: tuple[int, int]  # picture, px wide and high

    def lattice(self, paper: tuple[float, float], step: float = 10.0) -> dict:
        """The warp as numbers in a file: px positions on a grid of paper positions."""
        xs, ys = (np.linspace(0, v, max(2, round(v / step) + 1)) for v in paper)
        g = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        return {"paper_x_mm": xs.round(3).tolist(), "paper_y_mm": ys.round(3).tolist(),
                "px": self.forward(g).round(2).reshape(len(ys), len(xs), 2).tolist()}

    def turned(self) -> Warp:
        """The same picture turned a quarter clockwise."""
        return Warp(lambda p: np.column_stack([self.size[1] - self.forward(p)[:, 1], self.forward(p)[:, 0]]), self.size[::-1])

    def apply(self, img: np.ndarray, paper: tuple[float, float], x0: float = 0.0, step: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
        """Picture of a sheet and its coverage (0-255). `x0`: paper position of the image's left edge."""
        h, w = img.shape[:2]
        rim = max(step, 4.0)  # carry on past the edge of the paper, so that the edge itself comes out sharp
        xs = np.linspace(x0 - rim, x0 + paper[0] + rim, max(3, int(paper[0] / step)))
        ys = np.linspace(-rim, paper[1] + rim, max(3, int(paper[1] / step)))
        g = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        back = LinearNDInterpolator(self.forward(g), g, fill_value=-1e4)
        W, H = self.size
        k = 4
        # Sample positions sit at the centres of 4 px blocks, which is what cv2.resize expects.
        u, v = np.meshgrid((np.arange(-1, W // k + 2) + 0.5) * k - 0.5, (np.arange(-1, H // k + 2) + 0.5) * k - 0.5)
        src = back(np.column_stack([u.ravel(), v.ravel()])).reshape(*u.shape, 2).astype(np.float32)
        size = (u.shape[1] * k, u.shape[0] * k)
        crop = lambda a: a[k:k + H, k:k + W]  # noqa: E731
        mx = crop(cv2.resize((src[..., 0] - x0) * (w / paper[0]) - 0.5, size, interpolation=cv2.INTER_LINEAR))
        my = crop(cv2.resize(src[..., 1] * (h / paper[1]) - 0.5, size, interpolation=cv2.INTER_LINEAR))
        out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        cover = cv2.remap(np.full((h, w), 255, np.uint8), mx, my, cv2.INTER_LINEAR, borderValue=0)
        return out, cover


# --- pictures of paper -----------------------------------------------------------------------------


def noise(shape: tuple[int, int], cell: float, rng: np.random.Generator) -> np.ndarray:
    """Smooth random field, roughly -1 to 1, with features about `cell` px wide."""
    h, w = shape
    small = rng.normal(0, 1, (max(2, int(h / cell) + 2), max(2, int(w / cell) + 2))).astype(np.float32)
    return np.clip(cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * 0.5, -1, 1)


def shade(img: np.ndarray, factor: np.ndarray) -> np.ndarray:
    """Multiply an 8-bit picture by a small float map without turning the whole picture into floats."""
    f = cv2.resize(factor.astype(np.float32), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    m = np.clip(f * 128, 0, 255).astype(np.uint8)
    return cv2.multiply(img, cv2.merge([m] * img.shape[2]) if img.ndim == 3 else m, scale=1 / 128)


@dataclass
class Paper:
    tint: tuple[int, int, int] = (250, 249, 245)
    ink: tuple[int, int, int] | None = None  # set for blueprints: light ink on dark paper
    stains: bool = False
    pen_marks: bool = False
    holes: bool = False

    def apply(self, img: np.ndarray, paper: tuple[float, float], rng: random.Random) -> np.ndarray:
        nr = np.random.default_rng(rng.randrange(1 << 30))
        h, w = img.shape[:2]
        k = w / paper[0]
        if self.ink:
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            lut = np.array([[i + (t - i) * v / 255 for i, t in zip(self.ink, self.tint)] for v in range(256)]).astype(np.uint8)
            img = lut[gray]
        else:
            img = cv2.multiply(img, np.full_like(img, self.tint), scale=1 / 255)
        blotch = 1 + 0.016 * noise((h // 8, w // 8), 12 * k / 8, nr) + 0.012 * nr.normal(0, 1, (h // 8, w // 8)).astype(np.float32)
        img = shade(img, blotch)
        if self.pen_marks:
            self._pen(img, k, rng)
        if self.stains:
            c = (int(w * rng.uniform(0.15, 0.85)), int(h * rng.uniform(0.15, 0.85)))
            mask = np.zeros((h, w), np.uint8)
            cv2.circle(mask, c, int(37 * k), 255, max(1, int(2.2 * k)), cv2.LINE_AA)
            cv2.circle(mask, c, int(36 * k), 25, -1, cv2.LINE_AA)
            ring = 1 - cv2.resize(cv2.GaussianBlur(mask, (0, 0), 0.4 * k), (w // 4, h // 4)).astype(np.float32) / 255 * 0.28 * (
                1 + 0.6 * noise((h // 4, w // 4), 8 * k / 4, nr))
            img = shade(img, ring)
        if self.holes:
            for y in hole_positions(paper[1]):
                cv2.circle(img, (int(11 * k), int(y * k)), int(3 * k), (62, 58, 54), -1, cv2.LINE_AA)
        return img

    def _pen(self, img: np.ndarray, k: float, rng: random.Random) -> None:
        """Somebody has been working with this drawing."""
        h, w = img.shape[:2]
        color = rng.choice([(200, 30, 35), (30, 50, 170), (40, 40, 45)])
        t = max(1, round(0.45 * k))
        for _ in range(rng.randint(2, 4)):
            x, y = w * rng.uniform(0.25, 0.75), h * rng.uniform(0.2, 0.75)
            a = np.linspace(0, 6.9, 40)
            rx, ry = rng.uniform(8, 18) * k, rng.uniform(5, 11) * k
            wob = 1 + 0.06 * np.sin(a * 2.3 + rng.random() * 6)
            if rng.random() < 0.6:
                pts = np.column_stack([x + rx * np.cos(a) * wob, y + ry * np.sin(a) * wob])
                cv2.polylines(img, [pts.astype(np.int32)], False, color, t, cv2.LINE_AA)
                end = (x + rx + rng.uniform(10, 25) * k, y - ry - rng.uniform(5, 15) * k)
                cv2.line(img, (int(x + rx * 0.7), int(y - ry * 0.7)), tuple(map(int, end)), color, t, cv2.LINE_AA)
                cv2.putText(img, rng.choice(["OK?", "flytta", "kolla!", "210?", "ny dorr"]), tuple(map(int, end)),
                            cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.16 * k, color, t, cv2.LINE_AA)
            else:
                for i in (-1, 1):
                    cv2.line(img, (int(x - 4 * k), int(y - 4 * i * k)), (int(x + 4 * k), int(y + 4 * i * k)), color, t, cv2.LINE_AA)


def hole_positions(height: float) -> list[float]:
    """The four holes of a Swedish binder, 21-70-21 mm apart."""
    return [height / 2 + d for d in (-56, -35, 35, 56)]


def grain(img: np.ndarray, sigma: float, rng: random.Random) -> np.ndarray:
    n = np.zeros(img.shape, np.int8)
    cv2.setRNGSeed(rng.randrange(1 << 30))
    cv2.randn(n, 0, sigma)
    return cv2.add(img, n, dtype=cv2.CV_8U)


# --- scanners and copiers --------------------------------------------------------------------------


def scan_warp(paper: tuple[float, float], px_per_mm: float, rng: random.Random, skew: float, drift: float) -> Warp:
    """Paper fed slightly askew, by rollers that do not turn at an even speed."""
    a = math.radians(rng.uniform(0.25, 1) * skew * rng.choice((-1, 1)))
    phase, waves = rng.uniform(0, 6.28), rng.uniform(0.7, 2.5)
    sx, sy = 1 + rng.uniform(-0.004, 0.004), 1 + rng.uniform(-0.008, 0.008)
    pw, ph = paper

    def forward(p: Points) -> Points:
        x, y = (p[:, 0] - pw / 2) * sx, (p[:, 1] - ph / 2) * sy
        y = y + drift * np.sin(phase + waves * 6.283 * p[:, 1] / ph)
        return np.column_stack([x * math.cos(a) - y * math.sin(a) + pw / 2, x * math.sin(a) + y * math.cos(a) + ph / 2]) * px_per_mm

    return Warp(forward, (round(pw * px_per_mm), round(ph * px_per_mm)))


def scan(page: np.ndarray, paper: tuple[float, float], rng: random.Random, gray: bool) -> tuple[np.ndarray, Warp]:
    """Office scanner. `page` is the picture of the paper at the resolution of the scan."""
    k = page.shape[1] / paper[0]
    warp = scan_warp(paper, k, rng, 1.2, 0.25)
    img, cover = warp.apply(page, paper)
    img = _over(img, cover, np.full_like(img, rng.choice([255, 235, 60])))
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 0.9))
    h, w = img.shape[:2]
    lamp = 1 - 0.07 * np.linspace(1, 0, 64)[None, :] ** 4 * rng.random() + np.zeros((8, 1))
    img = shade(img, lamp * rng.uniform(0.96, 1.04))
    for _ in range(rng.randint(0, 3)):  # dust on the glass becomes a line along the feed
        x = rng.randrange(w)
        img[:, x:x + rng.randint(1, 2)] = cv2.addWeighted(img[:, x:x + 2], 0.7, np.zeros_like(img[:, x:x + 2]), 0.3, 0)[:, :1]
    img = grain(img, rng.uniform(2, 5), rng)
    if gray:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img, warp


def photocopy(page: np.ndarray, paper: tuple[float, float], rng: random.Random) -> tuple[np.ndarray, Warp]:
    """A copy of a copy: pure black and white, specks, dropouts, dark edges."""
    nr = np.random.default_rng(rng.randrange(1 << 30))
    k = page.shape[1] / paper[0]
    warp = scan_warp(paper, k, rng, 2.2, 0.5)
    img, cover = warp.apply(cv2.cvtColor(page, cv2.COLOR_RGB2GRAY), paper)
    img = _over(img, cover, np.full_like(img, 20))
    h, w = img.shape
    for generation in range(rng.randint(1, 2)):
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.7, 1.0))
        img = grain(img, 9, rng)
        # The threshold wanders over the page, so some thin lines break up and others grow.
        level = rng.uniform(175, 200) + 22 * noise((h // 16, w // 16), 40 * k / 16, nr)
        level = np.clip(cv2.resize(level, (w, h)), 0, 255).astype(np.uint8)
        img = cv2.compare(img, level, cv2.CMP_GT)
    n = int(paper[0] * paper[1] / 260)
    for x, y, r in zip(nr.integers(0, w, n), nr.integers(0, h, n), nr.exponential(0.12 * k, n)):
        cv2.circle(img, (int(x), int(y)), int(r), 0 if nr.random() < 0.8 else 255, -1)
    return img, warp


def _over(img: np.ndarray, cover: np.ndarray, under: np.ndarray) -> np.ndarray:
    a = cover if img.ndim == 2 else cv2.merge([cover] * 3)
    return cv2.add(cv2.multiply(img, a, scale=1 / 255), cv2.multiply(under, 255 - a, scale=1 / 255))


# --- phone photos ----------------------------------------------------------------------------------


@dataclass
class Sheet3D:
    """Paper that is not flat. Bending keeps lengths along the sheet; folds and dents only move it up and down."""

    paper: tuple[float, float]
    bind: bool = False  # held by rings along the left edge
    folds: tuple[int, int] = (1, 1)  # how many parts the sheet was folded into, across and down
    fold_height: float = 0.0  # mm
    crumple: float = 0.0  # mm
    waves: float = 0.0  # mm
    curl: float = 0.0  # radians that the sheet bends over its width
    seed: int = 0
    tables: dict = field(default_factory=dict)

    def __post_init__(self):
        w, h = self.paper
        rng = random.Random(self.seed)
        s = np.linspace(-20, w + 20, 800)
        if self.bind:  # climbs out of the gutter, over the pile of paper, then droops a little
            angle = rng.uniform(0.75, 1.1) * np.exp(-np.maximum(s, 0) / rng.uniform(26, 42)) - rng.uniform(0.02, 0.07) * s / w
        else:
            angle = self.curl * (s / w - 0.5)
        ds = np.diff(s, prepend=s[0])
        self.tables = {"s": s, "x": np.cumsum(np.cos(angle) * ds), "z": np.cumsum(np.sin(angle) * ds)}
        if self.bind:  # both pages meet in the gutter
            self.tables["x"] = self.tables["x"] - np.interp(0, s, self.tables["x"])
        self.fold_lines = [(0, w * i / self.folds[0], rng.choice((-1, 1))) for i in range(1, self.folds[0])]
        self.fold_lines += [(1, h * i / self.folds[1], rng.choice((-1, 1))) for i in range(1, self.folds[1])]
        n = 14 if self.crumple else 0
        self.dents = [(rng.uniform(0, w), rng.uniform(0, h), rng.uniform(0, math.pi), rng.uniform(0.15, 0.45) * w,
                       rng.uniform(5, 22), rng.uniform(0.3, 1) * rng.choice((-1, 1))) for _ in range(n)]
        self.wave = [(rng.uniform(-1, 1) * 6.28 / w, rng.uniform(-1, 1) * 6.28 / h, rng.uniform(0, 6.28)) for _ in range(3)]

    def height(self, p: Points) -> np.ndarray:
        """Folds, dents and waves, without the overall bend."""
        z = np.zeros(len(p))
        for axis, at, sign in self.fold_lines:
            z += sign * self.fold_height * np.exp(-np.abs(p[:, axis] - at) / (0.09 * self.paper[axis] + 6))
        for x, y, a, length, width, size in self.dents:
            dx, dy = p[:, 0] - x, p[:, 1] - y
            along, across = dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)
            z += size * self.crumple * np.exp(-np.abs(across) / width) * np.exp(-(along / length) ** 2)
        for fx, fy, phase in self.wave:
            z += self.waves / 2 * np.sin(fx * p[:, 0] + fy * p[:, 1] + phase)
        return z

    def surface(self, p: Points) -> np.ndarray:
        """Paper mm to space, with y still running down the sheet. Left of the gutter is the facing page."""
        s = np.abs(p[:, 0]) if self.bind else p[:, 0]
        x = np.interp(s, self.tables["s"], self.tables["x"]) * (np.sign(p[:, 0] + 1e-9) if self.bind else 1)
        flat_near_rings = 1 - np.exp(-s / 25) if self.bind else 1.0
        return np.column_stack([x, p[:, 1], np.interp(s, self.tables["s"], self.tables["z"]) + self.height(p) * flat_near_rings])

    def light(self, direction: np.ndarray, x0: float = 0.0, step: float = 1.5) -> np.ndarray:
        """Brightness over the sheet, 1 where the paper lies flat."""
        w, h = self.paper
        xs, ys = np.arange(x0, x0 + w + step, step), np.arange(0, h + step, step)
        g = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
        P = self.surface(g).reshape(len(ys), len(xs), 3)
        n = np.cross(np.gradient(P, axis=1), np.gradient(P, axis=0))
        n /= np.linalg.norm(n, axis=2, keepdims=True)
        lit = np.maximum(0, n @ direction)
        return cv2.GaussianBlur((0.3 + 0.7 * lit / direction[2]).astype(np.float32), (0, 0), 0.8)


@dataclass
class Camera:
    tilt: float  # degrees away from straight above
    around: float  # from which side, degrees
    roll: float
    distance: float  # in sheet diagonals
    lens: float  # radial distortion
    size: tuple[int, int]
    fill: float = 0.9

    def aimed(self, sheet: Sheet3D) -> Callable[[np.ndarray], Points]:
        """Space to px, with the sheet framed in the picture."""
        w, h = sheet.paper
        edge = np.array([[x, y] for x in np.linspace(0, w, 25) for y in np.linspace(0, h, 25)])
        S = sheet.surface(edge)
        centre = (S.min(0) + S.max(0)) / 2
        t, a, r = (math.radians(v) for v in (self.tilt, self.around, self.roll))
        R = math.hypot(w, h) * self.distance
        eye = centre + R * np.array([math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)])
        fwd = (centre - eye) / R
        down = np.array([0.0, 1.0, 0.0])
        right = np.cross(fwd, down)
        right /= np.linalg.norm(right)
        down = np.cross(right, fwd)
        right, down = right * math.cos(r) + down * math.sin(r), down * math.cos(r) - right * math.sin(r)
        W, H = self.size

        def ideal(space: np.ndarray) -> Points:
            v = space - eye
            q = np.column_stack([v @ right, v @ down]) / (v @ fwd)[:, None] * self.distance
            return q * (1 + self.lens * (q ** 2).sum(1, keepdims=True))

        q = ideal(S)
        lo, hi = q.min(0), q.max(0)
        zoom = self.fill * min(W / (hi - lo)[0], H / (hi - lo)[1])
        return lambda space: (ideal(space) - (lo + hi) / 2) * zoom + [W / 2, H / 2]

    def warp(self, sheet: Sheet3D) -> Warp:
        project = self.aimed(sheet)
        return Warp(lambda p: project(sheet.surface(p)), self.size)


def desk(size: tuple[int, int], rng: random.Random) -> np.ndarray:
    nr = np.random.default_rng(rng.randrange(1 << 30))
    w, h = size[0] // 4, size[1] // 4
    base = np.array(rng.choice([(150, 111, 74), (92, 66, 46), (176, 170, 162), (70, 74, 80), (205, 190, 165)]), np.float32)
    wood = cv2.resize(nr.normal(0, 1, (h // 3, max(3, w // 90))).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    tone = 1 + 0.09 * wood + 0.12 * noise((h, w), 200, nr)
    small = np.clip(base * tone[..., None], 0, 255).astype(np.uint8)
    return cv2.resize(small, size, interpolation=cv2.INTER_LINEAR)


def _facing_page(paper: tuple[float, float], rng: random.Random) -> np.ndarray:
    """The page on the other side of the binder: grey lines of type, too faint to read."""
    k = 3.0
    img = np.full((int(paper[1] * k), int(paper[0] * k), 3), (243, 241, 236), np.uint8)
    y = 25.0
    while y < paper[1] - 25:
        if rng.random() < 0.85:
            x = 20.0
            end = paper[0] - 30 - rng.uniform(0, 60)
            while x < end:
                n = rng.uniform(4, 16)
                cv2.line(img, (int(x * k), int(y * k)), (int((x + n) * k), int(y * k)), (150, 150, 152), int(1.6 * k), cv2.LINE_AA)
                x += n + 2.5
        y += 6
    return img


def photo(page: np.ndarray, sheet: Sheet3D, rng: random.Random, size: tuple[int, int], tilt: float) -> tuple[np.ndarray, Warp]:
    """Phone photo of a sheet on a desk or in a binder."""
    paper = sheet.paper
    camera = Camera(tilt, rng.uniform(40, 140) + rng.choice((0, 0, 0, 180)), rng.uniform(-7, 7), rng.uniform(1.1, 1.6),
                    rng.uniform(-0.03, 0.05), size, rng.uniform(0.86, 0.95))
    warp = camera.warp(sheet)
    az, el = rng.uniform(0, 6.28), math.radians(rng.uniform(28, 55))
    sun = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])
    out = desk(size, rng)

    def shadow(under: np.ndarray, cover: np.ndarray, depth: float) -> np.ndarray:
        s = cv2.resize(cover, (size[0] // 8, size[1] // 8), interpolation=cv2.INTER_AREA)
        shift = np.float32([[1, 0, -sun[0] * depth / 8], [0, 1, -sun[1] * depth / 8]])
        s = cv2.GaussianBlur(cv2.warpAffine(s, shift, s.shape[::-1]), (0, 0), max(1.0, depth / 14))
        return shade(under, 1 - 0.55 * s.astype(np.float32) / 255)

    if sheet.bind:
        w, h = paper
        cover_img = np.full((60, 60, 3), rng.choice([(38, 40, 46), (30, 52, 92), (120, 30, 34)]), np.uint8)
        # The binder itself, a little larger than the paper, then the pile of pages beneath.
        project = camera.aimed(sheet)
        board = Warp(lambda p: project(np.column_stack([p - [w + 25, 12], np.full(len(p), -6.0)])), size)
        under, c = board.apply(cover_img, (w * 2 + 50, h + 24), step=12)
        out = _over(under, c, shadow(out, c, 60))
        facing = shade(_facing_page(paper, rng), sheet.light(sun, x0=-w))
        img, c = warp.apply(facing, paper, x0=-w)
        out = _over(img, c, shadow(out, c, 20))
        for i in (3, 2, 1):
            pile = Warp(lambda p, i=i: warp.forward(np.column_stack([p[:, 0] + i * 0.9 * p[:, 0] / w, p[:, 1] + (i - 2) * 0.35])), size)
            img, c = pile.apply(np.full((40, 40, 3), 228 - 14 * (i % 2), np.uint8), paper, step=8)
            out = _over(img, c, out)
    lit = shade(page, sheet.light(sun))
    if sheet.fold_lines and sheet.fold_height:
        k = page.shape[1] / paper[0]
        for axis, at, _ in sheet.fold_lines:  # toner cracks along a fold
            c = int(at * k)
            strip = lit[:, c - 1:c + 2] if axis == 0 else lit[c - 1:c + 2]
            worn = np.random.default_rng(rng.randrange(1 << 30)).random(strip.shape[:2]) < 0.45
            strip[worn] = cv2.addWeighted(strip, 0.45, np.full_like(strip, 235), 0.55, 0)[worn]
    img, cover = warp.apply(lit, paper)
    out = _over(img, cover, shadow(out, cover, 26))
    if sheet.bind:
        _rings(out, warp, sheet)

    # Room light: brighter on one side, perhaps the shadow of whoever holds the phone.
    W, H = size
    gy, gx = np.mgrid[-1:1:complex(H // 16), -1:1:complex(W // 16)].astype(np.float32)
    a = rng.uniform(0, 6.28)
    light = 1 + rng.uniform(0.08, 0.2) * (gx * math.cos(a) + gy * math.sin(a)) - 0.13 * (gx ** 2 + gy ** 2)
    if rng.random() < 0.6:
        edge = (gx * math.cos(a + 0.5) + gy * math.sin(a + 0.5)) + rng.uniform(0.2, 0.7) + 0.08 * np.sin(gx * 5 + gy * 3)
        light *= 1 - rng.uniform(0.18, 0.38) / (1 + np.exp(np.clip(edge / 0.05, -40, 40)))
    out = shade(out, light * rng.uniform(0.84, 1.0))
    warm = rng.uniform(-0.07, 0.1)
    out = cv2.multiply(out, np.full_like(out, [int(200 * min(1.27, 1 + warm)), 200, int(200 * (1 - warm))]), scale=1 / 200)
    # Focus falls off towards one end; the hand moves a little.
    soft = cv2.GaussianBlur(out, (0, 0), rng.uniform(1.4, 2.2))
    m = np.clip((gy * math.sin(a) + gx * math.cos(a)) * 0.9 - 0.1, 0, 1)
    m = (cv2.resize(m, size) * 255).astype(np.uint8)
    out = _over(soft, m, cv2.GaussianBlur(out, (0, 0), rng.uniform(0.5, 0.8)))
    out = grain(out, rng.uniform(2.5, 6), rng)
    return out, warp


def _rings(img: np.ndarray, warp: Warp, sheet: Sheet3D) -> None:
    for y in hole_positions(sheet.paper[1]):
        a, b = warp.forward(np.array([[11.0, y], [-11.0, y]]))
        up = warp.forward(np.array([[0.0, y]]))[0]
        k = np.linalg.norm(a - b) / 22
        lift = np.array([0, -7 * k])
        t = np.linspace(0, 1, 24)[:, None]
        mid = (a + b) / 2 * 0.5 + up * 0.5 + lift
        curve = (1 - t) ** 2 * a + 2 * t * (1 - t) * mid + t ** 2 * b
        for width, tone in ((2.6, 70), (1.9, 165), (0.7, 235)):
            cv2.polylines(img, [(curve * 8).astype(np.int32)], False, (tone,) * 3, max(1, int(width * k)), cv2.LINE_AA, 3)
