"""Toy illustration on synthetic data.

Inspired by Takahashi et al., "Deep positive-unlabeled anomaly detection for
contaminated unlabeled data" (arXiv:2405.18929).

In positive-unlabeled style training, the normal-data part of a loss can be
approximated from the unlabeled data minus a weighted share of the labeled
anomaly data. This toy asks one narrow question about that step. What happens
when part of the contamination in the unlabeled data is an anomaly type that
never appears among the labeled anomalies?

Toy model (every choice here is this toy's own):
  * 2-D data. Normal points ~ N(0, I).
  * Labeled anomalies are all type A ~ N((4, 0), 0.5^2 I).
  * A second anomaly type B ~ N((-2, 2), 0.4^2 I) is never labeled.
  * Unlabeled set: 2000 points. A fraction ALPHA = 0.2 are anomalies, and a
    share rho of those anomalies are type B (rho is swept from 0 to 1).
  * Detector: score(x) = ||x - c||. The center c minimizes the weighted
    normal-side loss [mean_U ||x-c||^2 - w * mean_L ||x-c||^2] / (1 - w).
    Its closed form is c = (mean_U - w * mean_L) / (1 - w).
  * Three weights w are compared:
      w0    : w = 0, all unlabeled data treated as normal
      total : w = ALPHA, labeled anomalies subtracted at the total rate
      seen  : w = ALPHA * (1 - rho), subtracted at the type-A rate only
This is a small mechanism sketch, not a model of any published experiment.

Dependencies: the Python 3 standard library is enough. Every number is
computed with the standard library (random, math) and fixed seeds, so
results.json is identical whether or not optional packages are installed.
If matplotlib is installed it draws results/figure.png; otherwise a small
built-in PNG writer draws a black and white version of the same four panels.

Run from the repo root:   python3 src/run_demo.py
Optional, nicer figure:   python3 -m pip install matplotlib
"""

import bisect
import json
import math
import os
import random
import struct
import zlib

MU_A = (4.0, 0.0)
SD_A = 0.5
MU_B = (-2.0, 2.0)
SD_B = 0.4
ALPHA = 0.2          # total contamination rate of the unlabeled set
N_U = 2000           # unlabeled points per run
N_L = 50             # labeled type-A anomalies per run
N_TEST = 2000        # test normal points
N_TEST_ANOM = 500    # test points per anomaly type
RHOS = [i / 10.0 for i in range(11)]
REPEATS = 40
WEIGHTS = ["w0", "total", "seen"]
LABELS = {
    "w0": "w = 0 (unlabeled as normal)",
    "total": "w = alpha (total rate)",
    "seen": "w = alpha(1-rho) (type-A rate)",
}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results")


# ---------------------------------------------------------------------------
# Data and model (standard library only)
# ---------------------------------------------------------------------------

def draw_normal(rng, n):
    """n points from N(0, I)."""
    g = rng.gauss
    return [(g(0.0, 1.0), g(0.0, 1.0)) for _ in range(n)]


def draw_cluster(rng, n, mu, sd):
    """n points from N(mu, sd^2 I)."""
    g = rng.gauss
    mx, my = mu
    return [(mx + sd * g(0.0, 1.0), my + sd * g(0.0, 1.0)) for _ in range(n)]


def sample(rng, n_norm, n_a, n_b):
    """n_norm normal points, then n_a type-A points, then n_b type-B points."""
    return (draw_normal(rng, n_norm)
            + draw_cluster(rng, n_a, MU_A, SD_A)
            + draw_cluster(rng, n_b, MU_B, SD_B))


def mean_point(pts):
    """Coordinate-wise mean of a list of 2-D points."""
    n = float(len(pts))
    return (math.fsum(p[0] for p in pts) / n, math.fsum(p[1] for p in pts) / n)


def unlabeled_counts(rho):
    """Counts of normal, type-A and type-B points in the unlabeled set."""
    n_anom = int(round(ALPHA * N_U))
    n_b = int(round(rho * n_anom))
    return N_U - n_anom, n_anom - n_b, n_b


def weight_value(name, rho):
    """Subtraction weight w for each of the three toy variants."""
    return {"w0": 0.0, "total": ALPHA, "seen": ALPHA * (1.0 - rho)}[name]


def fit_center(mean_u, mean_l, w):
    """Closed-form minimizer of the weighted normal-side squared loss."""
    return ((mean_u[0] - w * mean_l[0]) / (1.0 - w),
            (mean_u[1] - w * mean_l[1]) / (1.0 - w))


def predicted_center(w, rho):
    """Population version of fit_center (normal mean is the origin)."""
    a, b = ALPHA * (1.0 - rho), ALPHA * rho
    mu = (a * MU_A[0] + b * MU_B[0], a * MU_A[1] + b * MU_B[1])
    return fit_center(mu, MU_A, w)


def dists(pts, c):
    """Euclidean distance of each point to c (the anomaly score)."""
    cx, cy = c
    h = math.hypot
    return [h(x - cx, y - cy) for x, y in pts]


def auc_sorted(neg_sorted, pos):
    """AUC = P(pos score > neg score) + 0.5 P(tie); neg_sorted is sorted."""
    total = 0.0
    for p in pos:
        lo = bisect.bisect_left(neg_sorted, p)
        hi = bisect.bisect_right(neg_sorted, p, lo)
        total += lo + 0.5 * (hi - lo)
    return total / (len(neg_sorted) * len(pos))


def mean_sd(vals):
    """Mean and population standard deviation."""
    n = len(vals)
    m = math.fsum(vals) / n
    return m, math.sqrt(math.fsum((v - m) ** 2 for v in vals) / n)


def run_sweep():
    """Monte Carlo sweep over rho for the three weights."""
    trng = random.Random(12345)
    t_norm = draw_normal(trng, N_TEST)
    t_a = draw_cluster(trng, N_TEST_ANOM, MU_A, SD_A)
    t_b = draw_cluster(trng, N_TEST_ANOM, MU_B, SD_B)
    raw = {m: {k: [[] for _ in RHOS] for k in WEIGHTS} for m in ("off", "auc_a", "auc_b")}
    for i, rho in enumerate(RHOS):
        counts = unlabeled_counts(rho)
        for r in range(REPEATS):
            rng = random.Random(1000 * i + r)
            x_u = sample(rng, *counts)
            x_l = draw_cluster(rng, N_L, MU_A, SD_A)
            m_u, m_l = mean_point(x_u), mean_point(x_l)
            for k in WEIGHTS:
                c = fit_center(m_u, m_l, weight_value(k, rho))
                raw["off"][k][i].append(math.hypot(c[0], c[1]))
                s_n = sorted(dists(t_norm, c))
                raw["auc_a"][k][i].append(auc_sorted(s_n, dists(t_a, c)))
                raw["auc_b"][k][i].append(auc_sorted(s_n, dists(t_b, c)))
    # Reference: center placed exactly at the true normal mean (origin).
    origin = (0.0, 0.0)
    ref_b = auc_sorted(sorted(dists(t_norm, origin)), dists(t_b, origin))
    pred = {k: [math.hypot(*predicted_center(weight_value(k, rho), rho)) for rho in RHOS]
            for k in WEIGHTS}
    stats = {m: {k: [mean_sd(v) for v in raw[m][k]] for k in WEIGHTS} for m in raw}
    return stats, ref_b, pred


def example_sample(rho=0.5):
    """One unlabeled sample and its three fitted centers, for panel (a)."""
    rng = random.Random(7)
    counts = unlabeled_counts(rho)
    x_u = sample(rng, *counts)
    x_l = draw_cluster(rng, N_L, MU_A, SD_A)
    m_u, m_l = mean_point(x_u), mean_point(x_l)
    centers = {k: fit_center(m_u, m_l, weight_value(k, rho)) for k in WEIGHTS}
    return rho, counts, x_u, x_l, centers


def split(stat_list):
    """[(mean, sd), ...] -> ([means], [sds])."""
    return [m for m, _ in stat_list], [s for _, s in stat_list]


# ---------------------------------------------------------------------------
# Figure with matplotlib (used when it is installed)
# ---------------------------------------------------------------------------

def figure_matplotlib(stats, ref_b, pred, example, path):
    """Four-panel black and white figure. Returns False if matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # missing matplotlib or its numpy dependency
        return False
    style = {
        "w0": dict(color="black", ls="-", marker="o"),
        "total": dict(color="0.45", ls=":", marker="s"),
        "seen": dict(color="black", ls="--", marker="^"),
    }

    def xy(pts):
        return [p[0] for p in pts], [p[1] for p in pts]

    rho_ex, (n_norm, n_a, n_b), x_u, x_l, centers = example
    plt.rcParams.update({"font.size": 7})
    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.0), dpi=120)

    # (a) one unlabeled sample and the three fitted centers.
    ax = axes[0][0]
    ax.scatter(*xy(x_u[:n_norm]), s=2, color="0.7", label="unlabeled normal")
    ax.scatter(*xy(x_u[n_norm:n_norm + n_a]), s=6, marker="x", color="0.3", lw=0.6,
               label="unlabeled type A")
    ax.scatter(*xy(x_u[n_norm + n_a:]), s=8, marker="+", color="black", lw=0.6,
               label="unlabeled type B")
    ax.scatter(*xy(x_l), s=12, marker="v", facecolors="none", edgecolors="black",
               lw=0.6, label="labeled type A")
    for k in WEIGHTS:
        c = centers[k]
        ax.scatter([c[0]], [c[1]], s=55, marker=style[k]["marker"], facecolors="white",
                   edgecolors="black", lw=1.4, zorder=5, label="center, " + LABELS[k])
    ax.set_xlim(-4.0, 7.0)
    ax.set_ylim(-4.5, 5.5)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_title("(a) one toy sample, rho = %.1f, centers as big markers" % rho_ex)
    ax.legend(loc="upper right", fontsize=5, markerscale=1.2)

    # (b) center offset from the true normal mean.
    ax = axes[0][1]
    for j, k in enumerate(WEIGHTS):
        ax.plot(RHOS, pred[k], color="0.75", lw=2.5, zorder=0,
                label="closed form" if j == 0 else None)
        m, s = split(stats["off"][k])
        ax.errorbar(RHOS, m, yerr=s, capsize=2, ms=3, lw=1, label=LABELS[k], **style[k])
    ax.set_xlabel("rho (share of contamination that is type B)")
    ax.set_ylabel("distance of center from normal mean")
    ax.set_title("(b) center offset (mean +/- sd, %d runs)" % REPEATS)
    ax.legend(fontsize=5.5)

    # (c) and (d) AUC against each anomaly type.
    panels = [(axes[1][0], "auc_a", "c", "type A", "type A (labeled type)"),
              (axes[1][1], "auc_b", "d", "type B", "type B (never labeled)")]
    for ax, key, letter, short, name in panels:
        for k in WEIGHTS:
            m, s = split(stats[key][k])
            ax.errorbar(RHOS, m, yerr=s, capsize=2, ms=3, lw=1, label=LABELS[k], **style[k])
        ax.set_xlabel("rho (share of contamination that is type B)")
        ax.set_ylabel("test AUC, normal vs " + short)
        ax.set_title("(%s) AUC, normal vs %s" % (letter, name))
    axes[1][1].axhline(ref_b, color="0.5", lw=0.8, ls="-.", label="center at true normal mean")
    axes[1][0].legend(fontsize=5.5)
    axes[1][1].legend(fontsize=5.5)

    fig.suptitle("Synthetic toy data: unlabeled contamination of a type absent from the labels")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Fallback figure: tiny grayscale raster renderer + PNG writer (stdlib only)
# ---------------------------------------------------------------------------

# 3x5 bitmap font; each row is 3 bits (4 = left, 2 = middle, 1 = right).
FONT = {
    "0": (7, 5, 5, 5, 7), "1": (2, 6, 2, 2, 7), "2": (7, 1, 7, 4, 7),
    "3": (7, 1, 7, 1, 7), "4": (5, 5, 7, 1, 1), "5": (7, 4, 7, 1, 7),
    "6": (7, 4, 7, 5, 7), "7": (7, 1, 1, 1, 1), "8": (7, 5, 7, 5, 7),
    "9": (7, 5, 7, 1, 7),
    "A": (2, 5, 7, 5, 5), "B": (6, 5, 6, 5, 6), "C": (3, 4, 4, 4, 3),
    "D": (6, 5, 5, 5, 6), "E": (7, 4, 6, 4, 7), "F": (7, 4, 6, 4, 4),
    "G": (3, 4, 5, 5, 3), "H": (5, 5, 7, 5, 5), "I": (7, 2, 2, 2, 7),
    "J": (1, 1, 1, 5, 2), "K": (5, 5, 6, 5, 5), "L": (4, 4, 4, 4, 7),
    "M": (5, 7, 7, 5, 5), "N": (6, 5, 5, 5, 5), "O": (2, 5, 5, 5, 2),
    "P": (6, 5, 6, 4, 4), "Q": (2, 5, 5, 7, 3), "R": (6, 5, 6, 5, 5),
    "S": (3, 4, 2, 1, 6), "T": (7, 2, 2, 2, 2), "U": (5, 5, 5, 5, 7),
    "V": (5, 5, 5, 5, 2), "W": (5, 5, 7, 7, 5), "X": (5, 5, 2, 5, 5),
    "Y": (5, 5, 2, 2, 2), "Z": (7, 1, 2, 4, 7),
    " ": (0, 0, 0, 0, 0), ".": (0, 0, 0, 0, 2), ",": (0, 0, 0, 2, 4),
    "-": (0, 0, 7, 0, 0), "+": (0, 2, 7, 2, 0), "=": (0, 7, 0, 7, 0),
    "(": (1, 2, 2, 2, 1), ")": (4, 2, 2, 2, 4), "/": (1, 1, 2, 4, 4),
    ":": (0, 2, 0, 2, 0), "%": (5, 1, 2, 4, 5), "_": (0, 0, 0, 0, 7),
    "'": (2, 2, 0, 0, 0), "?": (7, 1, 2, 0, 2),
}

# (gray value, dash pattern, marker) per weight for the fallback figure.
FB_STYLE = {"w0": (0, None, "o"), "total": (115, (2, 4), "s"), "seen": (0, (10, 6), "^")}


def _inside(kind, dx, dy, r):
    """Is pixel offset (dx, dy) inside a marker of radius r? (y grows down.)"""
    if r < 0:
        return False
    if kind == "o":
        return dx * dx + dy * dy <= r * r
    if kind == "s":
        return max(abs(dx), abs(dy)) <= r
    if kind == "^":
        return -r <= dy <= r and abs(dx) <= (dy + r) / 2.0
    if kind == "v":
        return -r <= dy <= r and abs(dx) <= (r - dy) / 2.0
    return False


class Canvas:
    """8-bit grayscale raster with a few drawing primitives."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)
        self.clip = None

    def dot(self, x, y, v):
        x, y = int(round(x)), int(round(y))
        if self.clip is not None:
            x0, y0, x1, y1 = self.clip
            if x < x0 or x > x1 or y < y0 or y > y1:
                return
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def block(self, x, y, v, t):
        if t <= 1:
            self.dot(x, y, v)
            return
        h = t // 2
        for dy in range(-h, t - h):
            for dx in range(-h, t - h):
                self.dot(x + dx, y + dy, v)

    def line(self, x0, y0, x1, y1, v=0, t=1, dash=None):
        dx, dy = x1 - x0, y1 - y0
        length = math.hypot(dx, dy)
        n = max(1, int(math.ceil(length)))
        period = float(sum(dash)) if dash else 0.0
        for s in range(n + 1):
            f = s / float(n)
            if dash and (f * length) % period >= dash[0]:
                continue
            self.block(x0 + f * dx, y0 + f * dy, v, t)

    def rect(self, x0, y0, x1, y1, v=0):
        self.line(x0, y0, x1, y0, v)
        self.line(x1, y0, x1, y1, v)
        self.line(x1, y1, x0, y1, v)
        self.line(x0, y1, x0, y0, v)

    def fill_rect(self, x0, y0, x1, y1, v):
        for y in range(int(y0), int(y1) + 1):
            for x in range(int(x0), int(x1) + 1):
                self.dot(x, y, v)

    def marker(self, kind, x, y, r, v=0, fill=None, t=1):
        cx, cy = int(round(x)), int(round(y))
        if kind == "x":
            self.line(cx - r, cy - r, cx + r, cy + r, v, t)
            self.line(cx - r, cy + r, cx + r, cy - r, v, t)
            return
        if kind == "+":
            self.line(cx - r, cy, cx + r, cy, v, t)
            self.line(cx, cy - r, cx, cy + r, v, t)
            return
        big = int(math.ceil(r))
        for dy in range(-big, big + 1):
            for dx in range(-big, big + 1):
                if not _inside(kind, dx, dy, r):
                    continue
                if _inside(kind, dx, dy, r - t):
                    if fill is not None:
                        self.dot(cx + dx, cy + dy, fill)
                else:
                    self.dot(cx + dx, cy + dy, v)

    def text_width(self, s, scale=2):
        return len(s) * 4 * scale

    def text(self, x, y, s, v=0, scale=2):
        for ch in s.upper():
            rows = FONT.get(ch, FONT["?"])
            for j, row in enumerate(rows):
                for b in range(3):
                    if row & (4 >> b):
                        for sy in range(scale):
                            for sx in range(scale):
                                self.dot(x + b * scale + sx, y + j * scale + sy, v)
            x += 4 * scale

    def save(self, path):
        w, h = self.w, self.h
        raw = bytearray()
        for y in range(h):
            raw.append(0)
            raw += self.px[y * w:(y + 1) * w]

        def chunk(tag, data):
            body = tag + data
            return (struct.pack(">I", len(data)) + body
                    + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF))

        png = (b"\x89PNG\r\n\x1a\n"
               + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(bytes(raw), 9))
               + chunk(b"IEND", b""))
        with open(path, "wb") as f:
            f.write(png)


def nice_ticks(lo, hi, target=6):
    """Round tick positions between lo and hi."""
    span = hi - lo
    mag = 10.0 ** math.floor(math.log10(span / target))
    step = mag
    for m in (1.0, 2.0, 5.0, 10.0):
        step = m * mag
        if span / step <= target:
            break
    k0 = int(math.ceil(lo / step - 1e-9))
    k1 = int(math.floor(hi / step + 1e-9))
    return [k * step for k in range(k0, k1 + 1)]


def fmt_tick(t):
    s = "%g" % round(t, 6)
    return "0" if s == "-0" else s


class Axes:
    """Maps data coordinates into a pixel box on a Canvas."""

    def __init__(self, cv, box, xlim, ylim):
        self.cv = cv
        self.x0, self.y0, self.x1, self.y1 = box
        self.xlim, self.ylim = xlim, ylim
        self.inner = (self.x0 + 1, self.y0 + 1, self.x1 - 1, self.y1 - 1)

    def px(self, x, y):
        fx = (x - self.xlim[0]) / (self.xlim[1] - self.xlim[0])
        fy = (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0])
        return self.x0 + fx * (self.x1 - self.x0), self.y1 - fy * (self.y1 - self.y0)

    def frame(self, xticks, yticks):
        cv = self.cv
        cv.rect(self.x0, self.y0, self.x1, self.y1, 0)
        for t in xticks:
            x, _ = self.px(t, self.ylim[0])
            cv.line(x, self.y1, x, self.y1 + 5, 0)
            s = fmt_tick(t)
            cv.text(int(round(x)) - cv.text_width(s) // 2, self.y1 + 9, s)
        for t in yticks:
            _, y = self.px(self.xlim[0], t)
            cv.line(self.x0 - 5, y, self.x0, y, 0)
            s = fmt_tick(t)
            cv.text(self.x0 - 9 - cv.text_width(s), int(round(y)) - 5, s)

    def plot(self, xs, ys, v=0, t=2, dash=None):
        pts = [self.px(x, y) for x, y in zip(xs, ys)]
        self.cv.clip = self.inner
        for (xa, ya), (xb, yb) in zip(pts, pts[1:]):
            self.cv.line(xa, ya, xb, yb, v, t, dash)
        self.cv.clip = None

    def hline(self, y, v=0, t=1, dash=None):
        self.plot([self.xlim[0], self.xlim[1]], [y, y], v, t, dash)

    def errorbar(self, xs, stat_list, style):
        v, dash, kind = style
        means, sds = split(stat_list)
        self.plot(xs, means, v, 2, dash)
        cv = self.cv
        cv.clip = self.inner
        for x, m, s in zip(xs, means, sds):
            px_, y_lo = self.px(x, m - s)
            _, y_hi = self.px(x, m + s)
            cv.line(px_, y_lo, px_, y_hi, v)
            cv.line(px_ - 4, y_lo, px_ + 4, y_lo, v)
            cv.line(px_ - 4, y_hi, px_ + 4, y_hi, v)
        for x, m in zip(xs, means):
            px_, py_ = self.px(x, m)
            cv.marker(kind, px_, py_, 4, v, v, 1)
        cv.clip = None

    def scatter(self, pts, kind, r, v, fill=None, t=1):
        cv = self.cv
        cv.clip = self.inner
        for x, y in pts:
            px_, py_ = self.px(x, y)
            if kind == ".":
                cv.block(px_, py_, v, r)
            else:
                cv.marker(kind, px_, py_, r, v, fill, t)
        cv.clip = None


def draw_legend(cv, ax, entries, corner):
    """Boxed legend in a corner of the axes ('ul', 'ur', 'll', 'lr')."""
    w = max(cv.text_width(e["label"]) for e in entries) + 60
    h = 16 * len(entries) + 8
    x = ax.x0 + 8 if corner[1] == "l" else ax.x1 - 8 - w
    y = ax.y0 + 8 if corner[0] == "u" else ax.y1 - 8 - h
    cv.fill_rect(x, y, x + w, y + h, 255)
    cv.rect(x, y, x + w, y + h, 160)
    for j, e in enumerate(entries):
        cy = y + 10 + 16 * j
        sx = x + 8
        if e.get("line"):
            v, t, dash = e["line"]
            cv.line(sx, cy, sx + 32, cy, v, t, dash)
        if e.get("marker"):
            kind, r, v, fill, t = e["marker"]
            if kind == ".":
                cv.block(sx + 16, cy, v, r)
            else:
                cv.marker(kind, sx + 16, cy, r, v, fill, t)
        cv.text(sx + 44, cy - 5, e["label"])


def weight_entry(k):
    v, dash, kind = FB_STYLE[k]
    return {"label": LABELS[k], "line": (v, 2, dash), "marker": (kind, 4, v, v, 1)}


def y_range(series, extra=(), low_pad=0.08):
    """Y limits covering mean +/- sd of every series plus extra values."""
    vals = list(extra)
    for st in series:
        for m, s in st:
            vals.extend((m - s, m + s))
    lo, hi = min(vals), max(vals)
    span = hi - lo if hi > lo else 0.1
    return lo - low_pad * span, hi + 0.08 * span


def figure_fallback(stats, ref_b, pred, example, path):
    """Four-panel grayscale PNG drawn with the standard library only."""
    cv = Canvas(1500, 1000)
    title = "SYNTHETIC TOY DATA: UNLABELED CONTAMINATION OF A TYPE ABSENT FROM THE LABELS"
    cv.text((cv.w - cv.text_width(title)) // 2, 12, title)
    rho_ex, (n_norm, n_a, n_b), x_u, x_l, centers = example
    xlabel = "RHO (SHARE OF CONTAMINATION THAT IS TYPE B)"
    rho_ticks = [i / 5.0 for i in range(6)]
    rho_lim = (-0.05, 1.05)

    def panel(col, row, ptitle, xlim, ylim, xticks, xlab):
        ox, oy = 750 * col, 40 + 480 * row
        ax = Axes(cv, (ox + 90, oy + 40, ox + 720, oy + 400), xlim, ylim)
        cv.text(ox + 90, oy + 15, ptitle)
        ax.frame(xticks, nice_ticks(ylim[0], ylim[1]))
        cv.text(ox + 405 - cv.text_width(xlab) // 2, oy + 430, xlab)
        return ax

    # (a) one toy sample and the three fitted centers.
    ax = panel(0, 0, "(A) ONE TOY SAMPLE AT RHO = %.1f, X1 VS X2, CENTERS AS BIG MARKERS" % rho_ex,
               (-4.0, 7.0), (-4.5, 5.5), nice_ticks(-4.0, 7.0), "X1 (VERTICAL AXIS: X2)")
    ax.scatter(x_u[:n_norm], ".", 2, 175)
    ax.scatter(x_u[n_norm:n_norm + n_a], "x", 3, 80)
    ax.scatter(x_u[n_norm + n_a:], "+", 3, 0)
    ax.scatter(x_l, "v", 5, 0, None, 1)
    for k in WEIGHTS:
        ax.scatter([centers[k]], FB_STYLE[k][2], 9, 0, 255, 3)
    entries = [
        {"label": "UNLABELED NORMAL", "marker": (".", 3, 175, None, 1)},
        {"label": "UNLABELED TYPE A", "marker": ("x", 3, 80, None, 1)},
        {"label": "UNLABELED TYPE B", "marker": ("+", 3, 0, None, 1)},
        {"label": "LABELED TYPE A", "marker": ("v", 5, 0, None, 1)},
    ] + [{"label": "CENTER, " + LABELS[k], "marker": (FB_STYLE[k][2], 6, 0, 255, 2)}
         for k in WEIGHTS]
    draw_legend(cv, ax, entries, "ur")

    # (b) center offset from the true normal mean.
    ylim = y_range([stats["off"][k] for k in WEIGHTS], [p for k in WEIGHTS for p in pred[k]])
    ax = panel(1, 0, "(B) DISTANCE OF CENTER FROM NORMAL MEAN (MEAN +/- SD, %d RUNS)" % REPEATS,
               rho_lim, ylim, rho_ticks, xlabel)
    for k in WEIGHTS:
        ax.plot(RHOS, pred[k], 200, 5, None)
    for k in WEIGHTS:
        ax.errorbar(RHOS, stats["off"][k], FB_STYLE[k])
    draw_legend(cv, ax, [{"label": "CLOSED FORM", "line": (200, 5, None)}]
                + [weight_entry(k) for k in WEIGHTS], "ul")

    # (c) and (d) AUC against each anomaly type.
    for col, key, letter, name, extra, corner, low_pad in (
            (0, "auc_a", "C", "TYPE A (LABELED TYPE)", [], "lr", 0.6),
            (1, "auc_b", "D", "TYPE B (NEVER LABELED)", [ref_b], "ll", 0.08)):
        ylim = y_range([stats[key][k] for k in WEIGHTS], extra, low_pad)
        ax = panel(col, 1, "(%s) TEST AUC, NORMAL VS %s" % (letter, name),
                   rho_lim, ylim, rho_ticks, xlabel)
        entries = [weight_entry(k) for k in WEIGHTS]
        if extra:
            ax.hline(ref_b, 150, 1, (16, 4))
            entries.append({"label": "CENTER AT TRUE NORMAL MEAN", "line": (150, 1, (16, 4))})
        for k in WEIGHTS:
            ax.errorbar(RHOS, stats[key][k], FB_STYLE[k])
        draw_legend(cv, ax, entries, corner)

    cv.save(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Run the sweep, print a summary, write results.json and figure.png."""
    os.makedirs(OUT, exist_ok=True)
    stats, ref_b, pred = run_sweep()
    i0, i5, i1 = RHOS.index(0.0), RHOS.index(0.5), RHOS.index(1.0)

    def mean_of(metric, k, i):
        return stats[metric][k][i][0]

    print("Toy illustration on synthetic data. ALPHA = %.2f, labeled type-A = %d" % (ALPHA, N_L))
    print("%-6s %-6s %-10s %-10s %-10s" % ("rho", "weight", "offset", "AUC A", "AUC B"))
    for i in (i0, i5, i1):
        for k in WEIGHTS:
            print("%-6.2f %-6s %-10.3f %-10.3f %-10.3f" % (
                RHOS[i], k, mean_of("off", k, i), mean_of("auc_a", k, i), mean_of("auc_b", k, i)))
    print("Closed-form offset, w = alpha, rho = 1: %.3f" % pred["total"][i1])
    print("AUC vs type B with center at true normal mean: %.3f" % ref_b)

    results = {
        "contam_rate": ALPHA,
        "n_labeled": N_L,
        "off_w0_rho0": round(mean_of("off", "w0", i0), 4),
        "off_w0_rho1": round(mean_of("off", "w0", i1), 4),
        "off_total_rho0": round(mean_of("off", "total", i0), 4),
        "off_total_rho1": round(mean_of("off", "total", i1), 4),
        "off_total_rho1_pred": round(pred["total"][i1], 4),
        "off_seen_rho05": round(mean_of("off", "seen", i5), 4),
        "aucB_ref": round(ref_b, 4),
        "aucB_w0_rho1": round(mean_of("auc_b", "w0", i1), 4),
        "aucB_total_rho1": round(mean_of("auc_b", "total", i1), 4),
        "aucA_total_rho1": round(mean_of("auc_a", "total", i1), 4),
    }
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    fig_path = os.path.join(OUT, "figure.png")
    example = example_sample(0.5)
    if figure_matplotlib(stats, ref_b, pred, example, fig_path):
        renderer = "matplotlib"
    else:
        figure_fallback(stats, ref_b, pred, example, fig_path)
        renderer = "built-in PNG writer (matplotlib not available)"
    print("Figure drawn with %s" % renderer)
    print("Wrote results/results.json and results/figure.png")


if __name__ == "__main__":
    main()
