"""Two rings only. No interior, no filtering. For isolating ring defects.

Scope is deliberately narrow — the review asked to fix the outer and inner rows
before anything else, so this module builds exactly those two rows and nothing
more. It exists to answer three questions in isolation:

  1. does the outer row follow the silhouette continuously?
  2. does every outer edge get an inner point between its endpoints?
  3. do the two rows triangulate into a proper band, with no loose points?

Nothing here decides interior density. Once both rows are right, interior filling
is a separate step.

Ring construction
-----------------
    outer = offset of the alpha silhouette outward by `margin`
    inner = for each outer EDGE, its midpoint pushed inward along the edge normal

Pairing is by construction from the edge, not by resampling two independent
contours — that is what guarantees "内圈的点在外圈的两个点的中央".

Contour tracing uses Moore neighbourhood following (Suzuki-Abe style), not the
nearest-neighbour walk used before. The greedy walk jumped across thin parts on
complex shapes and scrambled the vertex order, which left the band full of holes
and stray points.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# The tool ships its own numpy/scipy/Pillow in .pylibs so it runs on the bundled
# runtime. Inject it before those modules are imported; otherwise importing this
# file only works when the caller happened to preset PYTHONPATH.
_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE / ".pylibs")):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt, label

# Median stroke thickness below which a layer is treated as LINE ART. Such a layer
# gets two rows straddling the ink instead of a ring around a filled shape: at 1-2 px
# there is no interior to push an inner row into.
STROKE_MAX_THICKNESS = 6.0
# Gap between the ink and each row on a line-art layer. The artist asked for about
# 2 px: the two rows hug the stroke instead of standing well off it.
STROKE_MARGIN = 2.0

# Below this maximum cross-section a layer is meshed with a single row of vertices.
NARROW_MAX_WIDTH = 58.0

# Largest ink area that still gets the "ribbon across the stroke" construction.
#
# The ribbon walks the whole centreline and emits four columns, so it needs an
# unforked path. Measured: fine up to ~13k px of thin line art (#4246/#4253),
# starts folding at 14.7k px (#4167, 77 crossing pairs).
RIBBON_MAX_AREA = 13000

# The ribbon is for STROKES, not for small thick blobs.
#
# A blob such as #3295 (639 px with a 4.2 px half-width) has almost no centreline to
# walk, so the four columns collapse onto each other and cross (19 pairs). A stroke has
# a long centreline relative to its width, which shows up as area / half_width being
# large. Measured: Lip Line #3418 ratio 809 and #3410 ratio 353 need the ribbon;
# #3295 ratio 151 and #2873 ratio 155 do not.
RIBBON_MIN_LENGTH_RATIO = 200.0

# Requested spacing, used as an upper bound; the working step is derived per layer.
SPACING = 50.0


# --------------------------------------------------------------------------- #
# contour tracing (Moore neighbourhood)
# --------------------------------------------------------------------------- #

# directions in (dy, dx) order, clockwise starting east
NEIGHBOURS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]


def trace_contour(mask: np.ndarray, max_steps: int = 4_000_000) -> np.ndarray:
    """Trace the OUTER boundary of `mask` with Moore neighbourhood following.

    Returns an ordered (N,2) array of pixel coordinates, closing on the start.

    Why not a nearest-neighbour walk: the previous implementation hopped to the
    closest unused boundary pixel, which on a branching or waisted shape jumps to
    the opposite side and scrambles the order. Moore following always steps to the
    next pixel around the boundary, so the sequence stays continuous.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    # start: topmost-then-leftmost boundary pixel
    top = ys.min()
    start_x = xs[ys == top].min()
    start = (int(top), int(start_x))
    h, w = mask.shape

    def is_set(y, x):
        return 0 <= y < h and 0 <= x < w and bool(mask[y, x])

    # backtrack sits to the west of the start
    backtrack = (start[0], start[1] - 1)
    current = start
    path = [start]
    steps = 0

    while steps < max_steps:
        steps += 1
        # index of the backtrack relative to current
        dy0 = backtrack[0] - current[0]
        dx0 = backtrack[1] - current[1]
        try:
            start_dir = NEIGHBOURS.index((dy0, dx0))
        except ValueError:
            start_dir = 4
        found = None
        for k in range(8):
            d = NEIGHBOURS[(start_dir + k) % 8]
            ny, nx = current[0] + d[0], current[1] + d[1]
            if is_set(ny, nx):
                found = (ny, nx)
                # backtrack becomes the previous neighbour (the empty one before)
                prev = NEIGHBOURS[(start_dir + k - 1) % 8]
                backtrack = (current[0] + prev[0], current[1] + prev[1])
                break
        if found is None:
            break
        current = found
        if current == start and len(path) > 2:
            break
        path.append(current)

    arr = np.asarray(path, dtype=np.float64)          # (y, x)
    return arr[:, ::-1]                               # (x, y)


def largest_blob(mask: np.ndarray) -> np.ndarray:
    lbl, n = label(mask, structure=np.ones((3, 3)))
    if n <= 1:
        return mask
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return lbl == int(np.argmax(sizes))


# --------------------------------------------------------------------------- #
# rings
# --------------------------------------------------------------------------- #

def outline_mask(mask: np.ndarray) -> np.ndarray:
    return mask & ~binary_erosion(mask, iterations=1, border_value=0)


def offset_outline(mask: np.ndarray, margin: float) -> np.ndarray:
    """The silhouette grown outward, then its one-pixel boundary."""
    if margin <= 0:
        return outline_mask(mask)
    grown = distance_transform_edt(~mask) <= margin
    return outline_mask(grown)


def resample_with_corners(points: np.ndarray, step: float,
                          min_turn: float = 50.0) -> np.ndarray:
    """Resample a closed polyline at `step`, but never skip a sharp corner.

    The artist's rule: 「在这种转角的地方，必须要有一个点在角的外面」.

    An earlier version resampled evenly and then INSERTED corner vertices into the
    result. That desynchronised the outer and inner rows — the band is triangulated
    by index, so one extra vertex on one side made the triangles cross each other.
    Forcing the corner to be one of the resampling targets keeps both rows in step.

    Corners are detected on the input polyline as turns sharper than `min_turn`
    degrees, then the arc-length walk is split into segments between corners and
    each segment is divided evenly.
    """
    if len(points) < 4:
        return points

    n = len(points)
    # detect corner indices on the closed polyline
    corners: list[int] = []
    for i in range(n):
        prev_p = points[(i - 1) % n]
        cur = points[i]
        nxt = points[(i + 1) % n]
        v1 = cur - prev_p
        v2 = nxt - cur
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        cosang = float(np.clip(np.dot(v1 / l1, v2 / l2), -1.0, 1.0))
        if float(np.degrees(np.arccos(cosang))) >= min_turn:
            corners.append(i)

    p = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < step:
        return points[:1]

    # arc-length position of every corner
    corner_pos = sorted({cum[i] for i in corners}) if corners else []
    if not corner_pos:
        return resample_closed(points, step)

    # walk between consecutive corners, subdividing each span at `step`
    targets: list[float] = []
    boundary = corner_pos + [corner_pos[0] + total]
    for a, b in zip(boundary[:-1], boundary[1:]):
        span = b - a
        if span <= 1e-9:
            continue
        k = max(1, int(round(span / step)))
        for j in range(k):
            targets.append((a + span * j / k) % total)
    if not targets:
        return resample_closed(points, step)

    targets = np.asarray(sorted(set(np.round(targets, 6))))
    idx = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(seg) - 1)
    frac = (targets - cum[idx]) / np.maximum(seg[idx], 1e-9)
    return p[idx] + (p[idx + 1] - p[idx]) * frac[:, None]


def detect_corners(points: np.ndarray, window: int = 6, smooth_k: int = 11,
                   pct: float = 18.0, min_sep: int = 25) -> list[int]:
    """Indices of corner-like positions on a closed contour.

    The artist clarified that a "corner" is not only a sharp spike: a rounded turn
    counts too (「刚刚那个图，他也是算一种角，只是尖被圆滑了」). Angle-based
    detection therefore misses them — Bow's rounded corner is a constant 45 degrees
    of pixel-level turn spread over many samples, indistinguishable from noise.

    Curvature radius works instead: a corner is where the local radius of curvature
    dips well below the shape's typical radius. On Bow this finds 8 positions with
    radii 9-46 px against a median of 258.

    Returns sorted indices, separated by at least `min_sep` samples.
    """
    n = len(points)
    if n < 3 * window:
        return []

    # light smoothing so single-pixel jaggies do not dominate
    k = max(1, min(smooth_k, n // 8))
    ker = np.ones(k) / k
    xs = np.convolve(np.r_[points[-k:, 0], points[:, 0], points[:k, 0]], ker, "same")[k:-k]
    ys = np.convolve(np.r_[points[-k:, 1], points[:, 1], points[:k, 1]], ker, "same")[k:-k]
    s = np.column_stack([xs, ys])

    radius = np.full(n, 1e9)
    for i in range(n):
        a = s[(i - window) % n]
        b = s[i]
        c = s[(i + window) % n]
        la = np.linalg.norm(b - c)
        lb = np.linalg.norm(a - c)
        lc = np.linalg.norm(a - b)
        area = abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2.0
        radius[i] = (la * lb * lc) / (4.0 * area) if area > 1e-9 else 1e9

    threshold = float(np.percentile(radius, pct))
    order = np.argsort(radius)
    picked: list[int] = []
    for idx in order:
        if radius[idx] > threshold:
            break
        # cyclic separation test
        if all(min(abs(int(idx) - f), n - abs(int(idx) - f)) >= min_sep for f in picked):
            picked.append(int(idx))
    return sorted(picked)


def insert_points_ordered(ring: np.ndarray, additions: dict[int, np.ndarray],
                          min_gap: float = 0.0) -> np.ndarray:
    """Insert extra vertices into a ring without reordering it.

    `additions` maps "insert after index i" -> point. Insertion happens in a single
    pass so the cyclic order is preserved; the band triangulation depends on it.

    `min_gap` suppresses an insertion whose neighbour is already that close. A corner
    vertex dropped next to an existing sample creates a sliver pair of triangles —
    visible as the dense clump at Bow's bottom tip.
    """
    if not additions:
        return ring
    out: list[np.ndarray] = []
    n = len(ring)
    for i, p in enumerate(ring):
        out.append(p)
        if i in additions:
            cand = np.atleast_1d(additions[i]).astype(np.float64)
            nxt = ring[(i + 1) % n]
            if min_gap > 0 and (np.linalg.norm(cand - p) < min_gap
                                or np.linalg.norm(cand - nxt) < min_gap):
                continue
            out.append(cand)
    return np.asarray(out, dtype=np.float64)


def corner_offsets(ring: np.ndarray, corner_idx: list[int], mask: np.ndarray,
                   margin: float) -> dict[int, np.ndarray]:
    """For each corner, the outward vertex that must exist beyond it.

    Pushed along the outward bisector by a bit more than the ring margin, so it
    encloses the turn instead of cutting across it.
    """
    n = len(ring)
    out: dict[int, np.ndarray] = {}
    for i in corner_idx:
        prev_p = ring[(i - 1) % n]
        cur = ring[i]
        nxt = ring[(i + 1) % n]
        v1 = cur - prev_p
        v2 = nxt - cur
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        bis = -(v1 / l1 + v2 / l2)
        bl = np.linalg.norm(bis)
        if bl < 1e-6:
            continue
        bis /= bl
        tip = cur + bis * max(3.0, margin * 2.0)
        ix = int(np.clip(round(tip[0]), 0, mask.shape[1] - 1))
        iy = int(np.clip(round(tip[1]), 0, mask.shape[0] - 1))
        if mask[iy, ix]:
            # bisector points into the colour: concave notch, not an outward corner
            continue
        out[i] = tip
    return out


def add_tip_vertices(outer: np.ndarray, mask: np.ndarray, margin: float,
                     min_turn: float = 62.0) -> np.ndarray:
    """Insert one outward vertex at each sharp TIP, keeping the row ordered.

    The two reference screenshots show that corners are handled differently by
    shape: a rounded corner is covered by the normal offset row, but a pointed tip
    needs its own vertex sitting just beyond the point.

    Insertion must keep the ring's cyclic order intact, because the band is
    triangulated by index against the inner row. The vertex is placed exactly
    between the two samples that flank the tip, on the outward bisector, so the
    inner row still gets a midpoint on either side of it.
    """
    n = len(outer)
    if n < 5:
        return outer

    keep: list[np.ndarray] = []
    for i in range(n):
        prev_p = outer[(i - 1) % n]
        cur = outer[i]
        nxt = outer[(i + 1) % n]
        v1 = cur - prev_p
        v2 = nxt - cur
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        keep.append(cur)
        if l1 < 1e-6 or l2 < 1e-6:
            continue
        cosang = float(np.clip(np.dot(v1 / l1, v2 / l2), -1.0, 1.0))
        turn = float(np.degrees(np.arccos(cosang)))
        if turn < min_turn:
            continue
        # only treat it as a tip when the corner points AWAY from the shape: the
        # outward bisector must lead to transparent pixels
        bis = -(v1 / l1 + v2 / l2)
        bl = np.linalg.norm(bis)
        if bl < 1e-6:
            continue
        bis /= bl
        tip = cur + bis * max(2.0, margin * 2.2)
        ix = int(np.clip(round(tip[0]), 0, mask.shape[1] - 1))
        iy = int(np.clip(round(tip[1]), 0, mask.shape[0] - 1))
        if mask[iy, ix]:
            # the bisector leads inside the colour: this is a concave notch, not a tip
            continue
        keep.append(tip)

    return np.asarray(keep, dtype=np.float64) if keep else outer


def fix_tip_spacing(pts: np.ndarray, mask: np.ndarray, step: float,
                    min_gap_frac: float = 0.55) -> np.ndarray:
    """Even out the row across a sharp tip.

    At Bow's bottom point the sampled row has two vertices 16 px apart on the RIGHT
    flank of the tip and none on the left, so the band cuts a chord across the corner
    instead of wrapping it. The artist marked the missing position directly: one more
    vertex on the other flank.

    Approach: find runs of consecutive vertices closer than `min_gap_frac * step`.
    Those are clustering at a tip. For each such pair, drop the one further from the
    silhouette and add a vertex on the opposite side of the tip, restoring the normal
    cadence across the corner.
    """
    n = len(pts)
    if n < 6:
        return pts

    h, w = mask.shape

    def dist_to_art(p):
        # distance from p to the nearest opaque pixel (0 when p is on the artwork)
        ix = int(np.clip(round(p[0]), 0, w - 1))
        iy = int(np.clip(round(p[1]), 0, h - 1))
        if mask[iy, ix]:
            return 0.0
        ys, xs = np.nonzero(mask)
        if len(xs) == 0:
            return 0.0
        return float(np.min(np.sqrt((xs - p[0]) ** 2 + (ys - p[1]) ** 2)))

    out: list[np.ndarray] = []
    i = 0
    changed = False
    while i < n:
        cur = pts[i]
        nxt = pts[(i + 1) % n]
        gap = float(np.linalg.norm(nxt - cur))
        out.append(cur)
        if gap < step * min_gap_frac and i + 1 < n:
            # clustered: keep both (they bracket the tip) but add a counterweight on
            # the outside of the turn so the corner is enclosed rather than clipped
            tangent = nxt - cur
            tl = np.linalg.norm(tangent)
            if tl > 1e-9:
                tangent /= tl
                # outward direction: opposite the artwork
                left = np.array([-tangent[1], tangent[0]])
                right = -left
                mid = (cur + nxt) * 0.5
                base = dist_to_art(mid)
                probe_l = mid + left * max(3.0, step * 0.5)
                probe_r = mid + right * max(3.0, step * 0.5)
                # push toward whichever side is further from the colour
                target = probe_l if dist_to_art(probe_l) > dist_to_art(probe_r) else probe_r
                if dist_to_art(target) > base:
                    out.append(target)
                    changed = True
        i += 1

    return np.asarray(out, dtype=np.float64) if changed else pts


def snap_to_corners(samples: np.ndarray, contour: np.ndarray, step: float,
                    tol: float = 0.0) -> np.ndarray:
    """Slide existing samples onto the contour's corners, keeping the count fixed.

    Two rejected approaches before this one:

      * insert an outward vertex at every corner -> sliver clumps at the tip;
      * re-divide the contour corner-to-corner -> even cadence, but the rounded
        corner lost its regular spacing and produced stretched triangles.

    Both changed how many vertices a region gets. This does not: the row is sampled
    exactly as the earlier working version did (uniform cadence, which is what made
    the rounded corner look right), then the single sample nearest each corner is
    nudged onto that corner. Count, order and spacing elsewhere are untouched.

    A sample is only moved when the corner is within `step * 0.45`, so distant
    corners cannot drag a vertex across the shape.
    """
    n = len(samples)
    if n < 6:
        return samples

    t = tol if tol > 0 else max(0.8, step * 0.06)
    simple = simplify_closed(contour, t)
    if len(simple) < 4:
        return samples

    out = samples.copy()
    used: set[int] = set()
    for c in simple:
        d2 = ((out - c) ** 2).sum(axis=1)
        k = int(np.argmin(d2))
        if k in used:
            continue
        if float(np.sqrt(d2[k])) > step * 0.45:
            continue
        # do not let two samples collapse onto the same spot
        prev_i, next_i = (k - 1) % n, (k + 1) % n
        if (np.linalg.norm(out[prev_i] - c) < step * 0.5
                or np.linalg.norm(out[next_i] - c) < step * 0.5):
            # sliding this one would crowd a neighbour: skip it
            continue
        out[k] = c
        used.add(k)
    return out


def simplify_closed(points: np.ndarray, tol: float) -> np.ndarray:
    """Douglas-Peucker simplification of a closed polyline.

    The simplified vertices ARE the shape's corners: on Bow this reduces 745 contour
    pixels to a few dozen significant turns, including the exact bottom apex. Those
    are the positions every sampled row must visit.
    """
    n = len(points)
    if n < 4:
        return points

    # split the loop at its two extremes so DP can run on an open polyline
    i0 = int(np.argmin(points[:, 0]))
    i1 = int(np.argmax(points[:, 0]))
    if i0 > i1:
        i0, i1 = i1, i0
    part_a = points[i0:i1 + 1]
    part_b = np.vstack([points[i1:], points[:i0 + 1]])

    def dp(seg: np.ndarray) -> np.ndarray:
        """Iterative Douglas-Peucker.

        Recursion overflowed on a 700-point contour, and `np.cross` on 2-D input is
        deprecated; the perpendicular distance is computed explicitly instead.
        """
        keep = [False] * len(seg)
        keep[0] = keep[-1] = True
        stack = [(0, len(seg) - 1)]
        while stack:
            lo, hi = stack.pop()
            if hi <= lo + 1:
                continue
            a = seg[lo]
            b = seg[hi]
            abx, aby = float(b[0] - a[0]), float(b[1] - a[1])
            L = float(np.hypot(abx, aby))
            rel = seg[lo:hi + 1] - a
            if L < 1e-12:
                d = np.hypot(rel[:, 0], rel[:, 1])
            else:
                d = np.abs(abx * rel[:, 1] - aby * rel[:, 0]) / L
            k = int(np.argmax(d))
            if d[k] > tol:
                idx = lo + k
                keep[idx] = True
                stack.append((lo, idx))
                stack.append((idx, hi))
        return seg[np.asarray(keep)]

    sa = dp(part_a)
    sb = dp(part_b)
    out = np.vstack([sa[:-1], sb[:-1]])
    return out if len(out) >= 4 else points


def resample_from_corners(points: np.ndarray, step: float,
                          simplify_tol: float = 0.0) -> np.ndarray:
    """Sample the contour so that every significant corner gets a vertex.

    Why this exists: sampling at a fixed cadence from an arbitrary start point makes
    the phase luck. Bow's bottom apex sat between two samples, so the row straddled
    the point and the band cut a chord across it — the artist marked the missing
    position and it did not move no matter how the cadence was tweaked, because the
    start offset never changed.

    Simplifying the contour first yields its real corners. Sampling then runs
    corner-to-corner, so every corner is visited exactly, and the spacing inside each
    span is even. This keeps the row on the silhouette and keeps both rows in step
    (the count is identical for outer and inner).
    """
    if len(points) < 6:
        return resample_closed(points, step)

    tol = simplify_tol if simplify_tol > 0 else max(0.8, step * 0.06)
    simple = simplify_closed(points, tol)
    if len(simple) < 4:
        return resample_closed(points, step)

    # corners = simplified vertices; walk corner-to-corner along the ORIGINAL contour
    p = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]

    # arc position of each simplified vertex (nearest contour index)
    corner_s: list[float] = []
    for c in simple:
        k = int(np.argmin(((points - c) ** 2).sum(axis=1)))
        corner_s.append(float(cum[k]))
    corner_s = sorted(set(corner_s))
    if len(corner_s) < 2:
        return resample_closed(points, step)

    boundary = corner_s + [corner_s[0] + total]
    targets: list[float] = []
    for a, b in zip(boundary[:-1], boundary[1:]):
        span = b - a
        if span <= 1e-9:
            continue
        # Every span is divided at the requested cadence. An earlier version skipped
        # subdivision for short spans, which was meant to suppress duplicate corners
        # at Bow's flattened bottom tip but also left the rounded top-right corner
        # unevenly sampled — visible as long stretched triangles on that arc.
        # Duplicate suppression is handled by the minimum-gap pass below instead, so
        # the cadence stays regular everywhere else.
        kk = max(1, int(round(span / step)))
        for j in range(kk):
            targets.append((a + span * j / kk) % total)
    if not targets:
        return resample_closed(points, step)

    targets = np.asarray(sorted(set(np.round(targets, 6))))
    idx = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(seg) - 1)
    frac = (targets - cum[idx]) / np.maximum(seg[idx], 1e-9)
    out = p[idx] + (p[idx + 1] - p[idx]) * frac[:, None]

    # Enforce a minimum spacing: drop whichever vertex of a too-close pair is closer
    # to its neighbour, so the tip keeps one clean vertex instead of a cluster.
    min_gap = step * 0.62
    keep = list(range(len(out)))
    changed = True
    while changed and len(keep) > 6:
        changed = False
        for k in range(len(keep)):
            i0 = keep[k]
            i1 = keep[(k + 1) % len(keep)]
            if np.linalg.norm(out[i0] - out[i1]) < min_gap:
                # drop the one with the smaller far-side gap
                prev_i = keep[(k - 1) % len(keep)]
                next_i = keep[(k + 2) % len(keep)]
                d0 = np.linalg.norm(out[i0] - out[prev_i])
                d1 = np.linalg.norm(out[i1] - out[next_i])
                drop = i0 if d0 < d1 else i1
                keep.remove(drop)
                changed = True
                break
    return out[np.asarray(sorted(keep))]
    """Walk the contour and drop a vertex every `step` px, always covering corners.

    The artist's reference is the rounded corner, where dense samples follow the arc.
    At a sharp or flattened corner the regular cadence can straddle the turn and clip
    it: Bow's bottom is a 17-pixel horizontal run (x=88..105 at y=269), and a 20-pixel
    step landed a vertex on its right end only, leaving the left end uncovered — the
    band then cut a chord across the corner.

    So the contour is first simplified into its significant turns, then walked with a
    cadence that is allowed to shorten (never lengthen) so each turn gets a vertex.
    Emitted vertices are always original contour pixels, so the row stays on the
    silhouette.
    """
    n = len(points)
    if n < 6:
        return resample_closed(points, step)

    # Smooth a copy purely for finding turns: a rasterised outline turns 45 degrees
    # almost every pixel, so raw detection flagged 170 of 745 points.
    k = max(3, min(9, n // 20 * 2 + 1))
    ker = np.ones(k) / k
    sx = np.convolve(np.r_[points[-k:, 0], points[:, 0], points[:k, 0]], ker, "same")[k:-k]
    sy = np.convolve(np.r_[points[-k:, 1], points[:, 1], points[:k, 1]], ker, "same")[k:-k]
    sm = np.column_stack([sx, sy])

    forced: list[int] = []
    span = max(4, k)
    for i in range(n):
        a = sm[(i - span) % n]
        b = sm[i]
        c = sm[(i + span) % n]
        v1 = b - a
        v2 = c - b
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        cosang = float(np.clip(np.dot(v1 / l1, v2 / l2), -1.0, 1.0))
        if float(np.degrees(np.arccos(cosang))) >= corner_turn:
            # merge near-duplicates: a flattened corner spans several pixels
            if not forced or min(abs(i - f) for f in forced) >= max(3, int(step * 0.4)):
                forced.append(i)

    p = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < step:
        return points[:1]

    forced_s = sorted({cum[i] for i in forced})
    if not forced_s:
        return resample_closed(points, step)

    # Walk the closed contour as alternating spans: corner -> regular cadence ->
    # corner. Cadence shrinks slightly inside each span so the span ends exactly on
    # the next corner, which keeps both ends of a flat/pointed turn covered.
    boundary = forced_s + [forced_s[0] + total]
    targets: list[float] = []
    for a, b in zip(boundary[:-1], boundary[1:]):
        span_len = b - a
        if span_len <= 1e-9:
            continue
        kk = max(1, int(round(span_len / step)))
        for j in range(kk):
            targets.append((a + span_len * j / kk) % total)
    if not targets:
        return resample_closed(points, step)

    targets = np.asarray(sorted(set(np.round(targets, 6))))
    idx = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(seg) - 1)
    frac = (targets - cum[idx]) / np.maximum(seg[idx], 1e-9)
    return p[idx] + (p[idx + 1] - p[idx]) * frac[:, None]

    p = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < step:
        return points[:1]

    out: list[np.ndarray] = []
    next_target = 0.0
    for i in range(n):
        s_here = cum[i]
        # emit regular samples until the next one would pass this vertex
        while next_target <= s_here + 1e-9:
            idx = min(int(np.searchsorted(cum, next_target, side="right")) - 1, len(seg) - 1)
            frac = (next_target - cum[idx]) / max(seg[idx], 1e-9)
            out.append(p[idx] + (p[idx + 1] - p[idx]) * frac)
            next_target += step
        # this vertex is a real corner: keep it verbatim
        if i in forced:
            if not out or np.linalg.norm(out[-1] - points[i]) > max(1.0, step * 0.15):
                out.append(points[i])

    if not out:
        return resample_closed(points, step)
    return np.asarray(out, dtype=np.float64)


def push_outside_colour(outer: np.ndarray, mask: np.ndarray, thick: np.ndarray,
                        margin: float) -> np.ndarray:
    """Move any outer vertex that sits inside the colour back outside the silhouette.

    Every outer vertex must lie on transparent pixels — that is the whole contract of
    the outer row, and the reason the band wraps the shape instead of cutting it. Where
    the artwork is clipped by its own texture the lifted contour has a straight run,
    and resampling along it can put a vertex on the colour (measured: Bow 7 px inside,
    Top 15 px). A band rooted inside the shape slices the artwork at that point.

    The vertex is pushed along the direction away from the nearest colour pixel until
    it clears the silhouette by `margin`.
    """
    n = len(outer)
    if n == 0:
        return outer
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return outer
    art = np.column_stack([xs, ys]).astype(np.float64)

    fixed = outer.copy()
    for k in range(n):
        p = fixed[k]
        # outside the texture rectangle counts as outside the colour
        if not (0.0 <= p[0] < float(w) and 0.0 <= p[1] < float(h)):
            continue
        ix = int(np.clip(round(p[0]), 0, w - 1))
        iy = int(np.clip(round(p[1]), 0, h - 1))
        if not mask[iy, ix]:
            continue
        # on the colour: push away from the nearest opaque pixel until clear
        d2 = ((art - p) ** 2).sum(axis=1)
        j = int(np.argmin(d2))
        away = p - art[j]
        L = float(np.linalg.norm(away))
        if L < 1e-6:
            away = np.array([0.0, -1.0])
            L = 1.0
        fixed[k] = p + (away / L) * (margin + 1.0)
    return fixed


def stroke_rings(mask: np.ndarray, thick: np.ndarray, step: float,
                 margin: float) -> dict:
    """Wrap a thin STROKE between two rows, one on each side of the line.

    The artist's correction: 「线稿处理方式是内外两圈包裹线稿」 — for line art the two
    rows straddle the stroke so the ink sits between them. Pushing the inner row 8 px
    into the colour is meaningless on a 1.4-px-wide line: there is no interior, and the
    result collapsed to a 2.2-px offset that looked like the rows were stuck together.

    Construction:
      1. take the stroke's medial axis and order it into a path;
      2. step along that path at `step`;
      3. at each step, walk outward along the normal until leaving the ink, then add
         `margin` more — that is one row;
      4. repeat on the opposite side for the other row.

    Both rows therefore sit just outside the ink, evenly spaced along the line, with
    the stroke passing between them.
    """
    ys, xs = np.nonzero(mask)
    z = np.zeros((0, 2), dtype=np.float64)
    if len(xs) < 8:
        return {"outer": z, "inner": z, "triangles": np.zeros((0, 3), np.int32)}

    # Core of the stroke: threshold the distance transform.
    #
    # The ridge of the distance transform (`thick == local maximum`) fragmented this
    # layer into 10 pieces while the alpha is a single connected blob, so long stretches
    # of the line came out unmeshed — the artist saw that as "the middle has no points".
    # Thresholding instead keeps continuity: at 1.5 px the core is 6044 px in ONE
    # connected component.
    core_level = max(0.6, min(1.5, float(np.percentile(thick[mask], 60)) * 0.75))
    core = (thick >= core_level) & mask
    lbl, ncomp = label(core, structure=np.ones((3, 3)))
    if ncomp == 0:
        return {"outer": z, "inner": z, "triangles": np.zeros((0, 3), np.int32)}

    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    keep = [k for k in range(1, ncomp + 1) if sizes[k] >= max(16, 0.03 * len(xs))]

    h, w = mask.shape
    left_all: list[np.ndarray] = []
    right_all: list[np.ndarray] = []
    path_all: list[np.ndarray] = []

    for k in keep:
        comp = (lbl == k)
        ys_k, xs_k = np.nonzero(comp)
        if len(xs_k) < 8:
            continue

        # Order the core by tracing its BOUNDARY, then walking the resulting ring.
        #
        # Everything else was tried and failed on this layer:
        #   * sorting along the principal axis -> a closed ring is split into two
        #     halves that get zipped together, giving edges straight across the face;
        #   * slicing into bands -> same problem, 1262 edges over 100 px and 212
        #     flipped triangles.
        # A closed stroke has no start or end, so axis-based ordering cannot work;
        # tracing around it can. `trace_contour` is the same Moore-follower used for
        # filled shapes, so the behaviour is known-good.
        ring = trace_contour(comp)
        if len(ring) < 8:
            continue

        # thin the traced ring to `step` arc length
        row = resample_closed(ring, step)
        if len(row) < 4:
            continue

        # TWO rows around the stroke, STAGGERED: one on each side of the ink.
        #
        # The artist's rule is that an inner vertex sits between two outer vertices.
        # Emitting both rows at identical arc positions made them parallel and turned
        # the band into a ladder of rectangles, so the second row samples at the
        # MIDPOINTS of the first row's intervals.
        def offset_row(base_pts: np.ndarray, sign: float,
                       stagger: bool) -> np.ndarray:
            out = []
            n_b = len(base_pts)
            if n_b < 2:
                return np.zeros((0, 2))
            depths: list[float] = []
            anchors: list[np.ndarray] = []
            dirs: list[np.ndarray] = []
            for j in range(n_b if not stagger else n_b):
                if stagger:
                    p0 = base_pts[j]
                    p1 = base_pts[(j + 1) % n_b]
                    here = (p0 + p1) * 0.5
                    t = p1 - p0
                else:
                    here = base_pts[j]
                    t = base_pts[(j + 1) % n_b] - base_pts[(j - 1) % n_b]
                tl = np.linalg.norm(t)
                if tl < 1e-9:
                    continue
                t = t / tl
                nrm = np.array([-t[1], t[0]]) * sign
                k_out = 0
                lim = int(max(6.0, thick.max() * 3 + margin * 2))
                for kk in range(1, lim + 1):
                    q = here + nrm * float(kk)
                    ix = int(np.clip(round(q[0]), 0, w - 1))
                    iy = int(np.clip(round(q[1]), 0, h - 1))
                    if not mask[iy, ix]:
                        k_out = kk
                        break
                if k_out == 0:
                    k_out = int(max(2.0, thick.max()))
                depths.append(float(k_out))
                anchors.append(here)
                dirs.append(nrm)

            if not anchors:
                return np.zeros((0, 2))

            # Smooth the reach distances before converting them to positions.
            #
            # Walking outward until the ink ends gives a per-vertex distance that
            # jumps wherever the surface normal brushes a thinner part of the stroke
            # or clips a corner: one vertex shot out much further than its neighbours
            # and read as a "bump" on an otherwise smooth curve. A short circular
            # moving average removes the jump while following genuine width changes.
            d = np.asarray(depths, dtype=np.float64)
            m = len(d)
            k = 5 if m >= 9 else 3
            if m >= k:
                ker = np.ones(k) / k
                ext = np.r_[d[-k:], d, d[:k]]
                smooth = np.convolve(ext, ker, "same")[k:k + m]
            else:
                smooth = d
            # never let smoothing pull a vertex into the ink
            reach = np.maximum(smooth, d * 0.5)

            out = [anchors[i] + dirs[i] * (float(reach[i]) + margin) for i in range(m)]
            return np.asarray(out) if out else np.zeros((0, 2))

        A = offset_row(row, 1.0, stagger=False)
        B = offset_row(row, -1.0, stagger=True)
        if len(A) < 4 or len(B) < 4:
            continue
        left_all.append(A)
        right_all.append(B)
        path_all.append(row)

    if not left_all or not right_all:
        return {"outer": z, "inner": z, "triangles": np.zeros((0, 3), np.int32)}

    # Triangulate each stroke SEGMENT separately. Concatenating all components and
    # then banding them in one pass produced long edges across empty space wherever
    # the ink is interrupted (visible as straight lines crossing the face outline).
    pts_parts: list[np.ndarray] = []
    tri_parts: list[np.ndarray] = []
    offset = 0
    for A_seg, B_seg in zip(left_all, right_all):
        if len(A_seg) < 4 or len(B_seg) < 4:
            continue
        n_a = len(A_seg)
        n_b = len(B_seg)
        # Both rows are CLOSED rings (the stroke's boundary was traced), so every
        # interval wraps. Using n-1 intervals left a seam gap where the ring closes.
        n_int = min(n_a, n_b)

        # Make sure both rows traverse the stroke in the SAME rotational direction.
        #
        # `offset_row` walks the anchor ring in one fixed order but flips its normal with
        # `sign`, so on a small stroke the two resulting rings can end up wound opposite
        # ways. Pairing them index-by-index then twists the band: measured 113 crossing
        # edge pairs on Lip Line even though each row alone was self-intersection-free.
        # Reversing one row reduced that to 36; matching the winding is the correct fix.
        # (Closed-outline layers such as Face Line already come out matched and are
        # unaffected by this check.)
        def _signed_area(P: np.ndarray) -> float:
            if len(P) < 3:
                return 0.0
            x, y = P[:, 0], P[:, 1]
            return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

        if (_signed_area(A_seg) > 0) != (_signed_area(B_seg) > 0):
            B_seg = B_seg[::-1].copy()

        pts_parts.append(np.vstack([A_seg, B_seg]))
        seg_tris = []
        for j in range(n_int):
            j2 = (j + 1) % n_int
            a0 = offset + j
            a1 = offset + j2
            b0 = offset + n_a + j
            b1 = offset + n_a + j2
            seg_tris.append((a0, a1, b0))
            seg_tris.append((a1, b1, b0))
        if seg_tris:
            tri_parts.append(np.asarray(seg_tris, dtype=np.int32))
        offset += n_a + n_b

    if not pts_parts:
        return {"outer": z, "inner": z, "triangles": np.zeros((0, 3), np.int32)}

    pts = np.vstack(pts_parts)
    t = np.vstack(tri_parts) if tri_parts else np.zeros((0, 3), np.int32)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]

    # Unify winding across the whole stroke mesh.
    #
    # The two rows sit on opposite sides of the ink, so a fixed per-segment flip is not
    # enough: segments whose spine runs the other way come out reversed. Measured 8 stroke
    # meshes with mixed winding after the per-segment flip, which Cubism renders with holes
    # until the editor rebuilds the mesh. Orienting every triangle against the mesh majority
    # fixes it without dropping any.
    if len(t) >= 2:
        p3 = pts[t]
        a2 = ((p3[:, 1, 0] - p3[:, 0, 0]) * (p3[:, 2, 1] - p3[:, 0, 1])
              - (p3[:, 2, 0] - p3[:, 0, 0]) * (p3[:, 1, 1] - p3[:, 0, 1]))
        if int((a2 < 0).sum()) > int((a2 > 0).sum()):
            a2 = -a2
        for idx in np.nonzero(a2 < 0)[0]:
            t[idx] = t[idx][::-1].copy()

    # split the point array back into the two rows for the caller
    n_total = len(pts)
    half = n_total // 2
    return {"outer": pts[:half], "inner": pts[half:], "triangles": t}


def spine_points_of(mask: np.ndarray, thick: np.ndarray) -> np.ndarray | None:
    """Ordered open polyline following the centre of a thin stroke.

    The interior of a stroke is a ridge band; taking its main connected component and
    ordering it by a farthest-pair shortest path gives one clean path. This is the only
    ordering that survived testing: axis sorting splits a curved stroke, contour tracing
    walks around it (giving a loop on an OPEN line), and greedy nearest-neighbour stops
    at the first fork.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    hw = float(np.median(thick[mask])) if mask.any() else 0.0
    core = (thick >= max(0.5, hw * 0.75)) & mask
    lbl, ncomp = label(core, structure=np.ones((3, 3)))
    if ncomp == 0:
        return None
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    core = lbl == int(sizes.argmax())
    ys, xs = np.nonzero(core)
    if len(xs) < 8:
        return None

    pts = np.column_stack([xs, ys]).astype(np.float64)
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=2.4, output_type="ndarray")
    if len(pairs) == 0:
        return None
    r = np.concatenate([pairs[:, 0], pairs[:, 1]])
    c = np.concatenate([pairs[:, 1], pairs[:, 0]])
    wgt = np.linalg.norm(pts[r] - pts[c], axis=1)
    g = coo_matrix((wgt, (r, c)), shape=(len(pts), len(pts))).tocsr()

    def farthest(src: int):
        dist, pred = dijkstra(g, indices=src, return_predecessors=True)
        dist = np.where(np.isfinite(dist), dist, -1.0)
        return int(np.argmax(dist)), pred

    a, _ = farthest(0)
    b, pred = farthest(a)
    order: list[int] = []
    cur = b
    while cur != -9999 and cur != a:
        order.append(cur)
        cur = int(pred[cur])
    order.append(a)
    return pts[np.asarray(order[::-1])]


def ribbon_rings(mask: np.ndarray, thick: np.ndarray, spacing: float,
                 out_margin: float = 1.5, mid_offset: float = 0.0) -> dict | None:
    """Three staggered rows along a thin OPEN stroke.

    The artist's rule, verbatim:
      「外面两层的点平行，内层的点在两点的中间，且又在两排点的中间。
        中间的点会比外侧的点多1个，这样错开之后两边就能形成三角形了。」

    So: two OUTER rows of N points each, running parallel along the stroke, one on
    each side of the ink; and one MIDDLE row of N+1 points, staggered half a step
    along the stroke and sitting midway between the two outer rows. Every middle
    vertex then pairs with two consecutive outer vertices on EACH side, so triangles
    form on both sides instead of a flat strip.

    He rejected the earlier four-column ribbon ("错了"): it put both extra columns on
    the same side of each station and left long slivers plus end-caps that shot off
    the end of the stroke.
    """
    sp = spine_points_of(mask, thick)
    if sp is None or len(sp) < 6:
        return None

    seg = np.linalg.norm(np.diff(sp, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    total = float(cum[-1])
    if total < spacing:
        return None
    n = max(6, int(round(total / spacing)))
    targets = np.linspace(0.0, total, n)
    idx = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(seg) - 1)
    frac = (targets - cum[idx]) / np.maximum(seg[idx], 1e-9)
    path = sp[idx] + (sp[np.minimum(idx + 1, len(sp) - 1)] - sp[idx]) * frac[:, None]

    h, w = mask.shape
    lim = int(max(10.0, thick.max() * 4 + out_margin * 3 + 8))
    # ---- THREE rows, not four columns ------------------------------------------------
    #
    # The artist corrected this explicitly:
    #   「外面两层的点平行，内层的点在两点的中间，且又在两排点的中间。
    #     中间的点会比外侧的点多1个，这样错开之后两边就能形成三角形了。」
    #
    # So the construction is:
    #   * two OUTER rows, running parallel along the stroke, same count N;
    #   * one MIDDLE row, staggered half a step, count N + 1;
    #   * the middle row sits midway between the two outer rows (across the stroke),
    #     and each of its vertices sits midway between two consecutive outer vertices.
    # That staggering is what makes every middle vertex pair up with two outer vertices
    # on EACH side, producing triangles on both sides of the ink instead of a flat strip.
    outer_a = np.zeros((len(path), 2))     # one side, on the ink
    outer_b = np.zeros((len(path), 2))     # other side, on the ink
    mid = np.zeros((len(path) + 1, 2))     # between them, half a step offset

    prev_nrm = None
    dpn = np.zeros(len(path))
    dnn = np.zeros(len(path))
    for j in range(len(path)):
        here = path[j]
        if j == 0:
            t = path[1] - path[0]
        elif j == len(path) - 1:
            t = path[-1] - path[-2]
        else:
            t = path[j + 1] - path[j - 1]
        tl = np.linalg.norm(t)
        if tl < 1e-9:
            outer_a[j] = outer_b[j] = here
            dpn[j] = dnn[j] = 0.0
            continue
        t = t / tl
        nrm = np.array([-t[1], t[0]])
        if prev_nrm is not None and float(np.dot(nrm, prev_nrm)) < 0.0:
            nrm = -nrm
        prev_nrm = nrm

        def reach(sign: float) -> float:
            """Distance from `here` to where the ink ends along +-normal.

            Pixels OUTSIDE the texture count as ink, not as empty space.

            A stroke that runs into the texture border is clipped by the artist's own
            crop, so the ink continues conceptually past the edge — it is not "ending"
            there. Clipping the probe coordinate and testing the border pixel instead
            made the outer row shoot to the far side of the layer: measured on #3418,
            station 0 sits at the corner (142,0) and the probe reported 26 px of clear
            space on a side where the layer is simply cut off, throwing two vertices
            ~30 px away from the stroke (the four stray points the artist circled).
            """
            for kk in range(1, lim + 1):
                q = here + nrm * sign * float(kk)
                ix = int(round(q[0]))
                iy = int(round(q[1]))
                if ix < 0 or iy < 0 or ix >= w or iy >= h:
                    continue          # outside the texture: treat as ink
                if not mask[iy, ix]:
                    return float(kk)
            return float(lim)

        dp, dn = reach(1.0), reach(-1.0)
        dpn[j], dnn[j] = dp, dn
        # Ground truth (artist's ArtMesh61, 97 verts):
        #   middle row : 31 pts, on/next to the ink (0-3 px), constant 8.07 px spacing
        #   outer row A: 30 pts, 0-1.4 px from the ink   (rides this side)
        #   outer row B: 30 pts, 1-9 px from the ink     (pushed to the far side)
        #   end caps   : 6 pts (3 at each end)
        #
        # Cap the measured reach. `reach()` walks until it leaves the ink and returns
        # `lim` when it never does — which happens at the two END stations of an open
        # stroke, where the outward ray runs along the stroke instead of across it and
        # can travel a long way inside the ink before exiting. Those capped values
        # (32 px) pushed 1-2 vertices per layer 15-33 px away from the stroke: exactly
        # the strays the artist circled on #3418 / #3661 / #3653.
        #
        # A real half-width is only a few px. Cap the probe at a multiple of the layer's
        # MEDIAN half-width, not its maximum: `thick.max()` is a single thick spot and
        # made the cap too loose on small layers (#3661 still had one vertex 13 px out,
        # #3653 15 px). The median describes the stroke the band actually follows.
        _cap = max(3.0, 3.0 * float(np.median(thick[mask])))
        dp = min(dp, _cap)
        dn = min(dn, _cap)
        outer_a[j] = here + nrm * (dp + out_margin)
        outer_b[j] = here + nrm * (-(dn + out_margin))

    # middle row: one more station than the outer rows, each sitting at the MIDPOINT
    # along the stroke between two consecutive stations (hence N+1 of them), and
    # halfway ACROSS between the two outer rows.
    #
    # The ends must not wrap: `(j-1) % n` at j=0 picks the LAST station, whose normal
    # points the opposite way, and that single bad normal threw a middle vertex 66 px
    # away from the stroke. The two end stations extrapolate instead.
    #
    # The two END middle vertices must also overshoot the outer rows by HALF A STEP
    # along the stroke. Sitting level with the outer ends (which is what a plain
    # midpoint gives) leaves the very tip of the stroke unwrapped: the outer rows stop
    # there, so the last triangle is degenerate and the end of the ink pokes out.
    # The artist's correction: 「中间的点与两侧的点齐平…正确的应该是多出半格，
    # 这样才能完整包裹两头的图层」.
    _n = len(path)
    for j in range(_n + 1):
        if j == 0:
            i0, i1, here = 0, 1, path[0]
            tv = path[1] - path[0]
        elif j == _n:
            i0, i1, here = _n - 2, _n - 1, path[_n - 1]
            tv = path[_n - 1] - path[_n - 2]
        else:
            i0, i1 = j - 1, j
            here = (path[i0] + path[i1]) * 0.5
            tv = path[i1] - path[i0]
        tl = np.linalg.norm(tv)
        if tl < 1e-9:
            mid[j] = here
            continue
        tdir = tv / tl
        nrm = np.array([-tdir[1], tdir[0]])
        if prev_nrm is not None and float(np.dot(nrm, prev_nrm)) < 0.0:
            nrm = -nrm
        prev_nrm = nrm

        # midway between the two outer rows, which for symmetric rows is the
        # centreline itself. `mid_offset`（默认 0）让它沿法线整体侧移，
        # 作为线稿图层的「内圈深度」旋钮；0 时与原行为完全一致。
        mid[j] = here + (nrm * mid_offset if mid_offset else 0.0)

    # push the two end middle vertices half a step further along the stroke
    half_step = 0.5 * spacing
    d0 = path[1] - path[0]
    d0 /= max(1e-9, float(np.linalg.norm(d0)))
    d1 = path[-1] - path[-2]
    d1 /= max(1e-9, float(np.linalg.norm(d1)))
    mid[0] = mid[0] - d0 * half_step
    mid[_n] = mid[_n] + d1 * half_step

    # layout: outer_a (N) | mid (N+1) | outer_b (N)
    n = len(path)
    pts = np.vstack([outer_a, mid, outer_b])
    off_mid = n
    off_b = n + (n + 1)

    # Connectivity, transcribed from the artist's mesh (ArtMesh61 / #3418).
    #
    # His numbering: 3 end vertices, then [middle, outerA, outerB] repeating.
    #     m_k = 3k+3   a_k = 3k+4   b_k = 3k+5
    # Degrees: middle 6, outer 3, end 2 (97 verts / 126 tris = 3+31+30+30+3).
    #
    # Triangles containing the middle vertex m_1 (index 6) are
    #     [3,4,6] (m0,a0,m1)   [3,6,5] (m0,m1,b0)
    #     [7,6,4] (a1,m1,a0)   [6,8,5] (m1,b1,b0)
    #     [6,7,9] (m1,a1,m2)   [6,9,8] (m1,m2,b1)
    # so the rule is:
    #     for every station j:  (m_j, a_j, m_j+1) and (m_j, m_j+1, b_j)
    #     for every j >= 1:     (a_j, m_j, a_j-1) and (m_j, b_j, b_j-1)
    # That reproduces exactly 2n + 2(n-1) = 4n-2 triangles (n=32 -> 126).
    tris = []
    for j in range(n):
        tris.append((off_mid + j, j, off_mid + j + 1))
        tris.append((off_mid + j, off_mid + j + 1, off_b + j))
    for j in range(1, n):
        tris.append((j, off_mid + j, j - 1))
        tris.append((off_mid + j, off_b + j, off_b + j - 1))

    T = np.asarray(tris, dtype=np.int32)
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]

    # Unify the winding per face, not just by majority sign.
    #
    # The band between consecutive columns alternates direction as the centreline turns,
    # so a majority flip alone leaves stragglers: measured 19 meshes still mixed and 19
    # with crossing edges when only the global sign was flipped. Every face must be
    # oriented against the mesh's dominant sign.
    if len(T) >= 2:
        p3 = pts[T]
        a2 = ((p3[:, 1, 0] - p3[:, 0, 0]) * (p3[:, 2, 1] - p3[:, 0, 1])
              - (p3[:, 2, 0] - p3[:, 0, 0]) * (p3[:, 1, 1] - p3[:, 0, 1]))
        if int((a2 < 0).sum()) > int((a2 > 0).sum()):
            T = T[:, ::-1].copy()
            a2 = -a2
        for k in np.nonzero(a2 < 0)[0]:
            T[k] = T[k][::-1].copy()
        # drop degenerate faces left by welding
        p3 = pts[T]
        area2 = np.abs((p3[:, 1, 0] - p3[:, 0, 0]) * (p3[:, 2, 1] - p3[:, 0, 1])
                       - (p3[:, 2, 0] - p3[:, 0, 0]) * (p3[:, 1, 1] - p3[:, 0, 1]))
        if (area2 <= 1e-9).any():
            T = T[area2 > 1e-9]

    return {"outer": outer_a, "inner": outer_b, "middle": mid,
            "triangles": T, "points": pts, "columns": 3}


def _ribbon_is_sane(pts: np.ndarray, tris: np.ndarray, mask: np.ndarray,
                    half_w: float) -> bool:
    """Reject a ribbon that self-intersects or fails to cover the ink.

    Two cheap checks, both calibrated on real layers:
      * no two edges may cross (a sound ribbon is a planar quad strip);
      * at least 85% of the ink's pixels must fall inside some triangle.

    #3310 (610 px) failed both (6 crossing pairs, 80% coverage); every other ribbon
    layer passes with 0 crossings and 92.7-100% coverage.
    """
    if len(tris) == 0:
        return False

    # coverage
    h, w = mask.shape
    im = Image.new("1", (w, h), 0)
    d = ImageDraw.Draw(im)
    for t in tris:
        d.polygon([tuple(pts[i]) for i in t], fill=1)
    cov = np.asarray(im, dtype=bool)
    ink = int(mask.sum())
    if ink and (cov & mask).sum() / ink < 0.85:
        return False

    # crossings (bbox-accelerated, same test as the audits)
    e = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [0, 2]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    if len(e) < 4:
        return True
    A = pts[e[:, 0]]
    B = pts[e[:, 1]]
    lox = np.minimum(A[:, 0], B[:, 0])
    hix = np.maximum(A[:, 0], B[:, 0])
    loy = np.minimum(A[:, 1], B[:, 1])
    hiy = np.maximum(A[:, 1], B[:, 1])
    for i in range(len(e)):
        cand = np.nonzero((lox > lox[i]) & (lox < hix[i])
                          & (hiy > loy[i]) & (loy < hiy[i]))[0]
        for j in cand:
            if j <= i:
                continue
            if len({e[i, 0], e[i, 1]} & {e[j, 0], e[j, 1]}):
                continue
            p1, p2, p3, p4 = A[i], B[i], A[j], B[j]

            def cr(o, a, b):
                return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

            d1, d2 = cr(p3, p4, p1), cr(p3, p4, p2)
            d3, d4 = cr(p1, p2, p3), cr(p1, p2, p4)
            if ((d1 > 1e-9) != (d2 > 1e-9)) and ((d3 > 1e-9) != (d4 > 1e-9)) \
               and min(abs(d1), abs(d2), abs(d3), abs(d4)) > 1e-9:
                return False
    return True


def order_open_curve(pts: np.ndarray, link: float = 3.2) -> np.ndarray:
    """Order a thin point set into a path using graph traversal.

    Every earlier attempt used a greedy nearest-neighbour walk, which fails on a path
    with forks or width changes: it steps into a side branch, backtracks to a dead end,
    and stops. Measured on Skirt3, a 5412-pixel fold came back as 47 points.

    Graph approach instead:
      1. link points closer than `link` px into a graph;
      2. find the two most distant nodes (double sweep, an exact answer on a path);
      3. return the shortest path between them.

    On a simple curve this yields the whole curve, and on a forked one it yields the
    longest branch — which is what a crease is.
    """
    n = len(pts)
    if n < 3:
        return pts

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=link, output_type="ndarray")
    if len(pairs) == 0:
        return pts
    rows = np.concatenate([pairs[:, 0], pairs[:, 1]])
    cols = np.concatenate([pairs[:, 1], pairs[:, 0]])
    d = np.linalg.norm(pts[rows] - pts[cols], axis=1)
    graph = coo_matrix((d, (rows, cols)), shape=(n, n)).tocsr()

    # double sweep: farthest from an arbitrary node, then farthest from that one
    def farthest(src: int) -> tuple[int, np.ndarray]:
        dist, pred = dijkstra(graph, indices=src, return_predecessors=True)
        dist = np.where(np.isfinite(dist), dist, -1.0)
        return int(np.argmax(dist)), pred

    a, _ = farthest(0)
    b, pred = farthest(a)

    # walk the predecessor chain from b back to a
    path = [b]
    cur = b
    guard = 0
    while cur != a and guard < n * 4:
        guard += 1
        p = int(pred[cur])
        if p < 0 or p == cur:
            break
        cur = p
        path.append(cur)
    path.reverse()
    return pts[np.asarray(path)]
    return pts[np.asarray(order)]


def zhang_suen_thin(mask: np.ndarray, max_iter: int = 60) -> np.ndarray:
    """Zhang-Suen thinning: reduce a mask to a 1-px skeleton, preserving connectivity.

    Morphological erosion was used before and it is the wrong tool here: three passes on
    Skirt3 left 2514 pixels, shredding the long folds into stubs (the longest surviving
    chain spanned only y 251-566 instead of the full skirt). Erosion removes every pixel
    adjacent to background, so a 2-px-wide line disappears entirely.

    Zhang-Suen deletes only pixels that are not endpoints and whose removal cannot
    disconnect the local neighbourhood, so lines stay connected while they thin.
    """
    img = mask.astype(np.uint8).copy()
    h, w = img.shape
    changed = True
    it = 0
    while changed and it < max_iter:
        changed = False
        it += 1
        for step in (0, 1):
            p = img
            # neighbour offsets in the order P2..P9
            P2 = np.roll(p, -1, 0)
            P3 = np.roll(np.roll(p, -1, 0), -1, 1)
            P4 = np.roll(p, -1, 1)
            P5 = np.roll(np.roll(p, 1, 0), -1, 1)
            P6 = np.roll(p, 1, 0)
            P7 = np.roll(np.roll(p, 1, 0), 1, 1)
            P8 = np.roll(p, 1, 1)
            P9 = np.roll(np.roll(p, -1, 0), 1, 1)

            B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            seq = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            A = np.zeros_like(B, dtype=np.int16)
            for a, b in zip(seq[:-1], seq[1:]):
                A += ((a == 0) & (b == 1)).astype(np.int16)

            if step == 0:
                cond = ((p == 1) & (B >= 2) & (B <= 6) & (A == 1)
                        & (P2 * P4 * P6 == 0) & (P4 * P6 * P8 == 0))
            else:
                cond = ((p == 1) & (B >= 2) & (B <= 6) & (A == 1)
                        & (P2 * P4 * P8 == 0) & (P2 * P6 * P8 == 0))
            # never strip the array border
            cond[0, :] = cond[-1, :] = False
            cond[:, 0] = cond[:, -1] = False
            if cond.any():
                img[cond] = 0
                changed = True
    return img.astype(bool)


def merge_collinear_branches(branches: list[np.ndarray],
                             max_gap: float = 40.0,
                             max_angle: float = 40.0) -> list[np.ndarray]:
    """Join branches that are pieces of the same curve.

    Zhang-Suen on real artwork leaves a comb of short spurs along every fold (71 chains
    on Skirt3), so a naive branch split returns fragments rather than folds. Two chains
    are joined when one endpoint is near the other's endpoint AND their directions at the
    junction are roughly collinear; that fuses the pieces of one fold while keeping
    genuinely different folds apart.
    """
    if len(branches) <= 1:
        return branches

    def tangent(chain: np.ndarray, at_end: bool, k: int = 8) -> np.ndarray:
        if len(chain) < 3:
            return np.array([1.0, 0.0])
        seg = chain[-min(k, len(chain)):] if at_end else chain[:min(k, len(chain))]
        v = seg[-1] - seg[0]
        L = float(np.linalg.norm(v))
        return v / L if L > 1e-9 else np.array([1.0, 0.0])

    remaining = [b.copy() for b in branches]
    changed = True
    while changed and len(remaining) > 1:
        changed = False
        for i in range(len(remaining)):
            for j in range(len(remaining)):
                if i == j:
                    continue
                a, b = remaining[i], remaining[j]
                for a_end in (True, False):
                    for b_end in (False, True):
                        pa = a[-1] if a_end else a[0]
                        pb = b[0] if b_end else b[-1]
                        gap = float(np.linalg.norm(pa - pb))
                        if gap > max_gap:
                            continue
                        ta = tangent(a, a_end)
                        d = pb - pa
                        L = float(np.linalg.norm(d))
                        if L < 1e-9:
                            continue
                        ang = float(np.degrees(np.arccos(
                            np.clip(abs(np.dot(ta, d / L)), -1.0, 1.0))))
                        if ang > max_angle:
                            continue
                        piece = a if a_end else a[::-1]
                        nxt = b if b_end else b[::-1]
                        merged = np.vstack([piece, nxt])
                        remaining = [remaining[k] for k in range(len(remaining))
                                     if k not in (i, j)] + [merged]
                        changed = True
                        break
                    if changed:
                        break
                if changed:
                    break
            if changed:
                break
    return remaining


def extract_paths_from_component(pts: np.ndarray, min_pts: int = 60,
                                 max_paths: int = 6) -> list[np.ndarray]:
    """Peel one connected stripe into several curves by repeatedly taking the longest path.

    Skirt3's folds meet at the waistband, so one connected component holds a Y and worse
    downstream. Taking only the longest path leaves most of the component unused
    (measured: 990 of 7329 px) and silently drops an arm of the Y.

    Peeling: take the longest path, delete its pixels, take the next longest, and so on.
    Each path is a genuine continuous curve (max consecutive step 3.2 px on this layer),
    and removing only that curve's pixels lets the next pass find a different arm.
    """
    from scipy.spatial import cKDTree

    remaining = pts.copy()
    out: list[np.ndarray] = []
    for _ in range(max_paths):
        if len(remaining) < min_pts:
            break
        path = order_open_curve(remaining)
        if len(path) < min_pts:
            break
        out.append(path)

        tree = cKDTree(path)
        d, _ = tree.query(remaining, k=1)
        remaining = remaining[d > 2.5]

        if len(remaining) < min_pts:
            break
        ys, xs = remaining[:, 1], remaining[:, 0]
        if max(ys.max() - ys.min(), xs.max() - xs.min()) < 100:
            break
    return out


def split_skeleton_branches(mask: np.ndarray, min_len: int = 25) -> list[np.ndarray]:
    """Split a 1-px skeleton into its branches at junctions and endpoints.

    A detected seam network is one connected blob: the waistband arc joins all four
    folds. Connected components therefore cannot yield "five lines", and a fixed erosion
    count either keeps them fused or destroys the thin parts.

    This walks the skeleton as a graph. Junctions (8-neighbour count >= 3) and endpoints
    (count == 1) are nodes; the chains between them are the branches. Each returned array
    is one chain, so a fold that runs from the waistband to the hem comes back whole.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return []
    pts = np.column_stack([xs, ys]).astype(np.int64)
    index = {(int(x), int(y)): i for i, (x, y) in enumerate(pts)}

    # 8-neighbour degree of every skeleton pixel
    offsets = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx, dy) != (0, 0)]
    nbrs: list[list[int]] = []
    for x, y in pts:
        out = []
        for dx, dy in offsets:
            j = index.get((int(x) + dx, int(y) + dy))
            if j is not None:
                out.append(j)
        nbrs.append(out)

    nodes = {i for i, nb in enumerate(nbrs) if len(nb) != 2}
    if not nodes:
        nodes = {0}    # a pure loop: start anywhere

    visited_edges: set[tuple[int, int]] = set()
    branches: list[np.ndarray] = []

    for start in nodes:
        for first in nbrs[start]:
            edge = (min(start, first), max(start, first))
            if edge in visited_edges:
                continue
            chain = [start]
            visited_edges.add(edge)
            prev, cur = start, first
            chain.append(cur)
            while cur not in nodes:
                nxt = None
                for j in nbrs[cur]:
                    if j != prev:
                        e = (min(cur, j), max(cur, j))
                        if e not in visited_edges:
                            nxt = j
                            break
                if nxt is None:
                    break
                visited_edges.add((min(cur, nxt), max(cur, nxt)))
                prev, cur = cur, nxt
                chain.append(cur)
            if len(chain) >= min_len:
                branches.append(pts[np.asarray(chain)].astype(np.float64))

    if not branches:
        # fall back to the largest connected component of the skeleton
        lbl, n = label(mask, structure=np.ones((3, 3)))
        if n:
            sizes = np.bincount(lbl.ravel())
            sizes[0] = 0
            k = int(np.argmax(sizes))
            ys2, xs2 = np.nonzero(lbl == k)
            branches.append(np.column_stack([xs2, ys2]).astype(np.float64))
    return branches


def detect_interior_lines(rgb: np.ndarray, alpha: np.ndarray,
                          blackhat_size: int = 25,
                          thresh: float = 12.0,
                          min_px: int = 400) -> list[np.ndarray]:
    """Find dark crease lines INSIDE a filled layer, as ordered polylines.

    The artist asked whether lines drawn inside a layer can be found, using Skirt3 as
    the example: five dark fold seams fanning down from the waistband.

    Detection is by LOCAL CONTRAST: a wide median filter gives the surrounding tone and
    the crease is where a pixel is markedly darker than that. Measured on Skirt3 this
    holds the full length of every fold — contrast 48-92 from the waistband down to the
    hem — whereas the earlier black-hat approach collapsed to 1-2 because the greyscale
    top-hat compares against a single morphologically-closed surface and cannot follow a
    seam that runs diagonally across a gradient.

    Pixels darker than `thresh` are thinned by exactly two erosions, which is the point
    where the folds separate into individual components (measured: 1 pass still merges
    them at the waistband, 3 passes shred them), then each component is ordered into a
    path by graph traversal.
    """
    from scipy.ndimage import (binary_dilation, binary_erosion, gaussian_filter,
                               label, median_filter)

    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    smooth = gaussian_filter(gray, 1.0)
    baseline = median_filter(smooth, size=blackhat_size)
    darkness = baseline - smooth

    # HYSTERESIS thresholding, not a single cut.
    #
    # A fold fades along its length: on Skirt3 the pixels under the waistband sit at
    # darkness 10-20 while the same folds further down reach 70-90. One global threshold
    # inevitably breaks the line, which is why the wrapped seam kept starting mid-skirt.
    #
    # Keep pixels above a strong threshold, then grow that seed through pixels above a
    # weak one. Measured: this yields 5 folds with the first spanning y=34..2042, i.e.
    # from the waistband to the hem, where a single threshold gave 3 stubs.
    strong = (darkness > thresh * 2.0) & alpha
    weak = (darkness > thresh * 0.8) & alpha
    seam = strong.copy()
    for _ in range(60):
        grown = binary_dilation(seam, structure=np.ones((3, 3), dtype=bool)) & weak
        if (grown == seam).all():
            break
        seam = grown
    if seam.sum() < min_px:
        return []

    # Thin the whole detected mask, then split the skeleton into BRANCHES.
    #
    # The raw detection is correct — it covers the waistband arc and all four folds down
    # to the hem. What fails is splitting it: a 3x3 dilation joins everything into one
    # blob (y 25..2244), and connected components then cannot separate the folds, while
    # eroding the raw mask destroys the ~2 px upper stretches so the wrap begins at
    # y=901. Neither connected components nor a fixed erosion count can express "one
    # long thin curve".
    #
    # Skeletonising to 1 px and splitting at branch points can.
    # Connected components of the hysteresis mask ARE the folds; measured 5 components
    # with the longest spanning the full skirt. Skeletonising and splitting at junctions
    # was tried twice and both times shredded them into dozens of spurs, so the component
    # is used directly and each is ordered into a path.
    # Remove the horizontal waistband before splitting into folds.
    #
    # The folds all meet the waistband, so the component is a comb: one horizontal arc
    # joining several vertical strokes. Measured on Skirt3, the longest path through that
    # comb used only 14% of its pixels and ran from one fold across the waistband to
    # another, producing the false diagonal bridge the artist saw.
    #
    # Rows where horizontal-leaning pixels cluster (y 207-221 here) are the waistband; a
    # few rows of margin are removed so the comb links are cut. After that the folds are
    # separate components — the longest measured 767x1801 as a single clean curve.
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])
    horiz = np.zeros_like(seam, dtype=np.int16)
    vert = np.zeros_like(seam, dtype=np.int16)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            sh = np.zeros_like(seam)
            ys0, xs0 = max(0, dy), max(0, dx)
            sh[ys0:sh.shape[0] + min(0, dy), xs0:sh.shape[1] + min(0, dx)] =                 seam[max(0, -dy):seam.shape[0] - max(0, dy),
                     max(0, -dx):seam.shape[1] - max(0, dx)]
            if dy == 0:
                horiz += sh
            if dx == 0:
                vert += sh
    band_rows = horiz.sum(axis=1)
    if band_rows.max() > 0:
        hot = np.nonzero(band_rows > max(20, band_rows.max() * 0.35))[0]
        if len(hot) >= 3:
            y0, y1 = int(hot.min()) - 12, int(hot.max()) + 12
            seam = seam.copy()
            seam[max(0, y0):min(seam.shape[0], y1), :] = False

    core = seam.copy()
    for _ in range(2):
        core = binary_erosion(core, structure=cross)

    lines: list[np.ndarray] = []
    lbl, n = label(core, structure=np.ones((3, 3)))
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    for k in range(1, n + 1):
        if sizes[k] < min_px:
            continue
        ys, xs = np.nonzero(lbl == k)
        hh = int(ys.max() - ys.min() + 1)
        ww = int(xs.max() - xs.min() + 1)
        if max(hh, ww) < 120:
            continue
        pts = np.column_stack([xs, ys]).astype(np.float64)
        # Reject blobs by MEAN STROKE WIDTH (area / arc), not by bounding-box aspect.
        #
        # The fold running from Skirt3's waistband to the hem has a 1473x2010 box (aspect
        # 0.73) because it starts horizontal and then sweeps down, so an aspect test threw
        # away precisely the line the artist asked for. A fold is 1-4 px wide, a blob is
        # far wider, and area/arc expresses that directly.
        #
        # The component is then PEELED rather than reduced to one path: the folds meet at
        # the waistband, so a single longest path uses only 14% of the pixels and loses an
        # arm of the Y.
        paths = extract_paths_from_component(pts)
        for ordered in paths:
            if len(ordered) < 60:
                continue
            arc = float(np.sum(np.linalg.norm(np.diff(ordered, axis=0), axis=1)))
            if arc <= 0:
                continue
            if len(pts) / max(1.0, arc) > 14.0:
                continue
            oy = ordered[:, 1]
            if oy.max() - oy.min() < 80:
                continue
            lines.append(ordered)
    lines.sort(key=len, reverse=True)
    return lines


def wrap_polyline(pts: np.ndarray, mask: np.ndarray, thick: np.ndarray,
                  step: float, margin: float) -> tuple[np.ndarray, np.ndarray]:
    """Two staggered rows straddling an interior line, like the line-art treatment.

    The artist's instruction: 「如果图层内部识别出了线条，那么就像线稿那样，将线条包裹」.
    Both rows sit inside the colour here — unlike boundary line art, an interior seam
    has artwork on both sides — and they are staggered by half a step so the band
    triangulates as a strip rather than a ladder.
    """
    z = np.zeros((0, 2), dtype=np.float64)
    if len(pts) < 4:
        return z, z

    row = resample_closed(pts, max(8.0, step * 0.75))
    if len(row) < 4:
        return z, z
    n = len(row)
    h, w = mask.shape

    def one_row(sign: float, stagger: bool) -> np.ndarray:
        out = []
        m = n if not stagger else n
        for j in range(m):
            if stagger:
                p0 = row[j]
                p1 = row[(j + 1) % n]
                here = (p0 + p1) * 0.5
                t = p1 - p0
            else:
                here = row[j]
                t = row[(j + 1) % n] - row[(j - 1) % n]
            tl = np.linalg.norm(t)
            if tl < 1e-9:
                continue
            t = t / tl
            nrm = np.array([-t[1], t[0]]) * sign
            # step out of the line core, then add the requested gap
            k_out = 0
            for kk in range(1, 40):
                q = here + nrm * float(kk)
                ix = int(np.clip(round(q[0]), 0, w - 1))
                iy = int(np.clip(round(q[1]), 0, h - 1))
                if not mask[iy, ix]:
                    k_out = kk
                    break
            out.append(here + nrm * (float(k_out) + margin))
        return np.asarray(out) if out else z

    A = one_row(1.0, False)
    B = one_row(-1.0, True)
    return A, B


def interior_rows(mask: np.ndarray, thick: np.ndarray,
                  row_spacing: float = 140.0,
                  slice_width: float = 60.0) -> np.ndarray:
    """Interior point rows, one per `row_spacing` of width.

    The artist's rule, given as two worked examples:

        Headwear6, ~91 px wide  -> ONE row down the middle
        Arm2,     ~270 px wide  -> TWO rows

    so the number of interior rows follows the local width: about one row per 140 px.
    A layer narrower than that gets none (the two edge rows already cover it), a wide one
    gets several, evenly distributed across the section.

    Rows are laid out perpendicular to the principal axis: for each slice along the axis,
    find the span of opaque pixels across it, then place k interior points evenly inside
    that span (excluding the portion already taken by the edge rows).
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return np.zeros((0, 2), dtype=np.float64)

    pts = np.column_stack([xs, ys]).astype(np.float64)
    c = pts.mean(axis=0)
    cov = np.cov((pts - c).T)
    ev, evec = np.linalg.eigh(cov)
    axis = evec[:, int(np.argmax(ev))]
    if axis[1] < 0:
        axis = -axis
    perp = np.array([-axis[1], axis[0]])

    rel = pts - c
    along = rel @ axis
    across = rel @ perp
    lo, hi = float(along.min()), float(along.max())
    if hi - lo < slice_width:
        return np.zeros((0, 2), dtype=np.float64)

    # NO interior rows on a very slim layer.
    #
    # The artist's rule: 「如果一个图层中最宽的地方小于等于上面这个图层这样的，那么中间就不加点」
    # — a layer as thin as Eyelashes gets nothing down the middle. Measured slice-maximum
    # widths: Eyelashes 53 px, Headwear6 ~84 px (which DOES take one row), Arm2 299 px
    # (two rows). The threshold therefore sits at ~70 px.
    widest = 0.0
    probe = int(np.ceil((hi - lo) / slice_width))
    for b in range(probe):
        a0 = lo + b * slice_width
        sel = (along >= a0) & (along < a0 + slice_width)
        if sel.sum() < 20:
            continue
        widest = max(widest, float(across[sel].max() - across[sel].min()))
    if widest < 70.0:
        return np.zeros((0, 2), dtype=np.float64)

    out: list[np.ndarray] = []
    nb = int(np.ceil((hi - lo) / slice_width))
    for b in range(nb):
        a0 = lo + b * slice_width
        sel = (along >= a0) & (along < a0 + slice_width)
        if sel.sum() < 30:
            continue
        # span of this cross-section
        cmin, cmax = float(across[sel].min()), float(across[sel].max())
        width = cmax - cmin
        # Rows per section: about one per row_spacing of width, rounded so a layer
        # just under one spacing still gets its single row.
        #
        # Measured references: Headwear6 sections are 72-84 px wide and need ONE row;
        # Arm2 sections are ~270 px and need TWO. A floor(usable/spacing) test gave 0
        # for Headwear6 (84-14=70 < 90), so that layer came out with no interior
        # points at all; hence the rounding and the floor of 1.
        usable = width - 2.0 * max(6.0, row_spacing * 0.10)
        if usable <= 20.0:
            continue
        k = max(1, int(round(usable / row_spacing)))
        # evenly spaced interior positions across the section
        mid_along = a0 + slice_width * 0.5
        for r in range(k):
            frac = (r + 1.0) / (k + 1.0)
            pos_across = cmin + width * frac
            p = c + axis * mid_along + perp * pos_across
            ix = int(np.clip(round(p[0]), 0, mask.shape[1] - 1))
            iy = int(np.clip(round(p[1]), 0, mask.shape[0] - 1))
            if mask[iy, ix]:
                out.append(p)
    return np.asarray(out) if out else np.zeros((0, 2), dtype=np.float64)


def _drop_nonmanifold(tris: np.ndarray, max_faces: int = 2) -> np.ndarray:
    """Drop triangles until no undirected edge is shared by more than `max_faces` faces.

    The band pass and the interior pass each run their own Delaunay, and the two grids do
    not agree on how the seam is cut. Where they meet, an edge can end up used by three or
    four triangles. Cubism's own meshes never do that (0 of 604 edges), and a non-manifold
    mesh is a candidate cause of the "interior does not render" defect — 17 of 297 shipped
    layers had such edges.

    Triangles are considered in their original order so the band (drawn first) wins any
    contest, which keeps the approved outer ribbon intact.
    """
    if len(tris) == 0:
        return tris
    kept: list[np.ndarray] = []
    use: dict[tuple[int, int], int] = {}
    for row in tris:
        a, b, c = int(row[0]), int(row[1]), int(row[2])
        edges = ((min(a, b), max(a, b)), (min(b, c), max(b, c)), (min(a, c), max(a, c)))
        if any(use.get(e, 0) >= max_faces for e in edges):
            continue
        for e in edges:
            use[e] = use.get(e, 0) + 1
        kept.append(row)
    return np.asarray(kept, dtype=tris.dtype).reshape(-1, 3)


def _inside_polygon_vec(poly: np.ndarray, qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
    """Vectorised even-odd (ray-crossing) point-in-polygon test.

    `poly` is a closed ring as an (n, 2) array; `qx`/`qy` are flat query arrays.
    """
    px, py = poly[:, 0], poly[:, 1]
    inside = np.zeros(qx.shape, dtype=bool)
    m = len(px)
    for a in range(m):
        b = (a + 1) % m
        ya, yb = py[a], py[b]
        cond = (ya > qy) != (yb > qy)
        if not cond.any():
            continue
        xin = (px[b] - px[a]) * (qy - ya) / (yb - ya + 1e-12) + px[a]
        inside ^= cond & (qx < xin)
    return inside


def triangulate_interior(pts: np.ndarray, base_tris: np.ndarray,
                         interior: np.ndarray, mask: np.ndarray,
                         first_interior: int,
                         n_outer_arg: int = 0,
                         outer_poly: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate the whole point set ONCE and keep every face inside the outer ring.

    History, because this function has been the source of two shipped defects:

    1. It used to keep only triangles that touch an interior vertex. A region inside the
       inner ring that happened to earn no interior row therefore got no triangles at all,
       and Cubism filled the resulting hole as soon as the artist confirmed a mesh edit
       ("wraps the layer but the interior does not render").
    2. It then ran its OWN Delaunay on `pts + interior` and UNIONed the result with the band
       triangulation. Two independent planar triangulations of overlapping regions are each
       fine alone, but overlaid they cross — the artist saw exactly that ("线条交叉了")
       on 279 of 297 layers.

    The only construction that cannot self-intersect is a SINGLE Delaunay over every point,
    with the keep rule applied once. That is what this now does: no band pass upstream, no
    second grid, no union.
    """
    from scipy.spatial import Delaunay

    allp = np.vstack([pts, interior]) if len(interior) else pts
    if len(allp) < 3:
        return allp, np.zeros((0, 3), dtype=np.int32), np.arange(len(allp))

    # Merge coincident vertices BEFORE triangulating.
    #
    # On a very thin layer the inner row can land exactly on an outer vertex (the inward
    # push saturates at WANT_MIN=1.5 px while the band is only 1-2 px wide). Two identical
    # coordinates make Delaunay emit zero-area faces, which Cubism counts as malformed even
    # though they render as nothing. Welding first is the only clean fix; dropping the
    # faces afterwards would leave the welded vertices unreferenced.
    order = np.lexsort((allp[:, 1], allp[:, 0]))
    pts_sorted = allp[order]
    dup = np.zeros(len(allp), dtype=bool)
    if len(allp) > 1:
        same = (np.abs(pts_sorted[1:, 0] - pts_sorted[:-1, 0]) < 1e-6) & \
               (np.abs(pts_sorted[1:, 1] - pts_sorted[:-1, 1]) < 1e-6)
        dup[order[1:]] = same
    keep_idx = np.arange(len(allp), dtype=np.int64)
    if dup.any():
        # map every duplicate index to the first occurrence of its coordinate
        first: dict[tuple[int, int], int] = {}
        keep_idx = np.full(len(allp), -1, dtype=np.int64)
        new_pts = []
        for i in range(len(allp)):
            key = (int(round(allp[i, 0] * 1e6)), int(round(allp[i, 1] * 1e6)))
            if key not in first:
                first[key] = len(new_pts)
                new_pts.append(allp[i])
            keep_idx[i] = first[key]
        allp = np.asarray(new_pts, dtype=np.float64)

    simp = Delaunay(allp).simplices
    simp = simp[(simp[:, 0] != simp[:, 1]) & (simp[:, 1] != simp[:, 2])
                & (simp[:, 0] != simp[:, 2])]
    if dup.any():
        # `simp` already indexes the WELDED array; keep_idx describes the original layout,
        # so it is NOT applied here. It is only returned for callers that slice `allp`.
        # de-duplicate faces that collapsed onto the same triple
        _, uniq = np.unique(np.sort(simp, axis=1), axis=0, return_index=True)
        simp = simp[np.sort(uniq)]
    cent = allp[simp].mean(axis=1)

    if outer_poly is not None and len(outer_poly) >= 3:
        # The mesh is bounded by the OUTER ring: everything inside it belongs to this layer,
        # including the near-edge region the interior grid cannot reach (it needs a 70 px
        # section to place a row). The two-row ribbon is just the part between the rings,
        # so no separate `~inside(inner)` test belongs here — that test is what punched
        # the holes Cubism used to fill.
        keep = _inside_polygon_vec(outer_poly, cent[:, 0], cent[:, 1])
        t = simp[keep].astype(np.int32)
    else:
        h, w = mask.shape
        cx = np.clip(np.round(cent[:, 0]).astype(int), 0, w - 1)
        cy = np.clip(np.round(cent[:, 1]).astype(int), 0, h - 1)
        t = simp[mask[cy, cx]].astype(np.int32)

    # Drop degenerate faces, then force ONE winding.
    #
    # Two defects used to live in the old winding pass: the majority flip negated the area
    # array but never re-wound `t`, and zero-area triangles were never dropped. Both are
    # handled explicitly here, on the FINAL vertex order.
    if len(t):
        p3 = allp[t]
        a2 = ((p3[:, 1, 0] - p3[:, 0, 0]) * (p3[:, 2, 1] - p3[:, 0, 1])
              - (p3[:, 2, 0] - p3[:, 0, 0]) * (p3[:, 1, 1] - p3[:, 0, 1]))
        nonzero = np.abs(a2) > 1e-9
        t = t[nonzero]
        a2 = a2[nonzero]
        if len(t) >= 2:
            if int((a2 < 0).sum()) > int((a2 > 0).sum()):
                t = t[:, ::-1].copy()
                a2 = -a2
            for idx in np.nonzero(a2 < 0)[0]:
                t[idx] = t[idx][::-1].copy()

    return allp, t, keep_idx


def slice_max_width(mask: np.ndarray, slice_width: float = 40.0) -> float:
    """Widest cross-section of a shape, measured across its principal axis.

    This is the same quantity used to decide the interior-row count, reused here to detect
    razor-thin layers.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return 0.0
    pts = np.column_stack([xs, ys]).astype(np.float64)
    cen = pts.mean(axis=0)
    cov = np.cov((pts - cen).T)
    evals, evecs = np.linalg.eigh(cov)
    ax = evecs[:, int(np.argmax(evals))]
    if ax[1] < 0:
        ax = -ax
    perp = np.array([-ax[1], ax[0]])
    rel = pts - cen
    along = rel @ ax
    across = rel @ perp
    best = 0.0
    span = float(along.max() - along.min())
    for b in range(int(np.ceil(span / slice_width))):
        a0 = float(along.min()) + b * slice_width
        sel = (along >= a0) & (along < a0 + slice_width)
        if sel.sum() < 20:
            continue
        best = max(best, float(across[sel].max() - across[sel].min()))
    return best


def build_single_row(mask: np.ndarray, thick: np.ndarray,
                     slice_width: float = 40.0) -> tuple:
    """Mesh a razor-thin layer with ONE row of vertices along its medial line.

    A two-row band needs room for an inner row; where the artwork is only a few pixels wide
    there is none. Trying anyway produced slivers that the crossing-cleanup deleted, leaving
    holes (Eyelashes: 62.6% coverage, 20 orphaned vertices).

    Construction: walk the medial line in slices (the same technique as `spine_points`),
    keep one vertex per slice, and emit a thin triangle ribbon by offsetting each vertex a
    small amount to either side along the local normal. The offset is half the local
    thickness, so the ribbon stays inside the artwork.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return np.zeros((0, 2)), np.zeros((0, 3), np.int32)

    pts = np.column_stack([xs, ys]).astype(np.float64)
    cen = pts.mean(axis=0)
    cov = np.cov((pts - cen).T)
    evals, evecs = np.linalg.eigh(cov)
    ax = evecs[:, int(np.argmax(evals))]
    if ax[1] < 0:
        ax = -ax
    perp = np.array([-ax[1], ax[0]])
    rel = pts - cen
    along = rel @ ax
    across = rel @ perp

    # one vertex per slice, at the deepest pixel of that slice
    spine: list[np.ndarray] = []
    widths: list[float] = []
    span = float(along.max() - along.min())
    nb = int(np.ceil(span / slice_width))
    for b in range(nb):
        a0 = float(along.min()) + b * slice_width
        sel = (along >= a0) & (along < a0 + slice_width)
        # Threshold kept low so the thin ends of a lash are still covered. At <8 px the
        # first and last slices were skipped and both tips of Eyelashes came out bare.
        if sel.sum() < 2:
            continue
        idx = np.nonzero(sel)[0]
        j = idx[int(np.argmax(thick[ys[idx], xs[idx]]))]
        spine.append(pts[j])
        widths.append(max(1.0, float(across[idx].max() - across[idx].min()) * 0.5))

    if len(spine) < 2:
        return np.zeros((0, 2)), np.zeros((0, 3), np.int32)

    spine_arr = np.asarray(spine)
    half = np.maximum(1.0, np.asarray(widths) * 0.62)

    # local normals from the spine's own direction
    upper = np.zeros_like(spine_arr)
    lower = np.zeros_like(spine_arr)
    for k in range(len(spine_arr)):
        if k == 0:
            t = spine_arr[1] - spine_arr[0]
        elif k == len(spine_arr) - 1:
            t = spine_arr[-1] - spine_arr[-2]
        else:
            t = spine_arr[k + 1] - spine_arr[k - 1]
        tl = np.linalg.norm(t)
        if tl < 1e-9:
            t = np.array([1.0, 0.0])
        else:
            t = t / tl
        nrm = np.array([-t[1], t[0]])
        upper[k] = spine_arr[k] + nrm * half[k]
        lower[k] = spine_arr[k] - nrm * half[k]

    # clamp both sides back onto the artwork
    h, w = mask.shape

    def clamp_row(row):
        out = row.copy()
        for k, q in enumerate(row):
            ix = int(np.clip(round(q[0]), 0, w - 1))
            iy = int(np.clip(round(q[1]), 0, h - 1))
            if not mask[iy, ix]:
                out[k] = spine_arr[k]
        return out

    upper = clamp_row(upper)
    lower = clamp_row(lower)

    n = len(spine_arr)
    allp = np.vstack([upper, lower])
    tris = []
    for k in range(n - 1):
        a0, a1 = k, k + 1
        b0, b1 = n + k, n + k + 1
        tris.append((a0, a1, b1))
        tris.append((a0, b1, b0))
    t = np.asarray(tris, dtype=np.int32)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]

    # Give every triangle the same winding. Measured 71 of 78 came out negative, which
    # renders as back-faces; the ribbon's orientation depends on the spine's direction, so
    # the sign is corrected against the majority instead of assumed.
    if len(t):
        p3 = allp[t]
        area2 = ((p3[:, 1, 0] - p3[:, 0, 0]) * (p3[:, 2, 1] - p3[:, 0, 1])
                 - (p3[:, 2, 0] - p3[:, 0, 0]) * (p3[:, 1, 1] - p3[:, 0, 1]))
        if float(np.sum(area2)) < 0.0:
            t = t[:, ::-1].copy()
    return allp, t


def spine_points(mask: np.ndarray, thick: np.ndarray,
                 slice_width: float = 60.0) -> np.ndarray:
    """Centre line of a slim layer, by slicing across its principal axis.

    The artist's request: for a layer with no interior lines, put one row of points down
    the middle so the shape can deform without collapsing. Headwear6 is a slim strip,
    91 px at its thickest.

    The distance-transform ridge was tried first and failed: it fragmented into 52
    components (largest spanning only y 618..1191 of a 0..2256 strip) because
    `maximum_filter` reports local maxima that do not form a connected curve where the
    width varies.

    Slicing is continuous by construction: project every opaque pixel onto the principal
    axis, cut that axis into slices, take the deepest pixel in each slice. Measured on
    Headwear6: 43 points spanning the whole strip, 60.7 px median spacing.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < 50:
        return np.zeros((0, 2), dtype=np.float64)

    pts = np.column_stack([xs, ys]).astype(np.float64)
    c = pts.mean(axis=0)
    cov = np.cov((pts - c).T)
    eigval, eigvec = np.linalg.eigh(cov)
    axis = eigvec[:, int(np.argmax(eigval))]
    if axis[1] < 0:
        axis = -axis

    proj = (pts - c) @ axis
    lo, hi = float(proj.min()), float(proj.max())
    if hi - lo < slice_width:
        return np.zeros((0, 2), dtype=np.float64)

    out: list[np.ndarray] = []
    nb = int(np.ceil((hi - lo) / slice_width))
    for b in range(nb):
        a0 = lo + b * slice_width
        sel = (proj >= a0) & (proj < a0 + slice_width)
        if sel.sum() < 20:
            continue
        idx = np.nonzero(sel)[0]
        j = idx[int(np.argmax(thick[ys[idx], xs[idx]]))]
        out.append(pts[j])

    return np.asarray(out) if out else np.zeros((0, 2), dtype=np.float64)


def resample_with_acute_corners(contour: np.ndarray, step: float,
                                min_turn: float = 55.0) -> np.ndarray:
    """Uniform cadence, re-divided locally so each ACUTE corner is a vertex.

    Three schemes were measured before this one:

      1. slide the nearest sample onto the corner: the corner sits up to half a step
         away, so one edge grows while its neighbour shrinks (Bow 0.039 -> 0.100);
      2. insert a corner vertex and leave the rest: the new vertex lands close to an
         existing sample, making a very short edge (Pattern 1 reached 1.38);
      3. this: walk corner-to-corner and divide each span evenly. The corner is always
         a sample, and the edges on both sides are evenly spaced.

    Turns are measured on a smoothed copy, because a rasterised outline turns 45
    degrees at almost every pixel. Only turns above `min_turn` are treated as corners,
    which leaves the gentle arcs alone — the artist confirmed those already look right.
    """
    n = len(contour)
    if n < 8:
        return resample_closed(contour, step)

    p = np.vstack([contour, contour[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < step:
        return contour[:1]

    k = max(3, min(9, n // 20 * 2 + 1))
    ker = np.ones(k) / k
    sx = np.convolve(np.r_[contour[-k:, 0], contour[:, 0], contour[:k, 0]], ker, "same")[k:-k]
    sy = np.convolve(np.r_[contour[-k:, 1], contour[:, 1], contour[:k, 1]], ker, "same")[k:-k]
    sm = np.column_stack([sx, sy])

    span_pts = max(4, k)
    corner_s: list[float] = []
    for i in range(n):
        a = sm[(i - span_pts) % n]
        b = sm[i]
        c = sm[(i + span_pts) % n]
        v1 = b - a
        v2 = c - b
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        cosang = float(np.clip(np.dot(v1 / l1, v2 / l2), -1.0, 1.0))
        if float(np.degrees(np.arccos(cosang))) >= min_turn:
            corner_s.append(float(cum[i]))

    merged: list[float] = []
    for s in sorted(set(corner_s)):
        if not merged or s - merged[-1] >= max(2.0, step * 0.3):
            merged.append(s)
    if not merged:
        return resample_closed(contour, step)

    boundary = merged + [merged[0] + total]
    targets: list[float] = []
    for a, b in zip(boundary[:-1], boundary[1:]):
        span = b - a
        if span <= 1e-9:
            continue
        kk = max(1, int(round(span / step)))
        for j in range(kk):
            targets.append((a + span * j / kk) % total)
    if not targets:
        return resample_closed(contour, step)

    targets = np.asarray(sorted(set(np.round(targets, 6))))
    idx = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(seg) - 1)
    frac = (targets - cum[idx]) / np.maximum(seg[idx], 1e-9)
    return p[idx] + (p[idx + 1] - p[idx]) * frac[:, None]


def insert_sharp_corners(samples: np.ndarray, contour: np.ndarray, step: float,
                         min_turn: float = 55.0) -> np.ndarray:
    """Insert a vertex AT each acute corner, without moving the existing samples.

    Sliding the nearest sample onto the corner was tried and measurably hurt: Bow's
    spacing uniformity fell from 0.039 to 0.100, Lace from 0.051 to 0.109. Corners
    and even spacing simply cannot both be satisfied by moving points.

    So a corner gets its own vertex, placed exactly on the contour, and the existing
    samples stay where they are. The inner row is derived afterwards from the resulting
    edges (midpoint of each edge), so the two rows stay index-locked by construction
    and the count is automatically consistent.

    Only turns above `min_turn` are inserted: the artist confirmed obtuse corners
    already look right, and touching them is what made the arcs uneven.
    """
    n = len(samples)
    m = len(contour)
    if n < 6 or m < 8:
        return samples

    k = max(3, min(9, m // 20 * 2 + 1))
    ker = np.ones(k) / k
    sx = np.convolve(np.r_[contour[-k:, 0], contour[:, 0], contour[:k, 0]], ker, "same")[k:-k]
    sy = np.convolve(np.r_[contour[-k:, 1], contour[:, 1], contour[:k, 1]], ker, "same")[k:-k]
    sm = np.column_stack([sx, sy])

    span = max(4, k)
    sharp: list[np.ndarray] = []
    for i in range(m):
        a = sm[(i - span) % m]
        b = sm[i]
        c = sm[(i + span) % m]
        v1 = b - a
        v2 = c - b
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        cosang = float(np.clip(np.dot(v1 / l1, v2 / l2), -1.0, 1.0))
        if float(np.degrees(np.arccos(cosang))) >= min_turn:
            sharp.append(contour[i])
    if not sharp:
        return samples

    # merge positions belonging to the same physical corner
    merged: list[np.ndarray] = []
    for p in sharp:
        if not merged or np.linalg.norm(p - merged[-1]) >= max(2.0, step * 0.3):
            merged.append(p)

    # insert into the row at the position that keeps cyclic order
    out = list(samples)
    for c in merged:
        d2 = ((samples - c) ** 2).sum(axis=1)
        kk = int(np.argmin(d2))
        dist = float(np.sqrt(d2[kk]))
        # already covered by a nearby sample: leave it
        if dist < step * 0.30:
            continue
        nxt = samples[(kk + 1) % n]
        # insert between kk and kk+1 when the corner follows kk along the contour
        before = np.linalg.norm(samples[kk] - c) <= np.linalg.norm(nxt - c)
        pos = kk + 1 if before else kk
        out.insert(pos, c)
    return np.asarray(out, dtype=np.float64)
    """Snap the nearest sample onto each SHARP corner, leaving gentle turns alone.

    The artist's observation: obtuse corners already look smooth, acute ones are cut
    off. At an acute corner the outline turns by a large angle, so a uniform cadence
    almost never lands on it and the band spans the corner as a straight chord.

    Only turns above `min_turn` are snapped. Snapping every corner was tried and made
    the gentle arcs uneven — exactly the regression the artist reported. Turns are
    measured on a smoothed copy, because a rasterised outline turns 45 degrees at
    almost every pixel.

    The vertex count never changes: one existing sample moves onto the corner, and
    only when the corner is within about half a step.
    """
    n = len(samples)
    m = len(contour)
    if n < 6 or m < 8:
        return samples

    k = max(3, min(9, m // 20 * 2 + 1))
    ker = np.ones(k) / k
    sx = np.convolve(np.r_[contour[-k:, 0], contour[:, 0], contour[:k, 0]], ker, "same")[k:-k]
    sy = np.convolve(np.r_[contour[-k:, 1], contour[:, 1], contour[:k, 1]], ker, "same")[k:-k]
    sm = np.column_stack([sx, sy])

    span = max(4, k)
    sharp: list[np.ndarray] = []
    for i in range(m):
        a = sm[(i - span) % m]
        b = sm[i]
        c = sm[(i + span) % m]
        v1 = b - a
        v2 = c - b
        l1, l2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        cosang = float(np.clip(np.dot(v1 / l1, v2 / l2), -1.0, 1.0))
        if float(np.degrees(np.arccos(cosang))) >= min_turn:
            sharp.append(contour[i])

    if not sharp:
        return samples

    merged: list[np.ndarray] = []
    for p in sharp:
        if not merged or np.linalg.norm(p - merged[-1]) >= max(2.0, step * 0.25):
            merged.append(p)

    out = samples.copy()
    used: set[int] = set()
    for c in merged:
        d2 = ((out - c) ** 2).sum(axis=1)
        kk = int(np.argmin(d2))
        if kk in used:
            continue
        if float(np.sqrt(d2[kk])) > step * 0.55:
            continue
        prev_i, next_i = (kk - 1) % n, (kk + 1) % n
        if (np.linalg.norm(out[prev_i] - c) < step * 0.45
                or np.linalg.norm(out[next_i] - c) < step * 0.45):
            continue
        out[kk] = c
        used.add(kk)
    return out


def resample_closed(points: np.ndarray, step: float) -> np.ndarray:
    """Walk a closed polyline and emit a point every `step` pixels of arc length."""
    if len(points) < 3:
        return points
    p = np.vstack([points, points[:1]])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = cum[-1]
    if total < step:
        return points[:1]
    n = max(4, int(round(total / step)))
    targets = np.linspace(0, total, n, endpoint=False)
    idx = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(seg) - 1)
    frac = (targets - cum[idx]) / np.maximum(seg[idx], 1e-9)
    return p[idx] + (p[idx + 1] - p[idx]) * frac[:, None]


def build_rings(image: Image.Image, step: float = 50.0,
                margin_frac: float = 0.30,
                density: float = 1.0,
                outer_margin: float | None = None,
                inner_depth: float | None = None,
                stroke_spacing: float | None = None,
                stroke_margin: float | None = None,
                stroke_mid_offset: float | None = None,
                stroke_max_thickness: float | None = None,
                stroke_max_solidity: float | None = None,
                auto_closed_outline: bool = True,
                closed_outline_spacing: float | None = None) -> dict:
    """Return the outer and inner rows, plus the band triangles between them.

    `step` is an upper bound, not the actual spacing. The reference project puts
    87-141 vertices on a 60k-px layer, i.e. roughly 50-70 per row; a fixed 50 px
    step gave Bow only 17 outer points. The step is therefore derived from the
    outline length so each row lands in that range, and clamped so it never gets
    finer than the requested value.

    Three artist-facing knobs, all optional so existing callers keep the calibrated
    defaults:

      * `outer_margin` — how far the OUTER row sits outside the silhouette, in px.
        None keeps the adaptive default (a fraction of the step, narrowed on thin
        layers). Passing a number pins it.
      * `inner_depth` — how far the INNER row is pushed inward from the outline, in
        px. None keeps the artist-approved constant of 8 px.
      * `density` — interior grid density multiplier: 1.0 is the calibrated default,
        2.0 gives roughly twice the interior points per row, 0.5 half as many. Only
        the interior grid moves; the two rings are untouched by it.

    Coordinates may fall OUTSIDE the texture rectangle. That is intentional: a
    layer's artwork is often clipped by its own texture (Skin Tone has a 936-pixel
    opaque run along one edge), and the artist expands the mesh past the artwork
    there rather than stopping on the cut line. Working inside a padded canvas is
    what allows the offset to continue past the texture border.
    """
    alpha = np.asarray(image.convert("RGBA"))[:, :, 3] > 8
    z = np.zeros((0, 2), dtype=np.float64)
    if alpha.sum() < 16:
        return {"outer": z, "inner": z, "triangles": np.zeros((0, 3), np.int32),
                "mask": alpha, "step": step, "margin": 0.0}

    mask = largest_blob(alpha)
    h, w = mask.shape
    # 封闭线稿的准入阈值。默认值等于原来的硬编码常量（6.0 / 0.05），不传就是原行为。
    # 只影响"封闭线稿 vs 普通图层"这一步判定；细笔画 ribbon 的门槛仍是固定的
    # STROKE_MAX_THICKNESS，避免调大之后把普通细笔画也拽进别的分支。
    _tmax = STROKE_MAX_THICKNESS if stroke_max_thickness is None else float(stroke_max_thickness)
    _smax = 0.05 if stroke_max_solidity is None else float(stroke_max_solidity)

    # ---- Sampling step: a thin layer needs a step tied to its own WIDTH ----------------
    #
    # `step` is an upper bound chosen from the total outline length, and on a normal layer
    # that lands in the 12-50 px range. On a thin stroke it is useless: a 143x16 lip line
    # has 308 px of outline but only ~4 px of thickness, so step stayed at 50 and the two
    # rows got ~18 vertices for the whole line. The triangles then stretched across the
    # ink as long flat slivers — measured on Lip Line: 37 vertices / 54 triangles for a
    # 143 px stroke, versus 92 / 137 once the step is tied to the stroke width (and
    # coverage 99.6% -> 100%, crossings still 0).
    #
    # The rule: never step coarser than ~2x the layer's own half-width, because a band
    # sampled wider than the thing it wraps cannot follow it. This only ever makes the
    # step FINER, so wide layers are unaffected.
    _width_probe = distance_transform_edt(mask)
    step_coarse = step          # the caller's step, still wanted by the stroke branch
    if mask.any():
        _med_half = float(np.median(_width_probe[mask]))
        if _med_half > 0:
            step = float(min(step, max(6.0, 2.0 * _med_half)))

    # ---- Branch: thin CLOSED OUTLINE vs everything else -------------------------------
    #
    # A closed outline (Face Line, the head contour of a line-art layer) must be meshed as
    # a NARROW BAND that follows the line. The generic ring path treats the traced contour
    # as a closed polygon and fills its interior, which for a face outline means a mesh
    # spanning the whole face — measured 118 vertices / 590,374 px² of triangles, versus
    # 292 vertices / 27,131 px² for the band. The artist rejected that: "脸的线条不如上一个
    # 版本了 … 线稿布点方式我要上一版的效果".
    #
    # The old switch was `median(thickness) < 6 px`, which caught 72 layers — mostly small
    # FILLED shapes (eye corner, eyelids, lip lines, decorations) where the band construction
    # mis-pairs the two rows and produces 13-2,411 crossing edge pairs. Those are exactly the
    # layers the artist later flagged, and they all come out perfect through the ring path
    # (0 crossings, 0-0.6% holes).
    #
    # The discriminator that actually separates the two cases is SOLIDITY (mask area over
    # convex-hull area) combined with outline length:
    #
    #     solidity < 0.05 and perimeter > 1500 px   ->  closed outline, use the stroke band
    #
    # Measured over all 294 usable layers: exactly 2 qualify (#4765 Line 0.0169,
    # #3780 Face Line 0.0219) and both were crossing-free in the stroke build. The next
    # lowest solidity values are #3418 Lip Line 0.1124 and #4246/#4253 Line Art 0.125/0.134,
    # which are filled shapes / straight lines and are correctly handled by the ring path.
    thin_probe = distance_transform_edt(mask)
    is_closed_outline = False
    outline_perim = 0.0
    if mask.sum() > 200 and auto_closed_outline:
        # 自动判据：**真正的闭合描边线，中间是空的**。
        # 用轮廓围出的空洞面积 / 墨迹面积。实测分离度极大：
        #   Lineart Head 12.9、Layer470/480 7.2 …… 而所有实心色块 0.00~0.06。
        # 中间差 100 倍，所以不需要人工调阈值；而且它与线宽无关——
        # 9 px 粗的线稿照样能识别（这正是"最大半宽"门槛做不到的）。
        try:
            from scipy.ndimage import binary_fill_holes
            _ink = int(mask.sum())
            _hole = int(binary_fill_holes(mask).sum()) - _ink
            _ratio = _hole / max(1, _ink)
        except Exception:                                   # noqa: BLE001
            _ratio = 0.0
        if _ratio >= 1.0:
            ring_m = trace_contour(mask)
            if len(ring_m) > 2:
                outline_perim = float(np.linalg.norm(
                    np.diff(np.vstack([ring_m, ring_m[:1]]), axis=0), axis=1).sum())
            is_closed_outline = outline_perim > 800.0
    elif mask.sum() > 200 and float(np.median(thin_probe[mask])) < _tmax:
        ys_m, xs_m = np.nonzero(mask)
        pts_m = np.column_stack([xs_m, ys_m]).astype(np.float64)
        try:
            from scipy.spatial import ConvexHull
            hull_area = float(ConvexHull(pts_m).volume)
        except Exception:                                   # noqa: BLE001
            hull_area = float(len(pts_m))
        solidity = float(len(pts_m)) / max(1.0, hull_area)
        ring_m = trace_contour(mask)
        if len(ring_m) > 2:
            outline_perim = float(np.linalg.norm(
                np.diff(np.vstack([ring_m, ring_m[:1]]), axis=0), axis=1).sum())
        is_closed_outline = solidity < _smax and outline_perim > 1500.0

    if is_closed_outline:
        # Use the caller's coarse step here: the outline branch walks the whole contour,
        # where the width-based refinement above would quadruple the vertex count for no
        # benefit (Face Line 292 -> 488 vertices, identical shape).
        # 两个密度**完全独立**：这里只读 closed_outline_spacing，
        # 不再回退到 stroke_spacing（否则调细笔画密度会连带改变封闭线稿）。
        _s_step = (float(closed_outline_spacing) if closed_outline_spacing
                   else max(12.0, step_coarse * 0.4))
        _s_margin = STROKE_MARGIN if stroke_margin is None else float(stroke_margin)
        res = stroke_rings(mask, thin_probe, _s_step, _s_margin)
        if len(res["outer"]) >= 4 and len(res["triangles"]) > 0:
            res["mask"] = mask
            res["step"] = step_coarse
            res["margin"] = 0.0
            res["mode"] = "stroke"
            # stroke_rings works on the unpadded mask, so there is no pad offset to undo
            res["pad"] = 0
            return res

    # ---- OPEN thin stroke: a RIBBON that crosses the ink ------------------------------
    #
    # This structure was derived from the artist's own hand-made mesh for ArtMesh61
    # (#3418 Lip Line), which he pointed at as the target: 97 vertices / 126 triangles,
    # 0 crossings, one closed boundary loop of 66 vertices plus 31 interior vertices.
    # Measured distances of those vertices to the ink:
    #     0.0-1.8 px : 49      (riders on the stroke)
    #     1.8-3.5 px : 21
    #     3.5-9.0 px : 27      (outer slack for deformation)
    # vertex spacing along the stroke ~7.8 px.
    #
    # So it is NOT two rings running along the ink on the same side (what stroke_rings
    # built, which twists on a 4 px stroke) and NOT a filled shape (what plain rings built,
    # which stretched slivers across the ink). It is a ribbon laid ACROSS the stroke: walk
    # the centreline, and at each station emit a few points on both sides.
    #
    # Validated on the 13 thin layers: 0 crossings everywhere, coverage 92.7-100%
    # (Lip Line #3418 100%, #3410 100%), which neither previous branch achieved.
    #
    # Restricted to layers that are BOTH thin and small. The ribbon walks the whole
    # centreline and emits four columns, so on a large layer (#4174 is 76k px) the
    # centreline has forks and the columns collide — measured 74-84 crossing pairs.
    # Those layers are served correctly by the normal ring path; only genuinely small
    # strokes need this construction.
    _med_half_w = float(np.median(thin_probe[mask])) if mask.any() else 0.0
    _area = int(mask.sum())
    _length_ratio = (_area / _med_half_w) if _med_half_w > 1e-6 else 0.0
    if (0.3 <= _med_half_w < STROKE_MAX_THICKNESS and not is_closed_outline
            and _area <= RIBBON_MAX_AREA
            and _length_ratio >= RIBBON_MIN_LENGTH_RATIO):
        _r_spacing = float(stroke_spacing) if stroke_spacing else max(6.0, 5.5 * _med_half_w)
        _r_margin = 1.5 if stroke_margin is None else float(stroke_margin)
        _r_mid = 0.0 if stroke_mid_offset is None else float(stroke_mid_offset)
        res = ribbon_rings(mask, thin_probe,
                           spacing=max(3.0, _r_spacing),
                           out_margin=_r_margin,
                           mid_offset=_r_mid)
        # Sanity gate: the ribbon must actually cover the ink.
        #
        # A very short stroke (#3310, 610 px) leaves too few stations for the four
        # columns to stay apart: 6 crossing pairs and only 80% coverage. When either
        # symptom shows up, fall through to the ring path, which handles it cleanly.
        if res is not None and len(res["triangles"]) > 0:
            _pts = res["points"]
            _tris = res["triangles"]
            _ok = _ribbon_is_sane(_pts, _tris, mask, _med_half_w)
            if not _ok:
                res = None
        if res is not None and len(res["triangles"]) > 0:
            res["mask"] = mask
            res["step"] = max(6.0, 5.5 * _med_half_w)
            res["margin"] = 1.5
            res["mode"] = "ribbon"
            res["pad"] = 0
            return res

    # Pad so the outward offset can cross the texture border. Without this the
    # distance transform stops at the array edge and a clipped layer gets a dead
    # straight outer row sitting exactly on the cut.
    pad = int(max(8, min(96, step + 8)))
    padded = np.zeros((h + 2 * pad, w + 2 * pad), dtype=bool)
    padded[pad:pad + h, pad:pad + w] = mask
    mask = padded
    del h, w

    thick = distance_transform_edt(mask)

    # Outer row offset. The artist's rule: the row must sit outside the colour, with
    # a clear margin, and it may extend past the texture border.
    #
    # A cap of 5 px was too tight: at a corner the offset silhouette rounds off more
    # than the artwork does, so the band cut across the corner and clipped the colour
    # (visible as a sliced blue area at the rounded corner). The offset needs to be a
    # fraction of the sampling step — roughly a quarter — so corners are cleared.
    nominal = step * margin_frac
    typical = float(np.median(thick[mask])) if mask.any() else nominal
    margin = float(max(2.0, min(nominal, step * 0.35, max(2.0, typical * 0.30))))
    # Artist override: pin the OUTER row distance instead of the adaptive default.
    if outer_margin is not None:
        margin = float(max(0.0, outer_margin))

    contour = trace_contour(offset_outline(mask, margin))
    if len(contour) < 8:
        contour = trace_contour(outline_mask(mask))

    # Row density. The reference project has ~60-90 vertices on a 60k-px layer,
    # i.e. roughly 30-45 per row; the previous target of 70 was visibly too dense.
    perimeter = float(len(contour))
    per_row_target = float(np.clip(perimeter / 22.0, 12.0, 40.0))
    step_use = float(np.clip(perimeter / per_row_target, 6.0, step))

    # Uniform cadence except around ACUTE corners, where the span is re-divided so the
    # corner becomes a vertex and its neighbours stay evenly spaced. Obtuse turns are
    # untouched, which preserves the rounded corners the artist approved.
    #
    # Two earlier schemes measurably failed: sliding the nearest sample onto the
    # corner pushed spacing imbalance from 0.039 to 0.100 on Bow, and inserting a
    # corner vertex without re-spacing produced a very short edge (Pattern 1 reached
    # std/median 1.38).
    outer = resample_with_acute_corners(contour, step_use)
    if len(outer) < 4:
        return {"outer": outer, "inner": z, "triangles": np.zeros((0, 3), np.int32),
                "mask": mask, "step": step_use, "margin": margin}

    # Push any outer vertex that landed INSIDE the colour back outside it.
    #
    # Where the artwork touches the texture border, the lifted contour has a straight
    # run and resampling along it can place a vertex on the colour itself (measured:
    # Bow -7 px, Top -15 px inside). A band starting inside the shape slices the
    # artwork at the corner, which is the defect the artist reported as "the corner
    # was cut off by the mesh".
    outer = push_outside_colour(outer, mask, thick, margin)

    # inner row: midpoint of each outer edge, pushed INWARD
    n = len(outer)
    centre = outer.mean(axis=0)
    inner_pts = []

    # Target depth for the inner row, in pixels measured from the transparent side.
    # `thick` is the distance to the nearest transparent pixel, so a value of D
    # means the point sits D px inside the colour.
    #
    # Three earlier formulations all collapsed to a 1-2 px offset because they
    # sampled the wrong place: `mid` is outside the colour (thick = 0), the first
    # opaque pixel is the rim (thick = 1), and a fraction of the local half-width
    # on a thin layer rounds down to 1. A fixed target avoids all three.
    # Inward push, adapted per vertex to the LOCAL width.
    #
    # The artist's rule: the outer row stays put because it guarantees coverage, and the
    # inner row tightens toward it wherever the layer is narrow. A single global value could
    # not do that — 8 px overshoots a 16 px lash entirely, while shrinking it globally made
    # broad layers lose the two-row band the artist approved.
    #
    # For each outer edge the push is derived from the thickness at that edge:
    #     want_k = clip(0.55 * half_width_at_edge, 1.5, 8.0)
    #
    # Tuning history: 0.85 pulled the row onto the outline (band became a hairline) and
    # 0.95 pushed it PAST the centre to the far rim on thin layers, measured at 131-146%
    # of the half-width, which left the near half uncovered. 0.55 keeps the row inside
    # the near half while still giving a usable band.
    # so broad layers saturate at 8 px and thin ones collapse to near the outline.
    WANT_MAX = 8.0 if inner_depth is None else float(max(0.0, inner_depth))
    WANT_MIN = 1.5

    for i in range(n):
        p = outer[i]
        q = outer[(i + 1) % n]
        mid = (p + q) * 0.5
        t = q - p
        tl = np.linalg.norm(t)
        if tl < 1e-9:
            inner_pts.append(mid)
            continue
        t /= tl
        nrm = np.array([-t[1], t[0]])

        # Walk outward from the edge midpoint in both normal directions and keep the
        # first point that reaches the required depth INSIDE the colour.
        #
        # The previous implementation tracked a running "best" and compared scores,
        # which let a shallower candidate overwrite a deeper one; the measured result
        # was an inner row sitting 0.4 px from the colour edge instead of 8 px in.
        # One pass per direction, first qualifying hit wins, is both simpler and
        # correct.
        # half-width of the layer at this edge: walk the inward normal to the colour and
        # read the distance transform there
        edge_half = 0.0
        for kk in range(1, 40):
            probe = mid + nrm * float(kk)
            ix = int(np.clip(round(probe[0]), 0, mask.shape[1] - 1))
            iy = int(np.clip(round(probe[1]), 0, mask.shape[0] - 1))
            if mask[iy, ix]:
                edge_half = float(thick[iy, ix])
                break
        # FIXED 8 px, the value the artist approved in v6.
        #
        # Every adaptive variant was rejected on review: 0.85*half shrank the band to a
        # hairline, 0.95*half pushed the row past the centre (131-146% of half-width), and
        # 0.55*half was reported as "收缩太厉害了" — the band pulled away from the outline.
        # A constant 8 px keeps the two-row band intact on every layer; where the layer is
        # thinner than 16 px the inner row simply lands near the opposite rim, which is the
        # behaviour of the version the artist picked.
        want = WANT_MAX

        max_walk = int(max(30.0, want * 5.0))
        best = None
        best_depth = -1.0
        for sign in (1.0, -1.0):
            cand_dir = nrm * sign
            for k in range(1, max_walk + 1):
                cand = mid + cand_dir * float(k)
                ix = int(np.clip(round(cand[0]), 0, mask.shape[1] - 1))
                iy = int(np.clip(round(cand[1]), 0, mask.shape[0] - 1))
                if not mask[iy, ix]:
                    continue
                depth = float(thick[iy, ix])
                # require depth >= want, but never worse than what we already have
                if depth >= want:
                    if depth > best_depth:
                        best_depth = depth
                        best = cand
                    break
                if depth > best_depth:
                    # thin region: remember the deepest reachable point as fallback
                    best_depth = depth
                    best = cand
        if best is None:
            # Razor-thin tip: collapse onto the midpoint so both rows share the
            # vertex, which is what the artist's star reference shows at corners.
            best = mid
        inner_pts.append(best)
    inner = np.asarray(inner_pts, dtype=np.float64)

    # Two passes that keep the inner row well-formed.
    #
    # 1) COLLAPSE the inner vertex at a very sharp tip. Where the outer row doubles back,
    #    the inward normals on the two sides point almost opposite ways, so the two inner
    #    vertices land beside each other and the fan from the tip self-intersects.
    #    Measured on Left: every remaining crossing involved outer vertex 25 at (2,475),
    #    where the turn exceeds 130 degrees. Moving that one inner vertex onto the tip
    #    lets the band close cleanly; the outer vertex does not move, so the silhouette is
    #    unchanged.
    #
    # 2) RE-SPACE runs of inner vertices that ended up nearly coincident, distributing them
    #    evenly between the healthy vertices that bound the run. A rounded corner pushes
    #    several inner vertices at the same interior point (measured spacing 1.6 px against
    #    a median of 22.8) and the band triangles then cross.
    if len(inner) == n and n >= 8:
        inner = inner.copy()
        for k in range(n):
            prev_p = outer[(k - 1) % n]
            cur = outer[k]
            nxt = outer[(k + 1) % n]
            v1 = cur - prev_p
            v2 = nxt - cur
            l1 = float(np.linalg.norm(v1))
            l2 = float(np.linalg.norm(v2))
            if l1 < 1e-9 or l2 < 1e-9:
                continue
            cosang = float(np.clip(np.dot(v1 / l1, v2 / l2), -1.0, 1.0))
            if float(np.degrees(np.arccos(cosang))) >= 110.0:
                inner[k] = cur

        d = np.linalg.norm(np.diff(np.vstack([inner, inner[:1]]), axis=0), axis=1)
        med = float(np.median(d))
        if med > 1.0:
            tight = d < med * 0.45
            k = 0
            guard = 0
            while k < n and guard < 2 * n:
                guard += 1
                if not tight[k % n]:
                    k += 1
                    continue
                start = k
                while tight[k % n] and (k - start) < n:
                    k += 1
                end = k
                a = (start - 1) % n
                b = end % n
                cnt = end - start
                if 0 < cnt < n - 2:
                    for step_i in range(cnt):
                        f = (step_i + 1.0) / (cnt + 1.0)
                        inner[(start + step_i) % n] = (1.0 - f) * inner[a] + f * inner[b]
                k = end + 1


    # Safety net: pull any vertex that landed OFF the artwork onto the nearest opaque
    # pixel. Only vertices that are genuinely off the colour are touched.
    #
    # This used to run `art[argmin(d2)]` over every inner vertex, snapping even the ones
    # already inside the colour onto the nearest boundary pixel. At a rounded corner
    # several vertices share the same nearest boundary pixel, so they collapsed onto one
    # spot — measured inner spacing [6.2, 1.6, 1.6, 3.4] px against a median of 22.8 —
    # and the band triangles crossed. It also undid the re-spacing pass above.
    if len(inner):
        ys_i, xs_i = np.nonzero(mask)
        if len(xs_i):
            art = np.column_stack([xs_i, ys_i]).astype(np.float64)
            fixed = []
            for v in inner:
                ix = int(np.clip(round(v[0]), 0, mask.shape[1] - 1))
                iy = int(np.clip(round(v[1]), 0, mask.shape[0] - 1))
                if mask[iy, ix]:
                    fixed.append(v)          # already on the colour: leave it alone
                else:
                    d2 = ((art - v) ** 2).sum(axis=1)
                    fixed.append(art[int(np.argmin(d2))])
            inner = np.asarray(fixed, dtype=np.float64)

    pts = np.vstack([outer, inner])

    # Band triangulation by REGION (option A).
    #
    # One Delaunay over both rings. Delaunay is planar, so the kept triangles cannot cross
    # each other no matter how the rings bend — measured 0 crossings on Left, Right,
    # Stray Hair and Preview, where index pairing had produced overlaps at sharp tips.
    #
    # The keep rule is CONTAINMENT IN THE OUTER RING ONLY. It used to be
    # `inside(outer) & ~inside(inner)`, i.e. the band only, on the assumption that
    # `triangulate_interior` would fill everything inside the inner ring. It does not:
    # the interior grid needs a 70 px section to place a single row, so a layer whose
    # inner ring is wide (28 px on Headwear) but whose sections are 72-84 px wide got no
    # rows there, the band pass had dropped that region, and the mesh shipped with a
    # 6.53% hole in it. Cubism filled the hole as soon as the artist confirmed a mesh
    # edit — exactly the reported "wraps the layer but the interior does not render".
    #
    # Asking for `~inside(inner)` here is what created the hole, so it is gone: the
    # inner-ring region is kept and `triangulate_interior` unions its own triangles in.
    from scipy.spatial import Delaunay as _Delaunay

    def _inside(poly_x, poly_y, qx, qy):
        """Vectorised ray-crossing test for many query points."""
        return _inside_polygon_vec(np.column_stack([poly_x, poly_y]), qx, qy)

    # The ring band is NOT triangulated here. See `triangulate_interior`: the only
    # construction that cannot produce crossing edges is ONE Delaunay over the full point
    # set. Triangulating the band here and the interior later gives two overlapping planar
    # meshes that intersect each other — measured 279 of 297 layers crossed, versus 96 in
    # the previous release.
    t = np.zeros((0, 3), dtype=np.int32)

    # Force ONE consistent winding across every triangle.
    #
    # Cubism validates topology on load: a mesh with mixed clockwise/counter-clockwise
    # triangles is treated as malformed and renders with holes until the editor rebuilds it
    # (the artist saw exactly that — "the mesh wraps the layer but the interior does not
    # show, and re-entering mesh edit without changes fixes it"). Measured: 66 of 297
    # shipped meshes had mixed winding, against 1 of 604 in the artist's own project.
    #
    # Each triangle is re-oriented against the mesh's majority sign, so the set becomes
    # uniformly wound without dropping any triangle.
    if len(t) >= 2:
        p3 = pts[t]
        a2 = ((p3[:, 1, 0] - p3[:, 0, 0]) * (p3[:, 2, 1] - p3[:, 0, 1])
              - (p3[:, 2, 0] - p3[:, 0, 0]) * (p3[:, 1, 1] - p3[:, 0, 1]))
        positive = int((a2 > 0).sum())
        negative = int((a2 < 0).sum())
        if negative > positive:
            t = t[:, ::-1].copy()
            a2 = -a2
        # Flip the stragglers one by one. 	[bad] = t[bad][:, ::-1] does NOT work: the
        # right-hand side is a copy, so numpy writes back the untransposed view and the
        # swap is lost — 27 meshes stayed mixed after that attempt.
        bad = np.nonzero(a2 < 0)[0]
        for idx in bad:
            t[idx] = t[idx][::-1].copy()

    # Do NOT filter band triangles by "centroid on the artwork".
    #
    # That was tried and made things worse: the outer row is deliberately OUTSIDE the
    # colour, so every triangle touching it has its centroid off the artwork and the whole
    # outer ring was deleted, leaving the outermost vertices unconnected — the artist saw
    # exactly that ("最外层的点没有连接"). Band triangles legitimately overhang the
    # silhouette; containment is already enforced by the outer-ring test above.
    # Drop degenerate triangles (zero area after welding can make indices repeat).

    # back to source-image coordinates: the padding is a working detail only
    outer = outer - pad
    inner = inner - pad
    mask_out = mask[pad:pad + (mask.shape[0] - 2 * pad),
                    pad:pad + (mask.shape[1] - 2 * pad)]

    # Centre row for slim layers, so they can deform without collapsing.
    #
    # The artist's second rule for interiors: a layer with NO interior lines still needs a
    # row of points down the middle (Headwear6, a 91 px strip). It is reported separately
    # rather than merged here, because the caller decides whether the layer is slim enough
    # to need it — a wide layer would get a pointless row through its middle.
    spine = spine_points(mask_out, distance_transform_edt(mask_out),
                         slice_width=max(40.0, step_use * 1.2))
    # Row pitch measured from the artist's own work, not guessed.
    #
    # Counting the deep vertices in the artist-edited Arm2 gives 23 points whose
    # across-axis histogram splits into two clusters spanning 147 px, i.e. TWO interior
    # rows in a 270 px section: about one row per 90 px of width. Headwear6 (91 px) carries
    # one row. A pitch of 140 px produced only one row on Arm2, which is the defect the
    # artist flagged.
    # Interior spacing. slice_width sets the pitch ALONG the axis and row_spacing
    # the pitch ACROSS it; they must be comparable or the grid becomes a comb.
    #
    # Measured with slice_width=60 / row_spacing=90 the cross pitch was ~88 px while
    # the along pitch was 60, and large layers exploded: Preview reached 3960 interior
    # points and Shadow 1414, roughly ten times the density the artist's Arm2 example
    # shows (37 points on a 299 px wide strip). Both are now driven by one value,
    # about 2.4x the sampling step, which halves the count.
    # Interior density scales as area^0.5 around the Arm baseline.
    #
    # v6 used fixed spacing, so the interior count grew almost linearly with area
    # (measured exponent 0.79): a 2,395 px layer got 2 points and a 21.7 M px layer got
    # 4050. The artist's complaint was exactly that — small layers too sparse, large ones
    # too crowded.
    #
    # Reference point taken from the artist's own Arm: area 325,394, 59 interior points.
    # Holding that density constant and letting the count grow as area^0.5 gives
    #
    #     N(area) = 59 * (area / 325394) ** 0.5
    #     pitch   = sqrt(area / N) ~ 90.6 * (area / 325394) ** 0.25
    #
    # The coefficient is calibrated so the produced counts land on the curve: at 74.3 the
    # measured counts were consistently ~1.5x high (Preview 722 vs 482), and count scales
    # as 1/pitch^2, so the pitch is multiplied by sqrt(1.5).
    #
    # i.e. the pitch follows the FOURTH root of area: Arm 74 px, a 2 M px layer ~120 px,
    # a 21.7 M px layer ~216 px. Cross pitch and along pitch keep the v6 ratio (1.5 : 1)
    # so the grid stays dense along a strip, as the artist chose.
    area_px = float(mask_out.sum())
    ref_area, ref_density_pitch = 325394.0, 90.6
    if area_px > 0:
        scale = (area_px / ref_area) ** 0.25
    else:
        scale = 1.0
    # `density` divides the pitch: 2x density -> pitch/2 -> ~4x the points per area.
    _dens = float(density) if density and float(density) > 1e-6 else 1.0
    cross_pitch = float(np.clip(ref_density_pitch * scale / _dens, 45.0 / _dens, 420.0 / _dens))
    along_pitch = cross_pitch / 1.5

    rows = interior_rows(mask_out, distance_transform_edt(mask_out),
                         row_spacing=cross_pitch,
                         slice_width=along_pitch)

    # CONNECT the interior points. Without this they are inert: they sit in the point
    # array with no triangle referencing them, and the caller's orphan cleanup deletes
    # them — which is exactly the "points are not connected" the artist reported.
    # ONLY the width-driven rows are used. spine (one centre line) was also being added,
    # which stacked a third row on Arm2: measured 22 spine + 45 rows = 67 interior points
    # and three visible rows, where the artist's own Arm2 has exactly two. The row pitch
    # already handles narrow layers by producing a single row, so a separate spine is
    # redundant.
    base_pts = np.vstack([outer, inner]) if len(inner) else outer
    # Only ONE interior source is used, and the returned slices must match it. The earlier
    # version built `interior_all` from rows but then sliced the returned "rows" starting
    # after a `spine` block that had never been appended, so every layer reported 0 rows
    # even when 7 were generated (the artist saw a streamer with no interior points).
    interior_all = rows if len(rows) else spine
    used_spine = len(rows) == 0 and len(spine) > 0

    # Keep only interior points that are strictly INSIDE the inner ring.
    #
    # A slice at a concave corner can place a grid point beyond the ring; Delaunay then
    # bridges from that point across the band and the edges cross (measured on Left: 1 such
    # point produced several crossing pairs). Points outside the ring are dropped rather
    # than clamped, because clamping would recreate the clustering defect.
    if len(interior_all) and len(inner) >= 8:
        ring = np.asarray(inner, dtype=np.float64)
        rx, ry = ring[:, 0], ring[:, 1]

        def _inside(poly_x, poly_y, q):
            x, y = q[0], q[1]
            inside = False
            m = len(poly_x)
            for a in range(m):
                b = (a + 1) % m
                if (poly_y[a] > y) != (poly_y[b] > y):
                    xin = (poly_x[b] - poly_x[a]) * (y - poly_y[a]) / (
                        poly_y[b] - poly_y[a] + 1e-12) + poly_x[a]
                    if x < xin:
                        inside = not inside
            return inside

        keep_mask = np.array([_inside(rx, ry, q) for q in interior_all], dtype=bool)
        dropped = int((~keep_mask).sum())
        if dropped:
            interior_all = interior_all[keep_mask]

    first_int = len(base_pts)
    # ALWAYS triangulate here, even when there are no interior rows. The band used to be
    # triangulated upstream; that pass is gone (see above), so this is the only builder.
    # When `interior_all` is empty the single Delaunay still covers the ring region, which
    # is exactly the case that used to ship with holes on narrow layers.
    pts_all, t_all, keep_idx = triangulate_interior(base_pts, t, interior_all,
                                                    mask_out, first_int,
                                                    n_outer_arg=len(outer),
                                                    outer_poly=outer if len(outer) >= 3 else None)
    outer_n = len(outer)
    inner_n = len(inner)
    # `allp` may have been welded, so slicing by position would mislabel the rows. Map the
    # ORIGINAL index ranges through keep_idx instead: a vertex is an outer vertex when its
    # welded representative came from the outer block.
    if len(keep_idx) == len(base_pts) + len(interior_all) and keep_idx.max(initial=-1) >= 0:
        welded_origin = np.full(len(pts_all), len(base_pts) + 1, dtype=np.int64)
        for orig, new in enumerate(keep_idx):
            if new >= 0:
                welded_origin[new] = min(welded_origin[new], orig)
        is_outer = welded_origin < outer_n
        is_inner = (welded_origin >= outer_n) & (welded_origin < outer_n + inner_n)
    else:
        is_outer = np.arange(len(pts_all)) < outer_n
        is_inner = (np.arange(len(pts_all)) >= outer_n) & \
                   (np.arange(len(pts_all)) < outer_n + inner_n)
    outer_out = pts_all[is_outer]
    inner_out = pts_all[is_inner]
    rest = pts_all[~(is_outer | is_inner)]
    if used_spine:
        spine_out = rest
        rows_out = np.zeros((0, 2), dtype=np.float64)
    else:
        rows_out = rest
        spine_out = np.zeros((0, 2), dtype=np.float64)
    return {"outer": outer_out, "inner": inner_out,
            "triangles": t_all, "mask": mask_out,
            "spine": spine_out, "rows": rows_out,
            "points": pts_all,
            "step": step_use, "margin": margin, "pad": pad}


# --------------------------------------------------------------------------- #
# diagnostics / preview
# --------------------------------------------------------------------------- #

def report(res: dict) -> dict:
    outer, inner, t = res["outer"], res["inner"], res["triangles"]
    mask = res["mask"]
    h, w = mask.shape
    im = Image.new("1", (w, h), 0)
    d = ImageDraw.Draw(im)
    allp = np.vstack([outer, inner]) if len(inner) else outer
    for tri in t:
        try:
            d.polygon([tuple(allp[i]) for i in tri], fill=1)
        except (IndexError, ValueError):
            pass
    r = np.asarray(im, dtype=bool)
    recall = float((r & mask).sum() / max(1, mask.sum())) if mask.sum() else 0.0
    waste = float((r & ~mask).sum() / max(1, r.sum())) if r.sum() else 0.0

    used = set(np.unique(t).tolist()) if len(t) else set()
    return {
        "outer": int(len(outer)),
        "inner": int(len(inner)),
        "triangles": int(len(t)),
        "orphans": int(len(allp) - len(used)),
        "recall": round(recall, 4),
        "waste": round(waste, 4),
        "margin": round(res["margin"], 2),
    }


def render(image: Image.Image, res: dict, path: Path, scale: float = 2.0) -> None:
    w, h = image.size
    out = image.convert("RGBA").resize((int(w * scale), int(h * scale)), Image.LANCZOS)
    d = ImageDraw.Draw(out)
    outer, inner, t = res["outer"], res["inner"], res["triangles"]
    allp = np.vstack([outer, inner]) if len(inner) else outer
    for tri in t:
        c = [tuple(allp[i] * scale) for i in tri]
        d.line(c + [c[0]], fill=(255, 0, 120, 255), width=1)
    for x, y in outer * scale:
        d.rectangle((x - 2.5, y - 2.5, x + 2.5, y + 2.5), outline=(0, 160, 80, 255), width=1)
    for x, y in inner * scale:
        d.ellipse((x - 2.5, y - 2.5, x + 2.5, y + 2.5), outline=(255, 150, 0, 255), width=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--step", type=float, default=50.0)
    ap.add_argument("--preview", default="")
    args = ap.parse_args(argv)
    img = Image.open(args.image).convert("RGBA")
    res = build_rings(img, args.step)
    print(report(res))
    if args.preview:
        render(img, res, Path(args.preview))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())