"""Detect previously visible artwork left outside a generated mesh."""

import numpy as np


def covered_pixels(points: np.ndarray, faces: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Rasterize triangle coverage at texture pixel centers, with either winding."""
    region = np.zeros(shape, dtype=bool)
    for a, b, c in np.asarray(points, dtype=np.float64)[faces]:
        ab, ac = b - a, c - a
        area = ab[0] * ac[1] - ab[1] * ac[0]
        if abs(area) <= 1e-9:
            continue
        tri = np.stack((a, b, c))
        x0, y0 = np.maximum(0, np.ceil(tri.min(axis=0) - .5).astype(int))
        x1, y1 = np.minimum(shape[::-1], np.floor(tri.max(axis=0) + .5).astype(int))
        if x0 >= x1 or y0 >= y1:
            continue
        patch = region[y0:y1, x0:x1]
        if patch.all():
            continue
        y, x = np.ogrid[y0:y1, x0:x1]
        winding = 1 if area > 0 else -1
        inside = np.ones(patch.shape, dtype=bool)
        for start, end in ((a, b), (b, c), (c, a)):
            u, v = end - start
            inside &= winding * (u * (y + .5 - start[1]) - v * (x + .5 - start[0])) >= -1e-7
        patch |= inside
    return region


def clips_artwork(alpha: np.ndarray, old_points: np.ndarray, old_faces: np.ndarray,
                  new_points: np.ndarray, new_faces: np.ndarray) -> bool:
    missing = (alpha > 0) & ~covered_pixels(new_points, new_faces, alpha.shape)
    return bool(missing.any() and np.any(missing & covered_pixels(old_points, old_faces, alpha.shape)))
