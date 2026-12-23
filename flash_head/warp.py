"""Face-centered, invertible resampling on the original portrait canvas."""

import math
import operator

import numpy as np


def _axis(size, start, end, scale):
    if size < 2 or not 0 <= start < end <= size:
        raise ValueError("Expected a positive face extent inside the image")
    grid = np.arange(size, dtype=np.float64)
    if scale == 1:
        return grid, grid

    length = size - 1
    center = (start + end) / 2
    sigma = 0.65 * (end - start)
    erf = np.vectorize(math.erf, otypes=[np.float64])
    radius = math.sqrt(2) * sigma
    offset = math.erf(-center / radius)

    def integral(t):
        return sigma * math.sqrt(math.pi / 2) * (erf((t - center) / radius) - offset)

    # Normalize the integral of 1 + gain * Gaussian to keep both endpoints
    # fixed. Solve for the gain that gives the requested slope at the center.
    mass = integral(length)
    if scale * mass >= length:
        raise ValueError("Face too large for this scale, reduce scale towards 1")
    gain = length * (scale - 1) / (length - scale * mass)
    norm = length + gain * mass

    def forward(t):
        return length * (t + gain * integral(t)) / norm

    # Monotonicity guarantees a unique inverse even for off-center faces.
    lo = np.zeros_like(grid)
    hi = np.full_like(grid, length)
    for _ in range(48):
        mid = (lo + hi) / 2
        below = forward(mid) < grid
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    inverse = (lo + hi) / 2
    inverse[[0, -1]] = [0, length]
    return inverse, forward(grid)


def build_maps(width, height, bbox, scale=1.25):
    """Return four float32 OpenCV maps for a face box in canvas xyxy pixels.

    Use the first pair with INTER_CUBIC on the input image and the second
    with INTER_LINEAR on generated frames, both with BORDER_REPLICATE.
    Scale is the local magnification at the face center, with 1 for identity.
    """
    x0, y0, x1, y1 = map(float, bbox)
    scale = float(scale)
    if not math.isfinite(scale) or scale < 1:
        raise ValueError("Scale must be finite and at least 1")
    wx, rx = _axis(operator.index(width), x0, x1, scale)
    wy, ry = _axis(operator.index(height), y0, y1, scale)
    return tuple(arr.astype(np.float32) for arr in
                 (*np.meshgrid(wx, wy), *np.meshgrid(rx, ry)))
