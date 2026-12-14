"""Shared image filters for experimental crops and simulated projections."""

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter


def make_super_gaussian_window(size: int, radius: float) -> NDArray[np.float64]:
    """Return a square fourth-order window centered on the pixel grid."""
    if size <= 0 or not np.isfinite(radius) or radius <= 0:
        raise ValueError("Window size and radius must be positive and finite.")
    y, x = np.mgrid[:size, :size]
    center = (size - 1) / 2
    distance_sq = (x - center) ** 2 + (y - center) ** 2
    return np.exp(-(distance_sq ** 2) / (2 * radius ** 4))


def apply_dog_filter(
    image: NDArray,
    sigma_small: float,
    sigma_large: float,
    window: NDArray,
) -> NDArray[np.float64]:
    """Apply a windowed difference of Gaussians to a 2D image of chosen polarity.

    The caller sets the image polarity. Both Gaussian scales are in pixels.
    """
    if image.ndim != 2 or image.shape != window.shape:
        raise ValueError("Image and window must have matching 2D shapes.")
    if not 0 < sigma_small < sigma_large < np.inf:
        raise ValueError("Expected finite scales with 0 < sigma_small < sigma_large.")
    pixels = np.asarray(image, dtype=np.float64)
    near = gaussian_filter(pixels, sigma_small, mode="reflect")
    far = gaussian_filter(pixels, sigma_large, mode="reflect")
    return (near - far) * window


def normalize_target(image: NDArray, epsilon: float = 1e-12) -> NDArray[np.float64]:
    """Subtract the image mean and divide by its L2 norm plus epsilon.

    Leave the input unchanged and reject zero-norm or non-finite results.
    """
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Epsilon must be finite and non-negative.")
    pixels = np.asarray(image, dtype=np.float64)
    centered = pixels - pixels.mean()
    norm = np.linalg.norm(centered)
    if norm == 0 or not np.isfinite(norm):
        raise ValueError("Centered image must have a finite, non-zero L2 norm.")
    return centered / (norm + epsilon)
