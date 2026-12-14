"""NP5 C-alpha image formation and shared-view projection banks."""

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from ..progress import progress
from ..filters import make_super_gaussian_window, normalize_target


def _rasterize(camera_xyz: NDArray, pixel_a: float) -> NDArray[np.float32]:
    """Accumulate bilinear C-alpha weights, dropping only out-of-frame neighbors."""
    if camera_xyz.ndim != 2 or camera_xyz.shape[1] != 3 or not len(camera_xyz):
        raise ValueError("Expected a non-empty (N, 3) coordinate array.")
    if not np.isfinite(camera_xyz).all():
        raise ValueError("Coordinates must be finite.")
    if not np.isfinite(pixel_a) or pixel_a <= 0:
        raise ValueError("pixel_a must be positive and finite.")

    pixels = camera_xyz[:, :2] / pixel_a + 31.5
    base = np.floor(pixels).astype(int)
    fx, fy = (pixels - base).T
    image = np.zeros((64, 64), dtype=np.float32)
    for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
        xx, yy = (base + [dx, dy]).T
        inside = (xx >= 0) & (xx < 64) & (yy >= 0) & (yy < 64)
        weight = (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
        np.add.at(image, (yy[inside], xx[inside]), weight[inside])
    return image


def project(
    camera_xyz: NDArray,
    pixel_a: float,
    *,
    blur_sigma: float = 1.0,
    sigma_small: float = 1.2,
    sigma_large: float = 8.0,
    window_radius: float = 25.0,
    epsilon: float = 1e-12,
) -> NDArray[np.float64]:
    """Project camera coordinates (angstroms) to a normalized 64 x 64 image.

    pixel_a is angstroms per pixel. Gaussian scales and window radius are in
    pixels. A projection without spatial contrast cannot be normalized.
    """
    if not 0 <= blur_sigma < np.inf or not 0 < sigma_small < sigma_large < np.inf:
        raise ValueError("Expected finite blur_sigma >= 0 and 0 < sigma_small < sigma_large.")
    image = _rasterize(camera_xyz, pixel_a)
    blurred = gaussian_filter(image, blur_sigma, mode="reflect")
    # Notebook 02 keeps both Gaussian passes and their difference in float32.
    # The experimental DoG helper casts to float64 before filtering.
    near = gaussian_filter(blurred, sigma_small, mode="reflect")
    far = gaussian_filter(blurred, sigma_large, mode="reflect")
    window = make_super_gaussian_window(64, window_radius)
    return normalize_target((near - far) * window, epsilon)


def reproject(
    model: NDArray,
    rotation: NDArray,
    shift_xy_px: NDArray,
    pixel_a: float,
    **projection_options: float,
) -> NDArray[np.float64]:
    """Rotate row-vector coordinates, then translate camera x/y in pixel units."""
    rotation = np.asarray(rotation)
    shift = np.asarray(shift_xy_px)
    if rotation.shape != (3, 3) or shift.shape != (2,):
        raise ValueError("Expected a (3, 3) rotation and a (2,) pixel shift.")
    camera = np.asarray(model) @ rotation.T
    if camera.ndim != 2:
        raise ValueError("Expected an (N, 3) model.")
    if camera.dtype.kind != "f":
        camera = camera.astype(np.float64)
    camera[:, :2] += shift * pixel_a
    return project(camera, pixel_a, **projection_options)


def make_views(n_views: int = 384, seed: int = 43) -> NDArray[np.float64]:
    """Generate one ordered set of camera rotations shared by every template."""
    if isinstance(n_views, bool) or not isinstance(n_views, (int, np.integer)) or n_views < 1:
        raise ValueError("n_views must be a positive integer.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32).")
    # Keep the legacy random_state sequence used in Notebook 02.
    return Rotation.random(int(n_views), random_state=int(seed)).as_matrix()


def make_bank(
    models: NDArray,
    views: NDArray,
    pixel_a: float,
    **projection_options: float,
) -> NDArray[np.float32]:
    """Project each template onto the same views in (model, view, y*64+x) order."""
    if models.ndim != 3 or models.shape[-1] != 3 or not models.size:
        raise ValueError("Expected non-empty models of shape (M, N, 3).")
    if views.ndim != 3 or views.shape[1:] != (3, 3) or not len(views):
        raise ValueError("Expected non-empty views of shape (V, 3, 3).")
    if not (
        np.isfinite(views).all()
        and np.allclose(views @ views.transpose(0, 2, 1), np.eye(3), rtol=0, atol=1e-5)
        and np.allclose(np.linalg.det(views), 1, rtol=0, atol=1e-5)
    ):
        raise ValueError("Views must be orthogonal rotations with determinant +1.")

    bank = np.empty((len(models), len(views), 64 * 64), dtype=np.float32)
    for k, model in enumerate(progress(models, "Projection bank")):
        for j, rotation in enumerate(views):
            bank[k, j] = project(model @ rotation.T, pixel_a, **projection_options).ravel()
    return bank
