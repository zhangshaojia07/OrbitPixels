import numpy as np

from project.catalog import load_catalog, mosaic_buckets
from project.dither import dither_mosaic


def test_dither_bounds_and_average_color():
    cat = load_catalog()
    H, W = 32, 32
    b = mosaic_buckets(H, W)
    star_rgb = cat.bucket_colors()[b]

    # Uniform mid-grey image should dither to [0,1] and average closely to scaled target
    img = np.full((H, W, 3), 0.5)
    alpha, gscale = dither_mosaic(img, star_rgb)
    assert np.all((alpha >= 0.0) & (alpha <= 1.0))
    rendered = alpha[..., None] * star_rgb
    mean_ren = rendered[4:-4, 4:-4].mean(axis=(0, 1))
    target = np.full(3, 0.5 * gscale)
    assert np.max(np.abs(mean_ren - target)) < 0.04
