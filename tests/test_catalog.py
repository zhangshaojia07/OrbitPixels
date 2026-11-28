import numpy as np

from project.catalog import load_catalog, mosaic_buckets, planck_rgb_linear


def test_catalog_loads_offline_with_10k_stars():
    cat = load_catalog()
    assert cat.n_stars >= 9000
    assert len(cat.pl_star) >= 10000
    for b in range(3):
        assert int((cat.bucket == b).sum()) >= 1500
    multi = sum(1 for s in cat.stars if len(s["planets"]) >= 2)
    assert multi >= 500


def test_planck_colors_pure_blackbody():
    c = planck_rgb_linear([3500.0, 6000.0, 12000.0])
    assert np.all((c >= 0) & (c <= 1))
    # Cool star is red-dominant, 6000 K is white, Hot star is blue-dominant
    assert c[0, 0] > c[0, 2]
    assert np.allclose(c[1], [1.0, 1.0, 1.0], atol=1e-6)
    assert c[2, 2] > c[2, 0]


def test_mosaic_buckets_ratio():
    m = mosaic_buckets(64, 64)
    assert (m == 0).sum() == 1024
    assert (m == 1).sum() == 2048
    assert (m == 2).sum() == 1024
