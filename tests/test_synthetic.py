import numpy as np

from flood_dl_arcgis.synthetic import CHANNEL_NAMES, make_synthetic_tile


def test_synthetic_tile_shapes_and_ranges():
    rng = np.random.default_rng(123)
    features, target = make_synthetic_tile(64, rng)

    assert features.shape == (len(CHANNEL_NAMES), 64, 64)
    assert target.shape == (1, 64, 64)
    assert np.isfinite(features).all()
    assert np.isfinite(target).all()
    assert 0.0 <= float(features.min()) <= 1.0
    assert 0.0 <= float(features.max()) <= 1.0
    assert 0.0 <= float(target.min()) <= 1.0
    assert 0.0 <= float(target.max()) <= 1.0
