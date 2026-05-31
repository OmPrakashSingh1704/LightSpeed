import numpy as np

from lightspeed.signed import split_sign, weight_to_angle, balanced_split


def test_split_sign_reconstructs_vector():
    v = np.array([3.0, -5.0, 0.0, 2.0])
    v_pos, v_neg = split_sign(v)
    assert np.all(v_pos >= 0)
    assert np.all(v_neg >= 0)
    np.testing.assert_allclose(v_pos - v_neg, v)


def test_weight_to_angle_inverts_cos2theta():
    w = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    theta = weight_to_angle(w)
    np.testing.assert_allclose(np.cos(2 * theta), w, atol=1e-12)


def test_balanced_split_difference_equals_signed_product():
    v_channel = 0.7
    for w in (-1.0, -0.3, 0.0, 0.6, 1.0):
        d_plus, d_minus = balanced_split(v_channel, w)
        assert d_plus >= 0 and d_minus >= 0
        np.testing.assert_allclose(d_plus - d_minus, v_channel * w, atol=1e-12)


def test_weight_to_angle_clamps_out_of_range():
    theta = weight_to_angle(np.array([2.0, -2.0]))
    np.testing.assert_allclose(np.cos(2 * theta), np.array([1.0, -1.0]), atol=1e-12)
