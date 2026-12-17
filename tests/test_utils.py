# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for stokes module"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pytest

from py_pol import degrees, eps
from py_pol.utils import (azimuth_elipt_2_charac_angles,
                          charac_angles_2_azimuth_elipt, comparison, fit_sine,
                          rotation_matrix_Mueller)


class Test_Utils(object):
    def test_fit_sine(self):
        N = 100  # number of data points
        t = np.linspace(0, 4 * np.pi, N)
        f = 1.15247  # Optional!! Advised not to use

        data_good = 3.0 * (1 + np.sin(f * t + 0.001))
        data = data_good + 0.25 * np.random.randn(N)

        solution = data_good

        guess_std, guess_freq, guess_phase, guess_mean = fit_sine(
            t, data, has_draw=True)
        proposal = guess_std * np.sin(guess_freq * t +
                                      guess_phase) + guess_mean

        plt.figure()
        plt.plot(t, proposal, 'k')
        plt.plot(t, solution, 'r')

        assert comparison(proposal, solution,
                          2e-2 * len(proposal)), sys._getframe().f_code.co_name

    def test_rotation_matrix_Mueller(self):
        solution = np.matrix(
            np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, -1, 0, 0], [0, 0, 0,
                                                                  1]]))
        proposal = rotation_matrix_Mueller(45 * degrees)
        assert comparison(
            proposal, solution,
            eps), sys._getframe().f_code.co_name + "@ Rotation 45 deg"

    def test_transformation_coordinates(self):
        N = 20
        errors = np.zeros(N)
        for ind in range(N):
            (alpha, delta) = np.random.rand(2)
            alpha = alpha * 90 * degrees
            delta = delta * 360 * degrees
            solution = np.array([alpha, delta])
            (fi, chi) = charac_angles_2_azimuth_elipt(alpha, delta)
            proposal = azimuth_elipt_2_charac_angles(fi, chi)
            proposal = np.array(proposal)
            errors[ind] = comparison(proposal, solution, eps)
        assert all(
            errors), sys._getframe().f_code.co_name + "@ Start in charac angles"

        for ind in range(N):
            (azimuth, ellipticity) = np.random.rand(2)
            azimuth = azimuth * 180 * degrees
            ellipticity = (1 - 2 * ellipticity) * 45 * degrees
            solution = np.array([azimuth, ellipticity])
            (alpha, delay) = azimuth_elipt_2_charac_angles(azimuth, ellipticity)
            proposal = charac_angles_2_azimuth_elipt(alpha, delay)
            proposal = np.array(proposal)
            errors[ind] = comparison(proposal, solution, eps)
        assert all(errors), sys._getframe().f_code.co_name + "@ Start in azimuth-ellipticity"

    def test_transformation_coordinates_int(self):
        # Integer inputs must give the same result as float inputs
        for az, el in [(0, 45 * degrees), (1, 0.3), (2, -0.5)]:
            assert comparison(np.array(azimuth_elipt_2_charac_angles(az, el)),
                              np.array(azimuth_elipt_2_charac_angles(
                                  float(az), el)), eps)
        for alpha, delta in [(1, 1), (0, 2), (1, 3)]:
            assert comparison(np.array(charac_angles_2_azimuth_elipt(
                alpha, delta)), np.array(charac_angles_2_azimuth_elipt(
                    float(alpha), float(delta))), eps)
        alpha, delta = azimuth_elipt_2_charac_angles(0, 45 * degrees)
        assert comparison(np.array([alpha, delta]),
                          np.array([45 * degrees, 90 * degrees]), eps)


################################################################################
# Color maps of 2D representations of angles
################################################################################


@pytest.mark.parametrize("title, expected", [
    ("Azimuth (deg.)", "cyclic_180"), ("Azimuth: (deg)", "cyclic_180"),
    ("Delay (deg.)", "cyclic_360"), ("Global phase (deg)", "cyclic_360"),
    ("Alpha", "non_cyclic"), ("Ellipticity angle (deg.)", "non_cyclic"),
    ("Ellipticity", "non_cyclic"), ("Retardance (deg)", "non_cyclic"),
    ("Ellipticity param.", None), ("Degree of polarization", None),
    ("Intensity", None)])
def test_angle_type_from_title(title, expected):
    from py_pol.utils import _angle_type_from_title
    assert _angle_type_from_title(title) == expected


@pytest.mark.parametrize("method, cmap, clim", [
    ("azimuth", "twilight", (0, 180)), ("delay", "twilight", (0, 360)),
    ("ellipticity_angle", "viridis", None), ("alpha", "viridis", None),
    ("intensity", "hot", None)])
def test_draw_2D_angle_colormaps(method, cmap, clim, capsys):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from py_pol.stokes import Stokes
    plt.close("all")
    az = np.linspace(0, np.pi, 12).reshape(3, 4)
    S = Stokes().general_azimuth_ellipticity(azimuth=az, ellipticity=0.2 * az)
    getattr(S.parameters, method)(draw=True)
    im = plt.gcf().axes[0].images[0]
    assert im.get_cmap().name == cmap
    if clim is not None:
        assert im.get_clim() == clim
    plt.close("all")


def test_draw_angle_type_explicit(capsys):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from py_pol.utils import PrintParam
    plt.close("all")
    p = np.linspace(0, 90, 12).reshape(3, 4)
    PrintParam(param=[p, p], title=["a", "b"], angle_type=["non_cyclic", None],
               verbose=False, draw=True, statistics=False)
    axes = plt.gcf().axes
    names = [ax.images[0].get_cmap().name for ax in axes if ax.images]
    assert names == ["viridis", "hot"]
    plt.close("all")
