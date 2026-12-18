# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the Stokes class (py_pol.stokes)."""

import numpy as np
import pytest

from py_pol import degrees, eta
from py_pol.jones_vector import Jones_vector
from py_pol.stokes import Stokes, create_Stokes

from conftest import (BAD_SHAPE, as_array, assert_angle_close, assert_close,
                      assert_obj_shape, assert_param_shape, is_nd, obj_matrix,
                      rand, rand_angle, size_of, xfail_if)


################################################################################
# Auxiliar functions
################################################################################


def random_params(shape, depol=True):
    """Random azimuth, ellipticity, intensity and degree of polarization."""
    return dict(azimuth=rand_angle(shape, 0, 180),
                ellipticity=rand_angle(shape, -44, 44),
                intensity=rand(shape, 0.5, 2),
                degree_pol=rand(shape, 0.3, 0.9) if depol else 1)


def random_stokes(shape, depol=True):
    """Random Stokes vector of the given shape (created with py_pol) and the
    parameters used to create it."""
    p = random_params(shape, depol)
    S = Stokes("S").general_azimuth_ellipticity(**p)
    return S, p


def random_jones(shape):
    """Random Jones vector (with global phase) of the given shape."""
    return Jones_vector("J").general_azimuth_ellipticity(
        azimuth=rand_angle(shape), ellipticity=rand_angle(shape, -44, 44),
        intensity=rand(shape, 0.5, 2), global_phase=rand_angle(shape, 0, 360))


################################################################################
# Creation
################################################################################


class TestCreation:

    def test_init(self):
        S = Stokes("name")
        assert S.name == "name"
        assert S.type == "Stokes"
        assert S.global_phase is None

    def test_create_Stokes(self):
        S = create_Stokes("E")
        assert isinstance(S, Stokes)
        S1, S2 = create_Stokes(("A", "B"))
        assert (S1.name, S2.name) == ("A", "B")
        Ss = create_Stokes(N=3)
        assert len(Ss) == 3

    # from_components
    def test_from_components(self, dims):
        comps = [rand(dims, 1, 2)] + [rand(dims, -0.5, 0.5) for _ in range(3)]
        S = Stokes().from_components(comps)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), np.array(comps))

    def test_from_components_degree_pol(self, dims):
        comps = [rand(dims, 1, 2)] + [rand(dims, -0.5, 0.5) for _ in range(3)]
        p = rand(dims)
        S = Stokes().from_components(comps, degree_pol=p)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S),
                     np.array([comps[0], p * comps[1], p * comps[2],
                               p * comps[3]]))

    def test_from_components_degree_depol(self, dims):
        comps = [rand(dims, 1, 2)] + [rand(dims, -0.5, 0.5) for _ in range(3)]
        dd = rand(dims)
        p = np.sqrt(1 - dd**2)
        S = Stokes().from_components(comps, degree_depol=dd)
        assert_close(obj_matrix(S),
                     np.array([comps[0], p * comps[1], p * comps[2],
                               p * comps[3]]))

    def test_from_components_global_phase(self, dims):
        comps = [rand(dims, 1, 2)] + [rand(dims, -0.5, 0.5) for _ in range(3)]
        gp = rand_angle(dims, 0, 360)
        S = Stokes().from_components(comps, global_phase=gp)
        assert_obj_shape(S, dims)
        gp_p = S.parameters.global_phase()
        assert_param_shape(gp_p, dims)
        assert_close(gp_p, gp)

    def test_from_components_mixed(self, dims_array):
        S0 = rand(dims_array, 1, 2)
        S = Stokes().from_components((S0, 0.1, 0.2, 0.3))
        assert_obj_shape(S, dims_array)
        one = as_array(1.0, dims_array)
        assert_close(obj_matrix(S), np.array([S0, 0.1 * one, 0.2 * one,
                                              0.3 * one]))

    def test_from_components_mixed_degree_pol(self, dims_array):
        p = rand(dims_array)
        S = Stokes().from_components((1, 0.1, 0.2, 0.3), degree_pol=p)
        assert_obj_shape(S, dims_array)
        one = as_array(1.0, dims_array)
        assert_close(obj_matrix(S), np.array([one, 0.1 * p, 0.2 * p, 0.3 * p]))

    def test_from_components_length(self):
        S = Stokes().from_components((1, 0, 0, 1), length=6)
        assert_obj_shape(S, (6, ))
        assert_close(S.M, np.array([[1] * 6, [0] * 6, [0] * 6, [1] * 6]))

    def test_from_components_shape(self):
        S0 = rand((12, ), 1, 2)
        S = Stokes().from_components((S0, 0, 0, 0), shape=(3, 4))
        assert_obj_shape(S, (3, 4))
        S2 = Stokes().from_components((S0, 0, 0, 0), shape_like=S)
        assert_obj_shape(S2, (3, 4))

    def test_from_components_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Stokes().from_components((rand(dims_array), rand(BAD_SHAPE), 0, 0))

    def test_from_components_degree_pol_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Stokes().from_components((rand(dims_array), 0, 0, 0),
                                     degree_pol=rand(BAD_SHAPE))

    # from_matrix
    def test_from_matrix(self, dims):
        M = rand((4, ) if dims is None else (4, ) + dims, -0.4, 0.4)
        M[0] = M[0] + 1.5
        S = Stokes().from_matrix(M)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), M)

    def test_from_matrix_transposed(self):
        M = rand((5, 4))
        S = Stokes().from_matrix(M)
        assert_obj_shape(S, (5, ))
        assert_close(S.M, M.T)

    def test_from_matrix_global_phase(self, dims):
        M = rand((4, ) if dims is None else (4, ) + dims, -0.4, 0.4)
        M[0] = M[0] + 1.5
        gp = rand_angle(dims, 0, 360)
        S = Stokes().from_matrix(M, global_phase=gp)
        assert_close(S.parameters.global_phase(), gp)

    def test_from_matrix_no_degree_pol(self):
        # degree_pol is no longer an argument of from_matrix
        with pytest.raises(TypeError):
            Stokes().from_matrix(np.array([1, 1, 0, 0]), degree_pol=0.5)
        # A partially polarized matrix is stored as it is
        S = Stokes().from_matrix(np.array([1, 0.3, 0, 0]))
        assert_close(S.parameters.degree_polarization(), 0.3)

    def test_from_matrix_then_set_depolarization(self, dims):
        M = obj_matrix(Stokes().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, -44, 44)))
        p = rand(dims, 0.2, 0.9)
        S = Stokes().from_matrix(M).set_depolarization(degree_pol=p)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S),
                     np.array([M[0], p * M[1], p * M[2], p * M[3]]))

    def test_from_matrix_wrong(self):
        with pytest.raises(ValueError):
            Stokes().from_matrix(np.ones((3, 3)))
        with pytest.raises(ValueError):
            Stokes().from_matrix(np.ones(5))

    def test_from_matrix_int(self):
        # Integer arrays are stored as float, so the parameters are not truncated
        M = np.array([[1, 1, 1, 1], [1, -1, 0, 0], [0, 0, 1, -1],
                      [0, 0, 0, 0]])
        S = Stokes().from_matrix(M)
        assert S.M.dtype == float
        az, el = S.parameters.azimuth_ellipticity(use_nan=False)
        assert_close(az, np.array([0, 90, 45, 135]) * degrees)
        assert_close(el, np.zeros(4))

    # from_list
    def test_from_list(self):
        vecs = [rand((4, )) for _ in range(4)]
        S = Stokes().from_list(vecs)
        assert_obj_shape(S, (4, ))
        assert_close(S.M, np.array(vecs).T)

    # from_Jones
    def test_from_Jones(self, dims):
        J = random_jones(dims)
        S = Stokes().from_Jones(J)
        assert_obj_shape(S, dims)
        Ex, Ey = J.parameters.components()
        assert_close(obj_matrix(S), np.array([
            np.abs(Ex)**2 + np.abs(Ey)**2, np.abs(Ex)**2 - np.abs(Ey)**2,
            2 * np.real(Ex * np.conj(Ey)), -2 * np.imag(Ex * np.conj(Ey))
        ]))

    def test_from_Jones_global_phase(self, dims):
        J = random_jones(dims)
        S = Stokes().from_Jones(J)
        gp = S.parameters.global_phase()
        assert_param_shape(gp, dims)
        assert_angle_close(gp, J.parameters.global_phase(), period=2 * np.pi)

    def test_from_Jones_degree_pol(self, dims):
        J = random_jones(dims)
        M0 = obj_matrix(Stokes().from_Jones(J))
        p = rand(dims, 0.2, 0.9)
        S = Stokes().from_Jones(J, degree_pol=p)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S),
                     np.array([M0[0], p * M0[1], p * M0[2], p * M0[3]]))
        assert_close(S.parameters.degree_polarization(), p)

    def test_from_Jones_degree_depol(self, dims):
        J = random_jones(dims)
        dd = rand(dims, 0.2, 0.9)
        S = Stokes().from_Jones(J, degree_depol=dd)
        assert_close(S.parameters.degree_depolarization(), dd)

    def test_from_Jones_mixed(self, dims_array):
        J = random_jones(dims_array)
        M0 = obj_matrix(Stokes().from_Jones(J))
        S = Stokes().from_Jones(J, degree_pol=0.5)
        assert_obj_shape(S, dims_array)
        assert_close(obj_matrix(S),
                     np.array([M0[0], 0.5 * M0[1], 0.5 * M0[2], 0.5 * M0[3]]))

    def test_from_Jones_0D_ND_degree_pol(self, dims_array):
        J = random_jones(None)
        M0 = Stokes().from_Jones(J).M[:, 0]
        p = rand(dims_array, 0.2, 0.9)
        S = Stokes().from_Jones(J, degree_pol=p)
        assert_obj_shape(S, dims_array)
        one = np.ones(dims_array)
        assert_close(obj_matrix(S),
                     np.array([M0[0] * one, p * M0[1], p * M0[2], p * M0[3]]))

    def test_from_Jones_mismatch(self, dims_array):
        J = random_jones(dims_array)
        with pytest.raises(ValueError):
            Stokes().from_Jones(J, degree_pol=rand(BAD_SHAPE))

    def test_from_Jones_round_trip(self, dims):
        az, el, I = rand_angle(dims), rand_angle(dims, -44, 44), rand(dims, 1, 2)
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=az, ellipticity=el, intensity=I)
        S = Stokes().from_Jones(J)
        assert_close(S.parameters.azimuth(), az)
        assert_close(S.parameters.ellipticity_angle(), el)
        assert_close(S.parameters.intensity(), I)

    # linear_light
    def test_linear_light(self, dims):
        az, I = rand_angle(dims), rand(dims, 0.5, 2)
        p, gp = rand(dims), rand_angle(dims, 0, 360)
        S = Stokes().linear_light(azimuth=az, intensity=I, degree_pol=p,
                                  global_phase=gp)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), np.array([
            I, I * p * np.cos(2 * az), I * p * np.sin(2 * az), 0 * az]))
        assert_close(S.parameters.global_phase(), gp)

    def test_linear_light_amplitude(self, dims):
        az, A = rand_angle(dims), rand(dims, 0.5, 2)
        S = Stokes().linear_light(azimuth=az, amplitude=A, intensity=10)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), A**2 * np.array([
            np.ones_like(az), np.cos(2 * az), np.sin(2 * az), 0 * az]))

    def test_linear_light_degree_depol(self, dims):
        az, dd = rand_angle(dims), rand(dims)
        S = Stokes().linear_light(azimuth=az, degree_depol=dd)
        p = np.sqrt(1 - dd**2)
        assert_close(obj_matrix(S), np.array([
            np.ones_like(az), p * np.cos(2 * az), p * np.sin(2 * az), 0 * az]))

    def test_linear_light_mixed(self, dims_array):
        az = rand_angle(dims_array)
        one = np.ones(dims_array)
        S = Stokes().linear_light(azimuth=az, intensity=2, degree_pol=0.5)
        assert_obj_shape(S, dims_array)
        assert_close(obj_matrix(S), 2 * np.array([
            one, 0.5 * np.cos(2 * az), 0.5 * np.sin(2 * az), 0 * one]))
        I = rand(dims_array, 0.5, 2)
        S = Stokes().linear_light(azimuth=30 * degrees, intensity=I)
        assert_obj_shape(S, dims_array)
        assert_close(obj_matrix(S), I * np.array([
            one, np.cos(60 * degrees) * one, np.sin(60 * degrees) * one,
            0 * one]))
        p = rand(dims_array)
        S = Stokes().linear_light(azimuth=30 * degrees, degree_pol=p)
        assert_obj_shape(S, dims_array)
        assert_close(obj_matrix(S), np.array([
            one, p * np.cos(60 * degrees), p * np.sin(60 * degrees), 0 * one]))

    def test_linear_light_length(self):
        S = Stokes().linear_light(azimuth=45 * degrees, length=4)
        assert_obj_shape(S, (4, ))
        assert_close(S.M, np.array([[1] * 4, [0] * 4, [1] * 4, [0] * 4]))

    def test_linear_light_shape(self):
        az = rand_angle((12, ))
        S = Stokes().linear_light(azimuth=az, shape=(3, 4))
        assert_obj_shape(S, (3, 4))

    def test_linear_light_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Stokes().linear_light(azimuth=rand(dims_array),
                                  intensity=rand(BAD_SHAPE))
        with pytest.raises(ValueError):
            Stokes().linear_light(azimuth=rand(dims_array),
                                  degree_pol=rand(BAD_SHAPE))

    # circular_light
    @pytest.mark.parametrize("kind, sign", [("d", 1), ("r", 1), ("right", 1),
                                            ("dextro", 1), ("l", -1),
                                            ("left", -1), ("levo", -1)])
    def test_circular_light_kind(self, kind, sign):
        S = Stokes().circular_light(kind=kind)
        assert_close(S.M[:, 0], np.array([1, 0, 0, sign]))

    def test_circular_light(self, dims):
        I, p = rand(dims, 0.5, 2), rand(dims)
        gp = rand_angle(dims, 0, 360)
        S = Stokes().circular_light(kind="l", intensity=I, degree_pol=p,
                                    global_phase=gp)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), np.array([I, 0 * I, 0 * I, -I * p]))
        assert_close(S.parameters.global_phase(), gp)

    def test_circular_light_amplitude(self, dims):
        A = rand(dims, 0.5, 2)
        S = Stokes().circular_light(amplitude=A)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), np.array([A**2, 0 * A, 0 * A, A**2]))

    def test_circular_light_degree_depol(self, dims):
        dd = rand(dims)
        S = Stokes().circular_light(degree_depol=dd)
        assert_close(S.parameters.degree_depolarization(), dd)

    def test_circular_light_mixed(self, dims_array):
        p = rand(dims_array)
        S = Stokes().circular_light(intensity=2, degree_pol=p)
        assert_obj_shape(S, dims_array)
        assert_close(obj_matrix(S), np.array([2 + 0 * p, 0 * p, 0 * p, 2 * p]))

    def test_circular_light_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Stokes().circular_light(intensity=rand(dims_array),
                                    degree_pol=rand(BAD_SHAPE))

    # elliptical_light
    def test_elliptical_light(self, dims):
        a, b = rand(dims, 1, 2), rand(dims, 0, 1)
        az, gp = rand_angle(dims), rand_angle(dims, 0, 360)
        S = Stokes().elliptical_light(a=a, b=b, azimuth=az, global_phase=gp)
        assert_obj_shape(S, dims)
        # Ellipse of semi-axes a, b: intensity a^2 + b^2, tan(el) = b / a
        I, el = a**2 + b**2, np.arctan(b / a)
        assert_close(obj_matrix(S), I * np.array([
            np.ones_like(a), np.cos(2 * el) * np.cos(2 * az),
            np.cos(2 * el) * np.sin(2 * az), np.sin(2 * el)]))

    def test_elliptical_light_left(self, dims):
        a, b = rand(dims, 1, 2), rand(dims, 0, 1)
        S = Stokes().elliptical_light(a=a, b=b, kind="l")
        assert_obj_shape(S, dims)
        I, el = a**2 + b**2, -np.arctan(b / a)
        assert_close(obj_matrix(S), I * np.array([
            np.ones_like(a), np.cos(2 * el), 0 * a, np.sin(2 * el)]))

    def test_elliptical_light_degree_pol(self, dims):
        a, b, p = rand(dims, 1, 2), rand(dims, 0, 1), rand(dims, 0.2, 0.9)
        S = Stokes().elliptical_light(a=a, b=b, degree_pol=p)
        I, el = a**2 + b**2, np.arctan(b / a)
        assert_close(obj_matrix(S), I * np.array([
            np.ones_like(a), p * np.cos(2 * el), 0 * a, p * np.sin(2 * el)]))

    def test_elliptical_light_mixed(self, dims_array):
        az = rand_angle(dims_array)
        S = Stokes().elliptical_light(a=2, b=1, azimuth=az)
        assert_obj_shape(S, dims_array)
        el = np.arctan(0.5)
        assert_close(obj_matrix(S), 5 * np.array([
            np.ones_like(az), np.cos(2 * el) * np.cos(2 * az),
            np.cos(2 * el) * np.sin(2 * az), np.sin(2 * el) + 0 * az]))

    def test_elliptical_light_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Stokes().elliptical_light(a=rand(dims_array), b=rand(BAD_SHAPE))

    # general_azimuth_ellipticity
    def test_general_azimuth_ellipticity(self, dims):
        S, p = random_stokes(dims)
        assert_obj_shape(S, dims)
        az, el = p["azimuth"], p["ellipticity"]
        I, P = p["intensity"], p["degree_pol"]
        assert_close(obj_matrix(S), I * np.array([
            np.ones_like(az), P * np.cos(2 * el) * np.cos(2 * az),
            P * np.cos(2 * el) * np.sin(2 * az), P * np.sin(2 * el)]))

    def test_general_azimuth_ellipticity_global_phase(self, dims):
        gp = rand_angle(dims, 0, 360)
        S = Stokes().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, -44, 44),
            global_phase=gp)
        assert_obj_shape(S, dims)
        assert_close(S.parameters.global_phase(), gp)

    def test_general_azimuth_ellipticity_amplitude(self, dims):
        az, el, A = rand_angle(dims), rand_angle(dims, -45, 45), rand(dims)
        S = Stokes().general_azimuth_ellipticity(azimuth=az, ellipticity=el,
                                                 amplitude=A)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), A**2 * np.array([
            np.ones_like(az), np.cos(2 * el) * np.cos(2 * az),
            np.cos(2 * el) * np.sin(2 * az), np.sin(2 * el)]))

    def test_general_azimuth_ellipticity_degree_depol(self, dims):
        az, el, dd = rand_angle(dims), rand_angle(dims, -45, 45), rand(dims)
        S = Stokes().general_azimuth_ellipticity(azimuth=az, ellipticity=el,
                                                 degree_depol=dd)
        P = np.sqrt(1 - dd**2)
        assert_close(obj_matrix(S), np.array([
            np.ones_like(az), P * np.cos(2 * el) * np.cos(2 * az),
            P * np.cos(2 * el) * np.sin(2 * az), P * np.sin(2 * el)]))

    def test_general_azimuth_ellipticity_mixed(self, dims_array):
        el = rand_angle(dims_array, -45, 45)
        az = 20 * degrees
        S = Stokes().general_azimuth_ellipticity(
            azimuth=az, ellipticity=el, intensity=3, degree_pol=0.5)
        assert_obj_shape(S, dims_array)
        assert_close(obj_matrix(S), 3 * np.array([
            np.ones_like(el), 0.5 * np.cos(2 * el) * np.cos(2 * az),
            0.5 * np.cos(2 * el) * np.sin(2 * az), 0.5 * np.sin(2 * el)]))
        P = rand(dims_array)
        el = 10 * degrees
        S = Stokes().general_azimuth_ellipticity(azimuth=az, ellipticity=el,
                                                 degree_pol=P)
        assert_obj_shape(S, dims_array)
        assert_close(obj_matrix(S), np.array([
            np.ones_like(P), P * np.cos(2 * el) * np.cos(2 * az),
            P * np.cos(2 * el) * np.sin(2 * az), P * np.sin(2 * el)]))

    def test_general_azimuth_ellipticity_force_limits(self, dims):
        az = rand_angle(dims, 181, 359)
        el = rand_angle(dims, -40, 40)
        S = Stokes().general_azimuth_ellipticity(azimuth=az, ellipticity=el,
                                                 force_limits=True)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), np.array([
            np.ones_like(az), np.cos(2 * el) * np.cos(2 * az),
            np.cos(2 * el) * np.sin(2 * az), np.sin(2 * el)]))
        assert_close(S.parameters.azimuth(), az - np.pi)

    def test_general_azimuth_ellipticity_length(self):
        S = Stokes().general_azimuth_ellipticity(azimuth=0.3, length=5)
        assert_obj_shape(S, (5, ))

    def test_general_azimuth_ellipticity_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Stokes().general_azimuth_ellipticity(azimuth=rand(dims_array),
                                                 ellipticity=rand(BAD_SHAPE))
        with pytest.raises(ValueError):
            Stokes().general_azimuth_ellipticity(azimuth=rand(dims_array),
                                                 degree_pol=rand(BAD_SHAPE))

    # general_charac_angles
    def test_general_charac_angles(self, dims):
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        I, p = rand(dims, 0.5, 2), rand(dims)
        gp = rand_angle(dims, 0, 360)
        S = Stokes().general_charac_angles(alpha=alpha, delay=delay,
                                           intensity=I, degree_pol=p,
                                           global_phase=gp)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), I * np.array([
            np.ones_like(alpha), p * np.cos(2 * alpha),
            p * np.sin(2 * alpha) * np.cos(delay),
            p * np.sin(2 * alpha) * np.sin(delay)]))
        assert_close(S.parameters.global_phase(), gp)

    def test_general_charac_angles_amplitude(self, dims):
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        A, dd = rand(dims, 0.5, 2), rand(dims)
        S = Stokes().general_charac_angles(alpha=alpha, delay=delay,
                                           amplitude=A, degree_depol=dd)
        assert_obj_shape(S, dims)
        p = np.sqrt(1 - dd**2)
        assert_close(obj_matrix(S), A**2 * np.array([
            np.ones_like(alpha), p * np.cos(2 * alpha),
            p * np.sin(2 * alpha) * np.cos(delay),
            p * np.sin(2 * alpha) * np.sin(delay)]))

    def test_general_charac_angles_mixed(self, dims_array):
        delay = rand_angle(dims_array, 0, 360)
        alpha = 30 * degrees
        S = Stokes().general_charac_angles(alpha=alpha, delay=delay,
                                           intensity=2)
        assert_obj_shape(S, dims_array)
        assert_close(obj_matrix(S), 2 * np.array([
            np.ones_like(delay), np.cos(2 * alpha) + 0 * delay,
            np.sin(2 * alpha) * np.cos(delay),
            np.sin(2 * alpha) * np.sin(delay)]))
        I = rand(dims_array, 0.5, 2)
        delay = 20 * degrees
        S = Stokes().general_charac_angles(alpha=alpha, delay=delay,
                                           intensity=I)
        assert_obj_shape(S, dims_array)
        assert_close(obj_matrix(S), I * np.array([
            np.ones_like(I), np.cos(2 * alpha) + 0 * I,
            np.sin(2 * alpha) * np.cos(delay) + 0 * I,
            np.sin(2 * alpha) * np.sin(delay) + 0 * I]))

    def test_general_charac_angles_force_limits(self, dims):
        alpha = rand_angle(dims, 1, 89)
        delay = rand_angle(dims, 361, 719)
        S = Stokes().general_charac_angles(alpha=alpha, delay=delay,
                                           force_limits=True)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), np.array([
            np.ones_like(alpha), np.cos(2 * alpha),
            np.sin(2 * alpha) * np.cos(delay),
            np.sin(2 * alpha) * np.sin(delay)]))
        assert_close(S.parameters.delay(), delay - 2 * np.pi)

    def test_general_charac_angles_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Stokes().general_charac_angles(alpha=rand(dims_array),
                                           delay=rand(BAD_SHAPE))

    # general
    def test_general_dispatch(self, dims):
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        S = Stokes().general(azimuth=az, ellipticity=el, intensity=2,
                             degree_pol=0.5)
        S0 = Stokes().general_azimuth_ellipticity(
            azimuth=az, ellipticity=el, intensity=2, degree_pol=0.5)
        assert_obj_shape(S, dims)
        assert_close(S.M, S0.M)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        S = Stokes().general(alpha=alpha, delay=delay, degree_pol=0.5)
        S0 = Stokes().general_charac_angles(alpha=alpha, delay=delay,
                                            degree_pol=0.5)
        assert_obj_shape(S, dims)
        assert_close(S.M, S0.M)

    # from_distribution
    def test_from_distribution(self):
        t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        E0x, E0y, delay = 1.5, 0.7, 60 * degrees
        Ex = E0x * np.cos(t)
        Ey = E0y * np.cos(t + delay)
        S = Stokes().from_distribution(Ex, Ey)
        assert_close(S.parameters.intensity(), E0x**2 + E0y**2, tol=1e-2)
        S1 = S.parameters.components()[1]
        assert_close(S1, E0x**2 - E0y**2, tol=1e-2)
        assert_close(S.parameters.degree_polarization(), 1, tol=1e-2)

    def test_from_distribution_consistent_with_Jones(self):
        t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        Ex = 1.5 * np.cos(t)
        Ey = 0.7 * np.cos(t + 60 * degrees)
        S = Stokes().from_distribution(Ex, Ey)
        J = Jones_vector().from_distribution(Ex, Ey)
        S2 = Stokes().from_Jones(J)
        assert_close(S.M, S2.M, tol=1e-2)

    def test_from_distribution_complex_fit(self):
        t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        Ex = 1.5 * np.exp(1j * t)
        Ey = 0.7 * np.exp(1j * (t + 60 * degrees))
        S = Stokes().from_distribution(Ex, Ey, method='fit')
        J = Jones_vector().from_components(Ex[0], Ey[0])
        assert_close(S.M, Stokes().from_Jones(J).M, tol=1e-6)
        assert S.checks.is_right_handed()

    def test_from_distribution_complex(self):
        t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        Ex = 1.5 * np.exp(1j * t)
        Ey = 0.7 * np.exp(1j * (t + 60 * degrees))
        S = Stokes().from_distribution(Ex, Ey)
        J = Jones_vector().from_components(Ex[0], Ey[0])
        assert_close(S.M, Stokes().from_Jones(J).M, tol=1e-6)

    def test_from_distribution_ND(self):
        t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
        E0x = rand((3, ), 0.5, 1.5)
        Ex = E0x[:, None] * np.exp(1j * t)
        Ey = 0.5 * np.exp(1j * (t + 30 * degrees)) * np.ones((3, 1))
        S = Stokes().from_distribution(Ex, Ey)
        assert_obj_shape(S, (3, ))
        assert_close(S.parameters.intensity(), E0x**2 + 0.25)

    def test_from_distribution_mismatch(self):
        with pytest.raises(ValueError):
            Stokes().from_distribution(np.ones(10), np.ones(12))

    # Fibonacci_spiral
    def test_Fibonacci_spiral(self):
        S = Stokes().Fibonacci_spiral(N=50)
        assert S.size == 50
        assert_close(np.ravel(S.parameters.intensity()), np.ones(50))
        assert_close(np.ravel(S.parameters.degree_polarization()),
                     np.ones(50))

    @pytest.mark.parametrize("N", [50, 51, np.int64(20)])
    def test_Fibonacci_spiral_shape(self, N):
        S = Stokes().Fibonacci_spiral(N=N)
        Nint = int(N)
        assert_obj_shape(S, (Nint, ))
        # All the states are different points of the Poincare sphere
        _, S1, S2, S3 = S.parameters.components()
        points = np.round(np.array([S1, S2, S3]).T, 6)
        assert len(np.unique(points, axis=0)) == Nint

    @pytest.mark.parametrize(
        "N", [(4, 5), [7], np.array([20]), np.array([[3, 4]]), 2.5, 3.0])
    def test_Fibonacci_spiral_wrong_N(self, N):
        with pytest.raises(ValueError):
            Stokes().Fibonacci_spiral(N=N)

    def test_Fibonacci_spiral_params(self):
        S = Stokes().Fibonacci_spiral(N=30, intensity=2, degree_pol=0.5)
        assert S.size == 30
        assert_close(np.ravel(S.parameters.intensity()), 2 * np.ones(30))
        assert_close(np.ravel(S.parameters.degree_polarization()),
                     0.5 * np.ones(30))

    # perfect_solids
    @pytest.mark.parametrize("N", [4, 6, 8, 12, 20])
    def test_perfect_solids(self, N):
        S = Stokes().perfect_solids(N=N)
        assert S.size == N
        assert_close(np.ravel(S.parameters.intensity()), np.ones(N))
        assert_close(np.ravel(S.parameters.degree_polarization()), np.ones(N))
        # All the points are equivalent: the mean is the center of the sphere
        assert_close(np.mean(S.M[1:], axis=1), np.zeros(3))

    def test_perfect_solids_params(self):
        S = Stokes().perfect_solids(N=6, intensity=2.0, degree_pol=0.5)
        assert S.size == 6
        assert_close(np.ravel(S.parameters.intensity()), 2 * np.ones(6))
        assert_close(np.ravel(S.parameters.degree_polarization()),
                     0.5 * np.ones(6))

    def test_perfect_solids_params_int(self):
        S = Stokes().perfect_solids(N=8, intensity=3, degree_pol=1)
        assert S.size == 8
        assert_close(np.ravel(S.parameters.intensity()), 3 * np.ones(8))

    def test_perfect_solids_params_array(self):
        I = np.linspace(1, 2, 4)
        p = np.linspace(0.2, 0.8, 4)
        S = Stokes().perfect_solids(N=4, intensity=I, degree_pol=p,
                                    global_phase=0.3)
        assert_close(np.ravel(S.parameters.intensity()), I)
        assert_close(np.ravel(S.parameters.degree_polarization()), p)
        assert_close(np.ravel(S.parameters.global_phase()), 0.3 * np.ones(4))

    @pytest.mark.parametrize("N", [5, (4, 6), [4], np.array([6]), 4.0, True])
    def test_perfect_solids_wrong(self, N):
        with pytest.raises(ValueError):
            Stokes().perfect_solids(N=N)

    def test_perfect_solids_numpy_int(self):
        assert Stokes().perfect_solids(N=np.int64(12)).size == 12


################################################################################
# Operations
################################################################################


class TestOperations:

    def test_add(self, dims):
        S1, _ = random_stokes(dims)
        S2, _ = random_stokes(dims)
        S3 = S1 + S2
        assert_obj_shape(S3, dims)
        assert_close(S3.M, S1.M + S2.M)

    def test_add_0D_ND(self, dims_array):
        S1, _ = random_stokes(None)
        S2, _ = random_stokes(dims_array)
        S3 = S1 + S2
        assert_obj_shape(S3, dims_array)
        assert_close(S3.M, S1.M + S2.M)
        S3 = S2 + S1
        assert_obj_shape(S3, dims_array)
        assert_close(S3.M, S1.M + S2.M)

    def test_add_unknown_phase(self, dims):
        S1, _ = random_stokes(dims)
        S2, _ = random_stokes(dims)
        S2.global_phase = None
        S3 = S1 + S2
        assert_close(S3.M, S1.M + S2.M)

    def test_add_orthogonal_linear(self):
        S1 = Stokes().linear_light(azimuth=0)
        S2 = Stokes().linear_light(azimuth=90 * degrees)
        assert_close((S1 + S2).M, np.array([[2], [0], [0], [0]]))

    def test_add_mismatch(self, dims_array):
        S1, _ = random_stokes(dims_array)
        S2, _ = random_stokes(BAD_SHAPE)
        with pytest.raises(ValueError):
            S1 + S2

    def test_add_coherent(self, dims):
        J1, J2 = random_jones(dims), random_jones(dims)
        S1, S2 = Stokes().from_Jones(J1), Stokes().from_Jones(J2)
        S3 = S1 + S2
        assert_obj_shape(S3, dims)
        assert_close(S3.M, Stokes().from_Jones(J1 + J2).M)

    def test_add_Jones(self, dims):
        J1, J2 = random_jones(dims), random_jones(dims)
        S1 = Stokes().from_Jones(J1)
        S3 = S1 + J2
        assert_obj_shape(S3, dims)
        assert_close(S3.M, Stokes().from_Jones(J1 + J2).M)

    def test_add_Jones_unknown_phase(self, dims):
        S1, _ = random_stokes(dims)
        S1.global_phase = None
        J = random_jones(dims)
        S3 = S1 + J
        assert_close(S3.M, S1.M + Stokes().from_Jones(J).M)

    def test_sub_coherent(self, dims):
        J1, J2 = random_jones(dims), random_jones(dims)
        S1, S2 = Stokes().from_Jones(J1), Stokes().from_Jones(J2)
        S3 = S1 - S2
        assert_obj_shape(S3, dims)
        assert_close(S3.M, Stokes().from_Jones(J1 - J2).M)

    def test_add_wrong_type(self):
        S = Stokes().linear_light()
        with pytest.raises(ValueError):
            S + 3

    @pytest.mark.parametrize("number", [2, 0.5, np.float64(3)])
    def test_mul_number(self, dims, number):
        S, _ = random_stokes(dims)
        for S2 in (S * number, number * S):
            assert_obj_shape(S2, dims)
            assert_close(S2.M, S.M * number)

    @pytest.mark.parametrize("number, phase", [(-2, np.pi), (2j, np.pi / 2),
                                               (-1j, -np.pi / 2)])
    def test_mul_number_phase(self, dims, number, phase):
        S, _ = random_stokes(dims)
        S2 = S * number
        assert_obj_shape(S2, dims)
        assert_close(S2.M, S.M * np.abs(number))
        assert_angle_close(S2.parameters.global_phase(),
                           as_array(phase, dims) * np.ones(1)[0],
                           period=2 * np.pi)

    def test_mul_array(self, dims_array):
        S, _ = random_stokes(dims_array)
        a = rand(dims_array)
        for S2 in (S * a, a * S):
            assert_obj_shape(S2, dims_array)
            assert_close(S2.M, S.M * a.flatten())

    def test_mul_array_0D_object(self, dims_array):
        S, _ = random_stokes(None)
        a = rand(dims_array)
        S2 = S * a
        assert_obj_shape(S2, dims_array)
        assert_close(S2.M, S.M * a.flatten())

    def test_mul_array_mismatch(self, dims_array):
        S, _ = random_stokes(dims_array)
        with pytest.raises(ValueError):
            S * rand(BAD_SHAPE)

    def test_div(self, dims):
        S, _ = random_stokes(dims)
        S2 = S / 2
        assert_obj_shape(S2, dims)
        assert_close(S2.M, S.M / 2)

    def test_div_array(self, dims_array):
        S, _ = random_stokes(dims_array)
        a = rand(dims_array, 1, 2)
        S2 = S / a
        assert_obj_shape(S2, dims_array)
        assert_close(S2.M, S.M / a.flatten())

    def test_eq(self, dims):
        S, _ = random_stokes(dims)
        cond = S == S.copy()
        assert np.all(cond)
        cond = S == (2 * S)
        assert not np.any(cond)
        assert not (S == 3)

    def test_eq_shape(self, dims, request):
        S, _ = random_stokes(dims)
        cond = S == S.copy()
        assert_param_shape(cond, dims)

    def test_eq_global_phase(self):
        S = Stokes().general_azimuth_ellipticity(azimuth=0.3, ellipticity=0.2)
        # Both phases known: they count (modulo 2 pi)
        assert S.copy().set_global_phase(0.5) == S.copy().set_global_phase(0.5)
        assert not (S.copy().set_global_phase(0.5) == S.copy().set_global_phase(1.0))
        assert S.copy().set_global_phase(0.5) == S.copy().set_global_phase(0.5 + 2 * np.pi)
        # One phase unknown: ignored
        assert S.copy().set_global_phase(None) == S.copy().set_global_phase(1.0)
        assert S.copy().set_global_phase(1.0) == S.copy().set_global_phase(None)
        # Different matrices are never equal
        assert not (S.copy().set_global_phase(None) == (2 * S).set_global_phase(None))

    def test_eq_global_phase_ND(self):
        S, _ = random_stokes((3, 2))
        S.set_global_phase(np.zeros((3, 2)))
        S2 = S.copy()
        gp = np.zeros(6)
        gp[2] = 1
        S2.set_global_phase(gp)
        cond = S == S2
        assert_param_shape(cond, (3, 2))
        assert cond.sum() == 5 and not cond.flatten()[2]

    def test_eq_Jones(self):
        E = Jones_vector().general_azimuth_ellipticity(azimuth=0.3, ellipticity=0.2)
        S = Stokes().from_Jones(E)
        assert S == E

    def test_eq_no_print(self, capsys):
        S, _ = random_stokes((3, ))
        S == S.copy()
        assert capsys.readouterr().out == ""

    def test_getitem_1D(self):
        S, _ = random_stokes((5, ))
        S2 = S[1:3]
        assert_obj_shape(S2, (2, ))
        assert_close(S2.M, S.M[:, 1:3])
        S3 = S[2]
        assert S3.size == 1
        assert_close(S3.M, S.M[:, 2:3])

    def test_getitem_ND(self):
        S, _ = random_stokes((3, 4))
        M = obj_matrix(S)
        S2 = S[1, :]
        assert S2.size == 4
        assert_close(S2.M, M[:, 1, :])
        S3 = S[1, 2]
        assert S3.size == 1
        assert_close(S3.M[:, 0], M[:, 1, 2])

    def test_getitem_ND_bool(self):
        S, p = random_stokes((3, 4))
        cond = p["azimuth"] > 90 * degrees
        S2 = S[cond]
        assert S2.size == np.sum(cond)
        assert_close(S2.M, obj_matrix(S)[:, cond])

    def test_setitem(self):
        S, _ = random_stokes((5, ))
        S0 = Stokes().circular_light()
        S[2] = S0
        assert_close(S.M[:, 2], S0.M[:, 0])

    def test_setitem_ND(self):
        S, _ = random_stokes((3, 4))
        S0 = Stokes().circular_light()
        S[1, 2] = S0
        assert_close(obj_matrix(S)[:, 1, 2], S0.M[:, 0])

    def test_setitem_Jones(self):
        S, _ = random_stokes((5, ))
        J = Jones_vector().circular_light()
        S[1] = J
        assert_close(S.M[:, 1], np.array([1, 0, 0, 1]))

    def test_iter_len(self):
        S, _ = random_stokes((5, ))
        assert len(S) == 5
        elems = [s for s in S]
        assert len(elems) == 5
        for ind, s in enumerate(elems):
            assert_close(s.M[:, 0], S.M[:, ind])

    def test_repr(self, dims):
        S, _ = random_stokes(dims)
        assert isinstance(repr(S), str)


################################################################################
# Manipulation
################################################################################


class TestManipulation:

    # Parent methods
    def test_copy(self, dims):
        S, _ = random_stokes(dims)
        S2 = S.copy()
        assert S2 is not S
        assert_close(S2.M, S.M)
        assert_obj_shape(S2, dims)

    def test_reshape_flatten(self):
        S, _ = random_stokes((12, ))
        S.reshape((3, 4))
        assert_obj_shape(S, (3, 4))
        S.flatten()
        assert_obj_shape(S, (12, ))

    def test_stretch(self):
        S, _ = random_stokes(None)
        S2 = S.stretch(length=4, keep=True)
        assert_obj_shape(S2, (4, ))
        assert_close(S2.M, np.repeat(S.M, 4, axis=1))

    def test_concatenate_get_list(self):
        S1, _ = random_stokes((3, ))
        S2, _ = random_stokes((2, ))
        S3 = S1.concatenate([S2], keep=True)
        assert S3.size == 5
        assert_close(S3.M, np.concatenate((S1.M, S2.M), axis=1))
        l = S1.get_list()
        assert len(l) == 3

    def test_flip(self):
        S, _ = random_stokes((5, ))
        S2 = S.flip(keep=True)
        assert_close(S2.M, S.M[:, ::-1])

    # rotate
    def test_rotate(self, dims):
        S, _ = random_stokes(dims)
        M = obj_matrix(S)
        angle = rand_angle(dims, 0, 90)
        S.rotate(angle=angle)
        assert_obj_shape(S, dims)
        # Rotation of the polarization ellipse: 2*angle around S3
        c, s = np.cos(2 * angle), np.sin(2 * angle)
        assert_close(obj_matrix(S), np.array(
            [M[0], c * M[1] - s * M[2], s * M[1] + c * M[2], M[3]]))

    def test_rotate_number(self, dims):
        S, _ = random_stokes(dims)
        M = obj_matrix(S)
        S.rotate(angle=30 * degrees)
        assert_obj_shape(S, dims)
        c, s = np.cos(60 * degrees), np.sin(60 * degrees)
        assert_close(obj_matrix(S), np.array(
            [M[0], c * M[1] - s * M[2], s * M[1] + c * M[2], M[3]]))

    def test_rotate_0D_object_ND_angle(self, dims_array):
        S, _ = random_stokes(None)
        M = S.M[:, 0]
        angle = rand_angle(dims_array)
        S.rotate(angle=angle)
        assert_obj_shape(S, dims_array)
        c, s = np.cos(2 * angle), np.sin(2 * angle)
        assert_close(obj_matrix(S), np.array(
            [M[0] + 0 * c, c * M[1] - s * M[2], s * M[1] + c * M[2],
             M[3] + 0 * c]))

    def test_rotate_azimuth(self, dims):
        S, p = random_stokes(dims)
        angle = rand_angle(dims, 0, 90)
        S.rotate(angle=angle)
        assert_angle_close(S.parameters.azimuth(), p["azimuth"] + angle)
        assert_close(S.parameters.ellipticity_angle(), p["ellipticity"])
        assert_close(S.parameters.intensity(), p["intensity"])
        assert_close(S.parameters.degree_polarization(), p["degree_pol"])

    def test_rotate_keep(self):
        S, _ = random_stokes((5, ))
        M = S.M.copy()
        S2 = S.rotate(angle=10 * degrees, keep=True)
        assert_close(S.M, M)
        assert S2 is not S
        S3 = S.rotate(angle=10 * degrees, keep=False)
        assert S3 is S

    def test_rotate_keeps_global_phase(self, dims):
        gp = rand_angle(dims, 0, 360)
        S = Stokes().linear_light(azimuth=rand_angle(dims), global_phase=gp)
        S.rotate(angle=0.3)
        assert_close(S.parameters.global_phase(), gp)

    def test_rotate_mismatch(self, dims_array):
        S, _ = random_stokes(dims_array)
        with pytest.raises(ValueError):
            S.rotate(angle=rand(BAD_SHAPE))

    # rotate_Poincare
    @pytest.mark.parametrize("axis", [(1, 0, 0), (0, 1, 0), (0, 0, 1),
                                      (1, 2, -1)])
    def test_rotate_Poincare_vector(self, dims, axis):
        S, _ = random_stokes(dims)
        M = obj_matrix(S)
        angle = rand_angle(dims, 0, 360)
        S.rotate_Poincare(rot_vector=axis, angle=angle)
        assert_obj_shape(S, dims)
        # Right-handed rotation around u (Rodrigues formula)
        u = np.array(axis, dtype=float) / np.linalg.norm(axis)
        u = u.reshape([3] + [1] * (M.ndim - 1))
        v = M[1:]
        c, s = np.cos(angle), np.sin(angle)
        exp = (v * c + np.cross(u, v, axis=0) * s +
               u * np.sum(u * v, axis=0) * (1 - c))
        assert_close(obj_matrix(S)[0], M[0])
        assert_close(obj_matrix(S)[1:], exp)

    def test_rotate_Poincare_z_is_rotation(self, dims):
        S, _ = random_stokes(dims)
        angle = rand_angle(dims, 0, 90)
        S2 = S.rotate(angle=angle, keep=True)
        S.rotate_Poincare(z_angle=2 * angle)
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), obj_matrix(S2))

    def test_rotate_Poincare_xyz(self, dims, request):
        S, _ = random_stokes(dims)
        M = S.M.copy()
        ax, ay, az = 0.3, -0.7, 1.1
        S2 = S.rotate_Poincare(x_angle=ax, y_angle=ay, z_angle=az, keep=True)
        assert_close(S.M, M)
        # Same as rotating around X, then Y and then Z
        ref = S.copy()
        for axis, angle in (((1, 0, 0), ax), ((0, 1, 0), ay), ((0, 0, 1), az)):
            ref.rotate_Poincare(rot_vector=axis, angle=angle)
        assert_close(S2.M, ref.M)
        assert_obj_shape(S2, dims)

    def test_rotate_Poincare_mismatch(self, dims_array):
        S, _ = random_stokes(dims_array)
        with pytest.raises(ValueError):
            S.rotate_Poincare(rot_vector=(0, 0, 1), angle=rand(BAD_SHAPE))

    @pytest.mark.parametrize("method", ["rotate_Poincare", "rotate_Poincare_orig"])
    def test_rotate_Poincare_global_phase(self, dims, method):
        S, _ = random_stokes(dims, depol=False)
        gp = rand(dims, 0, 1)
        S.set_global_phase(gp)
        getattr(S, method)(x_angle=0.3, y_angle=-0.2, z_angle=0.5)
        assert_obj_shape(S, dims)
        assert_close(as_array(S.parameters.global_phase(), dims), as_array(gp, dims))

    @pytest.mark.parametrize("method", ["rotate_Poincare", "rotate_Poincare_orig"])
    def test_rotate_Poincare_0D_object_ND_angle(self, method):
        S = Stokes().general_azimuth_ellipticity(azimuth=0.2, ellipticity=0.1)
        angle = np.linspace(0, 1, 12).reshape(3, 4)
        S2 = getattr(S, method)(z_angle=angle, keep=True)
        assert_obj_shape(S2, (3, 4))
        # A rotation around Z changes the azimuth by angle / 2
        assert_close(S2.parameters.azimuth(), np.mod(0.2 + angle / 2, np.pi))

    @pytest.mark.parametrize("method", ["rotate_Poincare", "rotate_Poincare_orig"])
    def test_rotate_Poincare_keep(self, method):
        S, _ = random_stokes((3, 2))
        M = S.M.copy()
        S2 = getattr(S, method)(x_angle=0.4, keep=True)
        assert_close(S.M, M)
        assert_obj_shape(S2, (3, 2))

    def test_rotate_Poincare_orig(self, dims, request):
        S, _ = random_stokes(dims)
        ax, ay, az = 0.3, -0.7, 1.1
        ref = S.copy()
        for axis, angle in (((1, 0, 0), ax), ((0, 1, 0), ay), ((0, 0, 1), az)):
            ref.rotate_Poincare(rot_vector=axis, angle=angle)
        S.rotate_Poincare_orig(x_angle=ax, y_angle=ay, z_angle=az)
        assert_obj_shape(S, dims)
        assert_close(S.M, ref.M)

    # sum
    def test_sum_all(self, dims):
        S, _ = random_stokes(dims)
        S2 = S.sum(keep=True)
        assert S2.size == 1
        assert_close(S2.M[:, 0], np.sum(S.M, axis=1))

    def test_sum_axis(self):
        S, _ = random_stokes((2, 3, 2))
        M = obj_matrix(S)
        S2 = S.sum(axis=1, keep=True)
        assert_obj_shape(S2, (2, 2))
        assert_close(obj_matrix(S2), np.sum(M, axis=2))
        S3 = S.sum(axis=(0, 2), keep=True)
        assert_obj_shape(S3, (3, ))
        assert_close(obj_matrix(S3), np.sum(M, axis=(1, 3)))

    def test_sum_keep(self):
        S, _ = random_stokes((5, ))
        M = S.M.copy()
        S.sum(keep=True)
        assert_close(S.M, M)

    # normalize
    def test_normalize(self, dims):
        S, _ = random_stokes(dims)
        M = obj_matrix(S)
        S.normalize()
        assert_obj_shape(S, dims)
        assert_close(obj_matrix(S), M / M[0])

    def test_normalize_keep(self):
        S, _ = random_stokes((5, ))
        M = S.M.copy()
        S2 = S.normalize(keep=True)
        assert_close(S.M, M)
        assert_close(S2.parameters.intensity(), np.ones(5))

    # set_depolarization / add_depolarization
    def test_set_depolarization(self, dims, request):
        S, p = random_stokes(dims)
        M = obj_matrix(S)
        p2 = rand(dims, 0.1, 0.9)
        S2 = S.set_depolarization(degree_pol=p2)
        assert_obj_shape(S2, dims)
        # S0 is kept and the polarized part is rescaled to the new DOP
        assert_close(obj_matrix(S2),
                     np.array([M[0], *(M[1:] * p2 / p["degree_pol"])]))

    def test_set_depolarization_number(self, dims, request):
        S, p = random_stokes(dims)
        S2 = S.set_depolarization(degree_pol=0.4)
        assert_obj_shape(S2, dims)
        assert_close(S2.parameters.degree_polarization(),
                     as_array(0.4, dims) * 1.0)
        assert_close(S2.parameters.intensity(), p["intensity"])
        assert_angle_close(S2.parameters.azimuth(), p["azimuth"])
        assert_close(S2.parameters.ellipticity_angle(), p["ellipticity"])

    def test_set_depolarization_degree_depol(self, dims, request):
        S, _ = random_stokes(dims)
        dd = rand(dims, 0.1, 0.9)
        S2 = S.set_depolarization(degree_pol=None, degree_depol=dd)
        assert_close(S2.parameters.degree_depolarization(), dd)

    def test_set_depolarization_ratio(self):
        S, _ = random_stokes((5, ))
        ratio = np.array([1, 0.5, 2])
        S2 = S.set_depolarization(degree_pol=0.6, ratio=ratio, keep=True)
        assert_close(S2.parameters.degree_polarization(), 0.6 * np.ones(5))
        # Each component is scaled proportionally to the ratio
        c = S2.M[1:] / S.M[1:]
        assert_close(c[1] / c[0], 0.5 * np.ones(5))
        assert_close(c[2] / c[0], 2 * np.ones(5))

    def test_set_depolarization_keep(self):
        S, p = random_stokes((5, ))
        M = S.M.copy()
        S.set_depolarization(degree_pol=0.5, keep=True)
        assert_close(S.M, M)
        S2 = S.set_depolarization(degree_pol=0.5, keep=False)
        assert S2 is S
        assert_close(S.parameters.degree_polarization(), 0.5 * np.ones(5))

    def test_set_depolarization_mismatch(self, dims_array):
        S, _ = random_stokes(dims_array)
        with pytest.raises(ValueError):
            S.set_depolarization(degree_pol=rand(BAD_SHAPE))

    def test_add_depolarization(self, dims):
        S, p = random_stokes(dims)
        S2 = S.add_depolarization(degree_pol=-0.2)
        assert_obj_shape(S2, dims)
        assert_close(S2.parameters.degree_polarization(),
                     p["degree_pol"] - 0.2)

    def test_add_depolarization_clip(self):
        S, _ = random_stokes((5, ))
        S2 = S.add_depolarization(degree_pol=2)
        assert_close(S2.parameters.degree_polarization(), np.ones(5))

    # global phase
    def test_add_global_phase(self, dims):
        gp = rand_angle(dims, 0, 180)
        S = Stokes().linear_light(azimuth=rand_angle(dims), global_phase=gp)
        phase = rand_angle(dims, 0, 180)
        S.add_global_phase(phase=phase)
        assert_obj_shape(S, dims)
        assert_close(S.parameters.global_phase(), gp + phase)

    def test_add_global_phase_number(self, dims):
        gp = rand_angle(dims, 0, 180)
        S = Stokes().linear_light(azimuth=rand_angle(dims), global_phase=gp)
        S.add_global_phase(phase=1)
        assert_obj_shape(S, dims)
        assert_close(S.parameters.global_phase(), gp + 1)

    def test_add_global_phase_0D_ND(self, dims_array):
        S = Stokes().linear_light(azimuth=0.3, global_phase=0.5)
        phase = rand_angle(dims_array)
        S.add_global_phase(phase=phase)
        assert_obj_shape(S, dims_array)
        assert_close(S.parameters.global_phase(), 0.5 + phase)

    def test_add_global_phase_unknown(self):
        S = Stokes().linear_light(azimuth=0.3)
        S.global_phase = None
        S.add_global_phase(phase=1)
        assert S.global_phase is None
        S.add_global_phase(phase=1, unknown_as_zero=True)
        assert_close(S.parameters.global_phase(), 1)

    def test_add_global_phase_keep(self):
        S = Stokes().linear_light(azimuth=rand_angle((5, )))
        S2 = S.add_global_phase(phase=1, keep=True)
        assert_close(S.parameters.global_phase(), np.zeros(5))
        assert_close(S2.parameters.global_phase(), np.ones(5))

    def test_add_global_phase_mismatch(self, dims_array):
        S, _ = random_stokes(dims_array)
        with pytest.raises(ValueError):
            S.add_global_phase(phase=rand(BAD_SHAPE))

    def test_set_global_phase(self, dims):
        S, _ = random_stokes(dims)
        phase = rand_angle(dims, 0, 360)
        S.set_global_phase(phase=phase)
        assert_obj_shape(S, dims)
        gp = S.parameters.global_phase()
        assert_param_shape(gp, dims)
        assert_close(gp, phase)

    def test_set_global_phase_number(self, dims):
        S, _ = random_stokes(dims)
        S.set_global_phase(phase=0.7)
        assert_close(S.parameters.global_phase(), as_array(0.7, dims) * 1.0)

    def test_set_global_phase_None(self):
        S, _ = random_stokes((3, ))
        S.set_global_phase(phase=None)
        assert S.global_phase is None
        assert np.all(np.isnan(S.parameters.global_phase()))

    def test_set_global_phase_keep(self):
        S, _ = random_stokes((5, ))
        S2 = S.set_global_phase(phase=1, keep=True)
        assert_close(S.parameters.global_phase(), np.zeros(5))
        assert_close(S2.parameters.global_phase(), np.ones(5))

    def test_set_global_phase_mismatch(self, dims_array):
        S, _ = random_stokes(dims_array)
        with pytest.raises(ValueError):
            S.set_global_phase(phase=rand(BAD_SHAPE))

    def test_remove_global_phase(self, dims):
        S = Stokes().linear_light(azimuth=rand_angle(dims),
                                  global_phase=rand_angle(dims, 10, 350))
        S.remove_global_phase()
        assert_obj_shape(S, dims)
        gp = S.parameters.global_phase()
        assert_param_shape(gp, dims)
        assert_close(gp, as_array(0.0, dims) * 1.0)

    def test_remove_global_phase_keep(self):
        S = Stokes().linear_light(azimuth=rand_angle((5, )), global_phase=1)
        S2 = S.remove_global_phase(keep=True)
        assert_close(S.parameters.global_phase(), np.ones(5))
        assert_close(S2.parameters.global_phase(), np.zeros(5))

    # rotate_to_azimuth
    def test_rotate_to_azimuth(self, dims):
        S, p = random_stokes(dims, depol=False)
        az = rand_angle(dims)
        S.rotate_to_azimuth(azimuth=az)
        assert_obj_shape(S, dims)
        assert_angle_close(S.parameters.azimuth(), az)
        assert_close(S.parameters.ellipticity_angle(), p["ellipticity"])
        assert_close(S.parameters.intensity(), p["intensity"])
        assert_close(S.parameters.degree_polarization(),
                     as_array(1.0, dims) * 1.0)

    def test_rotate_to_azimuth_depol(self, dims):
        S, p = random_stokes(dims)
        S.rotate_to_azimuth(azimuth=30 * degrees)
        assert_close(S.parameters.degree_polarization(), p["degree_pol"])
        assert_close(S.parameters.azimuth(), as_array(30 * degrees, dims) * 1.0)
        assert_close(S.parameters.ellipticity_angle(), p["ellipticity"])
        assert_close(S.parameters.intensity(), p["intensity"])

    @pytest.mark.parametrize("text, angle", [("X", 0), ("Y", 90),
                                             ("-X", 180), ("-Y", 270)])
    def test_rotate_to_azimuth_str(self, text, angle):
        S = Stokes().linear_light(azimuth=10 * degrees)
        S.rotate_to_azimuth(azimuth=text)
        S0 = Stokes().linear_light(azimuth=angle * degrees)
        assert_close(S.M, S0.M)

    def test_rotate_to_azimuth_mismatch(self, dims_array):
        S, _ = random_stokes(dims_array)
        with pytest.raises(ValueError):
            S.rotate_to_azimuth(azimuth=rand(BAD_SHAPE))

    # Documented but not implemented methods
    def test_reciprocal(self, dims):
        S, _ = random_stokes(dims)
        M = S.M.copy()
        S.reciprocal()
        assert_close(S.M, np.array([M[0], M[1], -M[2], -M[3]]))

    def test_orthogonal(self, dims):
        S, _ = random_stokes(dims)
        M = S.M.copy()
        S2 = S.orthogonal(keep=True)
        assert_close(S2.M, np.array([M[0], -M[1], -M[2], -M[3]]))

    def test_reciprocal_keep_phase_name(self, dims):
        S, _ = random_stokes(dims, depol=False)
        gp = rand(dims, 0, 1)
        S.set_global_phase(gp)
        S.name = "S"
        M = S.M.copy()
        S2 = S.reciprocal(keep=True)
        assert_close(S.M, M)
        assert_obj_shape(S2, dims)
        assert_close(as_array(S2.parameters.global_phase(), dims), as_array(gp, dims))
        assert S2.name == "Reciprocal of S"
        assert S.reciprocal(keep=True, change_name=False).name == "S"
        # Same as the Jones reciprocal
        E = Jones_vector().from_Stokes(S)
        assert_close(Stokes().from_Jones(E.reciprocal()).M, S2.M)
        # Twice is the identity
        assert_close(S2.reciprocal().M, M)

    def test_orthogonal_properties(self, dims):
        S, _ = random_stokes(dims)
        S.name = "S"
        S2 = S.orthogonal(keep=True)
        assert_obj_shape(S2, dims)
        assert_close(S2.parameters.intensity(), S.parameters.intensity())
        assert_close(S2.parameters.degree_polarization(),
                     S.parameters.degree_polarization())
        assert S2.name == "Orthogonal of S"
        # The sum of a state and its orthogonal is totally depolarized
        assert np.all(Stokes().from_matrix(S.M + S2.M).checks.is_totally_depolarized())

    def test_orthogonal_Jones(self):
        E = Jones_vector().general_azimuth_ellipticity(azimuth=0.4, ellipticity=0.2)
        S = Stokes().from_Jones(E).orthogonal()
        assert_close(S.M, Stokes().from_Jones(E.orthogonal(keep=True)).M)


################################################################################
# Parameters
################################################################################


class TestParameters:

    def test_matrix(self, dims):
        S, _ = random_stokes(dims)
        M = S.parameters.matrix()
        assert_close(M, S.M if not is_nd(dims) else obj_matrix(S))

    def test_matrix_shape(self):
        S, _ = random_stokes((12, ))
        M = S.parameters.matrix(shape=(3, 4))
        assert M.shape == (4, 3, 4)

    def test_components(self, dims):
        S, _ = random_stokes(dims)
        comps = S.parameters.components()
        exp = obj_matrix(S)
        for ind, c in enumerate(comps):
            assert_param_shape(c, dims)
            assert_close(c, exp[ind])

    def test_components_out_number_false(self):
        S, _ = random_stokes(None)
        comps = S.parameters.components(out_number=False)
        assert np.shape(comps[0]) == (1, )

    def test_components_shape(self):
        S, _ = random_stokes((12, ))
        comps = S.parameters.components(shape=(3, 4))
        assert np.shape(comps[0]) == (3, 4)
        S2, _ = random_stokes((3, 4))
        comps = S.parameters.components(shape_like=S2)
        assert np.shape(comps[3]) == (3, 4)

    def test_intensity(self, dims):
        S, p = random_stokes(dims)
        I = S.parameters.intensity()
        assert_param_shape(I, dims)
        assert_close(I, p["intensity"])

    def test_intensity_out_number_false(self):
        S, _ = random_stokes(None)
        assert np.shape(S.parameters.intensity(out_number=False)) == (1, )

    def test_irradiance(self, dims):
        S, p = random_stokes(dims)
        n = 1.5
        Irr = S.parameters.irradiance(n=n)
        assert_param_shape(Irr, dims)
        assert_close(Irr, n / (2 * eta) * p["intensity"])

    def test_norm(self, dims, request):
        S, p = random_stokes(dims)
        n = S.parameters.norm()
        assert_param_shape(n, dims)
        assert_close(n, p["intensity"] * np.sqrt(1 + p["degree_pol"]**2))

    def test_degree_polarization(self, dims):
        S, p = random_stokes(dims)
        d = S.parameters.degree_polarization()
        assert_param_shape(d, dims)
        assert_close(d, p["degree_pol"])

    def test_degree_polarization_zero_intensity(self):
        S = Stokes().from_components((np.array([0, 1]), 0, 0, 0))
        d = S.parameters.degree_polarization()
        assert np.isnan(d[0]) and d[1] == 0
        d = S.parameters.degree_polarization(use_nan=False)
        assert_close(d, np.zeros(2))

    def test_degree_depolarization(self, dims):
        S, p = random_stokes(dims)
        d = S.parameters.degree_depolarization()
        assert_param_shape(d, dims)
        assert_close(d, np.sqrt(1 - p["degree_pol"]**2))

    def test_degree_linear_polarization(self, dims):
        S, p = random_stokes(dims)
        d = S.parameters.degree_linear_polarization()
        assert_param_shape(d, dims)
        assert_close(d, p["degree_pol"] * np.cos(2 * p["ellipticity"]))

    def test_degree_circular_polarization(self, dims):
        S, p = random_stokes(dims)
        d = S.parameters.degree_circular_polarization()
        assert_param_shape(d, dims)
        assert_close(d, p["degree_pol"] * np.abs(np.sin(2 * p["ellipticity"])))

    def test_amplitudes(self, dims):
        S, p = random_stokes(dims)
        E0x, E0y = S.parameters.amplitudes()
        assert_param_shape(E0x, dims)
        assert_param_shape(E0y, dims)
        # Amplitudes of the polarized part: Ip * (1 +- cos(2 el) cos(2 az)) / 2
        Ip = p["intensity"] * p["degree_pol"]
        c = np.cos(2 * p["ellipticity"]) * np.cos(2 * p["azimuth"])
        assert_close(E0x, np.sqrt(Ip * (1 + c) / 2))
        assert_close(E0y, np.sqrt(Ip * (1 - c) / 2))

    def test_amplitudes_Ez_unpol(self, dims):
        S, p = random_stokes(dims)
        E0x, E0y, E0z, E0u = S.parameters.amplitudes(give_Ez=True,
                                                     give_unpol=True)
        assert_param_shape(E0z, dims)
        assert_param_shape(E0u, dims)
        assert_close(E0z, np.zeros_like(E0x))
        assert_close(E0u, np.sqrt((1 - p["degree_pol"]) * p["intensity"]))

    def test_amplitudes_shape(self):
        S, _ = random_stokes((12, ))
        E0x, E0y = S.parameters.amplitudes(shape=(3, 4))
        assert np.shape(E0x) == (3, 4)

    def test_alpha_delay(self, dims):
        alpha, delay = rand_angle(dims, 1, 89), rand_angle(dims, 1, 359)
        pol = rand(dims, 0.3, 0.9)
        S = Stokes().general_charac_angles(alpha=alpha, delay=delay,
                                           degree_pol=pol)
        a, d = S.parameters.charac_angles()
        assert_param_shape(a, dims)
        assert_param_shape(d, dims)
        assert_close(a, alpha)
        assert_close(d, delay)
        assert_close(S.parameters.alpha(), alpha)
        assert_close(S.parameters.delay(), delay)
        assert_close(S.parameters.delta(), delay)

    def test_azimuth_ellipticity(self, dims):
        S, p = random_stokes(dims)
        az, el = S.parameters.azimuth_ellipticity()
        assert_param_shape(az, dims)
        assert_param_shape(el, dims)
        assert_close(az, p["azimuth"])
        assert_close(el, p["ellipticity"])
        assert_close(S.parameters.azimuth(), p["azimuth"])
        assert_close(S.parameters.ellipticity_angle(), p["ellipticity"])

    def test_azimuth_special(self):
        S = Stokes().linear_light(azimuth=np.array([0, 45, 90, 135]) *
                                  degrees)
        assert_close(S.parameters.azimuth(),
                     np.array([0, 45, 90, 135]) * degrees)

    def test_azimuth_unpolarized(self):
        S = Stokes().from_components((1, 0, 0, 0))
        assert np.isnan(S.parameters.azimuth())
        assert S.parameters.azimuth(use_nan=False) == 0

    def test_ellipticity_param(self, dims):
        S, p = random_stokes(dims)
        e = S.parameters.ellipticity_param()
        assert_param_shape(e, dims)
        assert_close(e, np.tan(p["ellipticity"]))

    def test_eccentricity(self, dims):
        S, p = random_stokes(dims)
        e = S.parameters.eccentricity()
        assert_param_shape(e, dims)
        assert_close(e, np.sqrt(1 - np.tan(p["ellipticity"])**2))

    def test_ellipse_axes(self, dims):
        S, p = random_stokes(dims, depol=False)
        a, b = S.parameters.ellipse_axes()
        assert_param_shape(a, dims)
        assert_param_shape(b, dims)
        A = np.sqrt(p["intensity"])
        assert_close(a, A * np.cos(p["ellipticity"]))
        assert_close(b, A * np.abs(np.sin(p["ellipticity"])))

    def test_global_phase(self, dims):
        gp = rand_angle(dims, 0, 360)
        S = Stokes().linear_light(azimuth=rand_angle(dims), global_phase=gp)
        g = S.parameters.global_phase()
        assert_param_shape(g, dims)
        assert_close(g, gp)

    def test_global_phase_unknown(self, dims):
        S, _ = random_stokes(dims)
        S.global_phase = None
        g = S.parameters.global_phase()
        assert_param_shape(g, dims)
        assert np.all(np.isnan(g))
        g = S.parameters.global_phase(give_nan=False)
        assert_close(g, as_array(0.0, dims) * 1.0)

    def test_polarized_unpolarized(self, dims):
        S, p = random_stokes(dims)
        Sp, Su = S.parameters.polarized_unpolarized()
        assert_obj_shape(Sp, dims)
        assert_obj_shape(Su, dims)
        I, P = p["intensity"], p["degree_pol"]
        Sp0 = Stokes().general_azimuth_ellipticity(
            azimuth=p["azimuth"], ellipticity=p["ellipticity"], intensity=I * P)
        assert_close(obj_matrix(Sp), obj_matrix(Sp0))
        zero = np.zeros_like(as_array(I, dims) * 1.0)
        assert_close(obj_matrix(Su),
                     np.array([(1 - P) * I + zero, zero, zero, zero]))

    def test_get_all(self, dims):
        S, _ = random_stokes(dims)
        d = S.parameters.get_all()
        assert isinstance(d, dict)
        for key in ("intensity", "degree_pol", "azimuth", "norm"):
            assert key in d

    def test_verbose(self, capsys):
        S, _ = random_stokes((3, ))
        S.parameters.intensity(verbose=True)
        assert len(capsys.readouterr().out) > 0
        S.parameters.degree_polarization(verbose=True)
        assert len(capsys.readouterr().out) > 0

    def test_density_deprecated(self, capsys):
        S = Stokes().Fibonacci_spiral(N=20)
        with pytest.warns(DeprecationWarning):
            res = S.parameters.density(sampling=10 * degrees)
        assert capsys.readouterr().out == ""
        assert isinstance(res, list)


################################################################################
# Checks
################################################################################


class TestChecks:

    def test_is_physical(self, dims, request):
        S, _ = random_stokes(dims)
        cond = S.checks.is_physical()
        assert_param_shape(cond, dims)
        assert np.all(cond)

    def test_is_physical_false(self, dims, request):
        one = as_array(1.0, dims) * 1.0
        S = Stokes().from_components((one, 0.9 * one, 0.9 * one, 0 * one))
        cond = S.checks.is_physical()
        assert_param_shape(cond, dims)
        assert not np.any(cond)
        S = Stokes().from_components((-one, 0 * one, 0 * one, 0 * one))
        assert not np.any(S.checks.is_physical())

    def test_is_physical_give_all(self):
        S = Stokes().from_components((np.array([1, -1, 1]), 0,
                                      np.array([0, 0, 1.5]), 0))
        cond, d = S.checks.is_physical(give_all=True)
        assert_close(cond, np.array([True, False, False]))
        assert_close(d["cond2"], np.array([True, False, True]))
        assert_close(d["cond3"], np.array([True, True, False]))

    def test_is_linear(self, dims):
        S = Stokes().linear_light(azimuth=rand_angle(dims),
                                  degree_pol=rand(dims, 0.2, 1))
        cond = S.checks.is_linear()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        S = Stokes().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, 10, 40))
        assert not np.any(S.checks.is_linear())

    def test_is_linear_unpolarized(self):
        S = Stokes().from_components((1, 0, 0, 0))
        assert np.isnan(S.checks.is_linear())
        assert S.checks.is_linear(use_nan=False) == False

    def test_is_circular(self, dims):
        S = Stokes().circular_light(intensity=rand(dims, 0.5, 2),
                                    degree_pol=rand(dims, 0.2, 1))
        cond = S.checks.is_circular()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        S = Stokes().linear_light(azimuth=rand_angle(dims))
        assert not np.any(S.checks.is_circular())

    def test_is_right_handed(self, dims):
        S = Stokes().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, 5, 45),
            degree_pol=rand(dims, 0.2, 1))
        cond = S.checks.is_right_handed()
        assert_param_shape(cond, dims)
        assert np.all(cond == 1)
        S = Stokes().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, -45, -5))
        assert np.all(S.checks.is_right_handed() == 0)

    def test_is_right_handed_undefined(self):
        S = Stokes().from_components((np.ones(2), np.array([1, 0]), 0, 0))
        cond = S.checks.is_right_handed()
        assert np.all(np.isnan(cond))

    def test_is_left_handed(self, dims):
        S = Stokes().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, -45, -5),
            degree_pol=rand(dims, 0.2, 1))
        cond = S.checks.is_left_handed()
        assert_param_shape(cond, dims)
        assert np.all(cond == 1)
        S = Stokes().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, 5, 45))
        assert np.all(S.checks.is_left_handed() == 0)

    def test_is_left_handed_undefined(self):
        S = Stokes().from_components((np.ones(2), np.array([1, 0]), 0, 0))
        cond = S.checks.is_left_handed()
        assert np.all(np.isnan(cond))

    def test_is_polarized(self, dims):
        S, _ = random_stokes(dims)
        cond = S.checks.is_polarized()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        S = Stokes().general_azimuth_ellipticity(azimuth=rand_angle(dims),
                                                 degree_pol=0)
        assert not np.any(S.checks.is_polarized())

    def test_is_totally_polarized(self, dims):
        S, _ = random_stokes(dims, depol=False)
        cond = S.checks.is_totally_polarized()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        S, _ = random_stokes(dims)
        assert not np.any(S.checks.is_totally_polarized())

    def test_is_depolarized(self, dims):
        S, _ = random_stokes(dims)
        cond = S.checks.is_depolarized()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        S, _ = random_stokes(dims, depol=False)
        assert not np.any(S.checks.is_depolarized())

    def test_is_totally_depolarized(self, dims):
        S = Stokes().general_azimuth_ellipticity(azimuth=rand_angle(dims),
                                                 degree_pol=0)
        cond = S.checks.is_totally_depolarized()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        S, _ = random_stokes(dims)
        assert not np.any(S.checks.is_totally_depolarized())

    def test_checks_shape(self):
        S, _ = random_stokes((12, ))
        assert np.shape(S.checks.is_polarized(shape=(3, 4))) == (3, 4)
        assert np.shape(S.checks.is_linear(shape=(3, 4))) == (3, 4)
        S2, _ = random_stokes((3, 4))
        assert np.shape(S.checks.is_physical(shape_like=S2)) == (3, 4)

    def test_checks_out_number_false(self):
        S, _ = random_stokes(None)
        assert np.shape(S.checks.is_polarized(out_number=False)) == (1, )
        assert np.shape(S.checks.is_linear(out_number=False)) == (1, )

    def test_verbose(self, capsys):
        S, _ = random_stokes((3, ))
        S.checks.is_linear(verbose=True)
        assert len(capsys.readouterr().out) > 0

    def test_get_all(self):
        S, _ = random_stokes((3, ))
        d = S.checks.get_all()
        assert isinstance(d, dict)
        assert "is_physical" in d


################################################################################
# Analysis
################################################################################


class TestAnalysis:

    def test_filter_physical_conditions(self, dims):
        S, p = random_stokes(dims, depol=False)
        M = obj_matrix(S)
        S.from_matrix(M * np.array([1, 1.5, 1.5, 1.5]).reshape(
            [4] + [1] * (M.ndim - 1)))
        S.analysis.filter_physical_conditions()
        assert_obj_shape(S, dims)
        cond = S.checks.is_physical()
        assert np.all(cond)
        assert_close(obj_matrix(S), M)

    def test_filter_physical_conditions_some(self):
        M = Stokes().general_azimuth_ellipticity(
            azimuth=rand_angle((4, )), ellipticity=rand_angle((4, ), -40,
                                                              40)).M.copy()
        M[1:, :2] *= 2
        M[0, 3] *= -1
        S = Stokes().from_matrix(M)
        S2 = S.analysis.filter_physical_conditions(keep=True)
        assert_close(S.M, M)
        cond = S2.checks.is_physical()
        assert np.all(cond)
        assert_close(S2.parameters.degree_polarization(), np.ones(4))
        assert_close(S2.M[0], np.abs(M[0]))

    def test_filter_physical_conditions_physical(self, dims):
        S, _ = random_stokes(dims)
        M = S.M.copy()
        S.analysis.filter_physical_conditions()
        assert_close(S.M, M)

    def test_density(self):
        S = Stokes().Fibonacci_spiral(N=30)
        dens = S.analysis.density(sampling=10 * degrees)[0]
        assert dens.ndim == 2

    def test_density_uniform(self):
        # Uniformly distributed states: density ~ N / (4 pi) points / sr
        N = 2000
        S = Stokes().Fibonacci_spiral(N=N)
        dens = S.analysis.density(radius=0.3, sampling=5 * degrees)[0]
        assert_close(np.median(dens), N / (4 * np.pi), tol=0.1 * N / (4 * np.pi))

    def test_density_single_state(self):
        # One state: the maximum is one point in the cap of solid angle pi r^2
        S = Stokes().linear_light(azimuth=0)
        dens = S.analysis.density(radius=0.2, sampling=5 * degrees)[0]
        assert_close(dens.max(), 1 / (np.pi * 0.2**2))
        assert np.all(np.isfinite(dens))

    def test_density_partially_polarized(self):
        # Partially polarized states are projected onto the sphere; the object is not modified
        S = Stokes().linear_light(azimuth=0, degree_pol=0.5)
        M = S.M.copy()
        dens = S.analysis.density(radius=0.2, sampling=5 * degrees)[0]
        assert_close(dens.max(), 1 / (np.pi * 0.2**2))
        assert_close(S.M, M)

    def test_density_coor(self):
        S = Stokes().Fibonacci_spiral(N=30)
        res = S.analysis.density(sampling=10 * degrees, return_coor=True)
        assert len(res) == 4
        x, y, z = res[1:]
        assert_close(x**2 + y**2 + z**2, np.ones_like(x))

    def test_existence(self):
        S = Stokes().linear_light(azimuth=0)
        ex = S.analysis.existence(radius=0.2, sampling=10 * degrees)[0]
        assert ex.ndim == 2
        assert np.any(ex == 1)
        assert np.any(ex == 0)


################################################################################
# Drawing
################################################################################


class TestDrawing:

    @pytest.mark.parametrize("shape", [None, (3, )])
    def test_draw_ellipse(self, shape):
        S, _ = random_stokes(shape)
        ax, fig = S.draw_ellipse()
        assert fig is not None

    def test_draw_poincare(self):
        S, _ = random_stokes((4, ))
        fig = S.draw_poincare()
        assert fig is not None


################################################################################
# Errors found running the documentation notebooks
################################################################################


def test_azimuth_out_number_false_0D():
    S = Stokes().linear_light(azimuth=0.3)
    az = S.parameters.azimuth(out_number=False)
    assert isinstance(az, np.ndarray) and az.size == 1
    assert isinstance(S.parameters.azimuth(), float)


def test_draw_poincare_0D_and_2D_subplots():
    pytest.importorskip("plotly")
    S = Stokes().linear_light(azimuth=0)
    S.draw_poincare(show_fig=False)
    az = np.linspace(0, 179 * degrees, 19)
    el = np.linspace(0, 44 * degrees, 5)
    AZ, EL = np.meshgrid(az, el)
    S = Stokes().general_azimuth_ellipticity(amplitude=2, azimuth=AZ,
                                             ellipticity=EL)
    S.draw_poincare(show_fig=False, subplots=True)
