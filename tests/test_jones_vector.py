# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the Jones_vector class (py_pol.jones_vector)."""

import numpy as np
import pytest

from py_pol import degrees, eta
from py_pol.jones_vector import Jones_vector, create_Jones_vectors
from py_pol.stokes import Stokes

from conftest import (BAD_SHAPE, as_array, assert_angle_close, assert_close,
                      assert_obj_shape, assert_param_shape, obj_matrix, rand,
                      rand_angle, size_of)


################################################################################
# Auxiliar functions
################################################################################


def random_vector(shape, intensity=True):
    """Random general Jones vector of the given shape (created with py_pol) and
    the parameters used to create it."""
    az = rand_angle(shape, 0, 180)
    el = rand_angle(shape, -44, 44)
    I = rand(shape, 0.5, 2) if intensity else 1
    gp = rand_angle(shape, 0, 360)
    J = Jones_vector("J").general_azimuth_ellipticity(
        azimuth=az, ellipticity=el, intensity=I, global_phase=gp)
    return J, dict(azimuth=az, ellipticity=el, intensity=I, global_phase=gp)


################################################################################
# Creation
################################################################################


class TestCreation:

    def test_init(self):
        J = Jones_vector("name")
        assert J.name == "name"
        assert J.type == "Jones_vector"

    def test_create_Jones_vectors(self):
        J = create_Jones_vectors("E")
        assert isinstance(J, Jones_vector)
        J1, J2 = create_Jones_vectors(("A", "B"))
        assert (J1.name, J2.name) == ("A", "B")
        Js = create_Jones_vectors(N=3)
        assert len(Js) == 3

    # from_components
    def test_from_components(self, dims):
        Ex = rand(dims) + 1j * rand(dims)
        Ey = rand(dims) + 1j * rand(dims)
        J = Jones_vector().from_components(Ex, Ey)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), np.array([Ex, Ey]))

    def test_from_components_tuple(self, dims):
        Ex, Ey = rand(dims), rand(dims)
        J = Jones_vector().from_components((Ex, Ey))
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), np.array([Ex, Ey]))

    def test_from_components_global_phase(self, dims):
        Ex, Ey, gp = rand(dims), rand(dims), rand_angle(dims, 0, 360)
        J = Jones_vector().from_components(Ex, Ey, global_phase=gp)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), np.array([Ex, Ey]) * np.exp(1j * gp))

    def test_from_components_mixed(self, dims_array):
        Ex = rand(dims_array)
        J = Jones_vector().from_components(Ex, 0.5)
        assert_obj_shape(J, dims_array)
        assert_close(obj_matrix(J), np.array([Ex, as_array(0.5, dims_array)]))

    def test_from_components_length(self):
        J = Jones_vector().from_components(1, 2, length=6)
        assert_obj_shape(J, (6, ))
        assert_close(J.M, np.array([np.ones(6), 2 * np.ones(6)]))

    def test_from_components_shape(self):
        Ex = rand((12, ))
        J = Jones_vector().from_components(Ex, Ex, shape=(3, 4))
        assert_obj_shape(J, (3, 4))
        J2 = Jones_vector().from_components(Ex, Ex, shape_like=J)
        assert_obj_shape(J2, (3, 4))

    def test_from_components_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_vector().from_components(rand(dims_array), rand(BAD_SHAPE))

    # from_matrix
    def test_from_matrix(self, dims):
        M = rand((2, ) if dims is None else (2, ) + dims) + 0j
        J = Jones_vector().from_matrix(M)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), M)

    def test_from_matrix_transposed(self):
        M = rand((5, 2))
        J = Jones_vector().from_matrix(M)
        assert_obj_shape(J, (5, ))
        assert_close(J.M, M.T)

    def test_from_matrix_wrong(self):
        with pytest.raises(ValueError):
            Jones_vector().from_matrix(np.ones((3, 3)))
        with pytest.raises(ValueError):
            Jones_vector().from_matrix(np.ones(3))

    # from_list
    def test_from_list(self):
        vecs = [rand((2, )) for _ in range(4)]
        J = Jones_vector().from_list(vecs)
        assert_obj_shape(J, (4, ))
        assert_close(J.M, np.array(vecs).T)

    # linear_light
    def test_linear_light(self, dims):
        az, I, gp = rand_angle(dims), rand(dims, 0.5, 2), rand_angle(dims, 0, 360)
        J = Jones_vector().linear_light(azimuth=az, intensity=I,
                                        global_phase=gp)
        assert_obj_shape(J, dims)
        A = np.sqrt(I) * np.exp(1j * gp)
        assert_close(obj_matrix(J), np.array([A * np.cos(az), A * np.sin(az)]))

    def test_linear_light_amplitude(self, dims):
        az, A = rand_angle(dims), rand(dims, 0.5, 2)
        J = Jones_vector().linear_light(azimuth=az, amplitude=A, intensity=10)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), np.array([A * np.cos(az), A * np.sin(az)]))

    def test_linear_light_mixed(self, dims_array):
        az = rand_angle(dims_array)
        J = Jones_vector().linear_light(azimuth=az, intensity=2)
        assert_obj_shape(J, dims_array)
        assert_close(obj_matrix(J),
                     np.sqrt(2) * np.array([np.cos(az), np.sin(az)]))
        I = rand(dims_array, 0.5, 2)
        J = Jones_vector().linear_light(azimuth=30 * degrees, intensity=I)
        assert_obj_shape(J, dims_array)
        assert_close(obj_matrix(J), np.array([np.sqrt(I) * np.cos(30 * degrees),
                                              np.sqrt(I) * np.sin(30 * degrees)]))

    def test_linear_light_length(self):
        J = Jones_vector().linear_light(azimuth=45 * degrees, length=4)
        assert_obj_shape(J, (4, ))

    def test_linear_light_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_vector().linear_light(azimuth=rand(dims_array),
                                        intensity=rand(BAD_SHAPE))

    # circular_light
    @pytest.mark.parametrize("kind, sign", [("d", 1), ("r", 1), ("right", 1),
                                            ("l", -1), ("left", -1)])
    def test_circular_light_kind(self, kind, sign):
        J = Jones_vector().circular_light(kind=kind)
        assert_close(J.M[:, 0], np.array([1, sign * 1j]) / np.sqrt(2))

    def test_circular_light(self, dims):
        I, gp = rand(dims, 0.5, 2), rand_angle(dims, 0, 360)
        J = Jones_vector().circular_light(kind="l", intensity=I,
                                          global_phase=gp)
        assert_obj_shape(J, dims)
        A = np.sqrt(I / 2) * np.exp(1j * gp)
        assert_close(obj_matrix(J), np.array([A, -1j * A]))

    def test_circular_light_amplitude(self, dims):
        A = rand(dims, 0.5, 2)
        J = Jones_vector().circular_light(amplitude=A)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), np.array([A, 1j * A]) / np.sqrt(2))

    def test_circular_light_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_vector().circular_light(intensity=rand(dims_array),
                                          global_phase=rand(BAD_SHAPE))

    # elliptical_light
    def test_elliptical_light(self, dims):
        a, b = rand(dims, 1, 2), rand(dims, 0, 1)
        az, gp = rand_angle(dims), rand_angle(dims, 0, 360)
        J = Jones_vector().elliptical_light(a=a, b=b, azimuth=az,
                                            global_phase=gp)
        assert_obj_shape(J, dims)
        c, s = np.cos(az), np.sin(az)
        expected = np.array([a * c - 1j * b * s, a * s + 1j * b * c])
        assert_close(obj_matrix(J), expected * np.exp(1j * gp))

    def test_elliptical_light_left(self, dims):
        a, b = rand(dims, 1, 2), rand(dims, 0, 1)
        J = Jones_vector().elliptical_light(a=a, b=b, kind="l")
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), np.array([a, -1j * b]))

    def test_elliptical_light_mixed(self, dims_array):
        az = rand_angle(dims_array)
        J = Jones_vector().elliptical_light(a=2, b=1, azimuth=az)
        assert_obj_shape(J, dims_array)
        c, s = np.cos(az), np.sin(az)
        assert_close(obj_matrix(J), np.array([2 * c - 1j * s, 2 * s + 1j * c]))

    def test_elliptical_light_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_vector().elliptical_light(a=rand(dims_array),
                                            b=rand(BAD_SHAPE))

    # general_azimuth_ellipticity
    def test_general_azimuth_ellipticity(self, dims):
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        I, gp = rand(dims, 0.5, 2), rand_angle(dims, 0, 360)
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=az, ellipticity=el, intensity=I, global_phase=gp)
        assert_obj_shape(J, dims)
        # Gil & Ossikovski, p. 137
        A = np.sqrt(I) * np.exp(1j * gp)
        assert_close(obj_matrix(J), A * np.array([
            np.cos(el) * np.cos(az) - 1j * np.sin(el) * np.sin(az),
            np.cos(el) * np.sin(az) + 1j * np.sin(el) * np.cos(az)
        ]))

    def test_general_azimuth_ellipticity_amplitude(self, dims):
        az, el, A = rand_angle(dims), rand_angle(dims, -45, 45), rand(dims)
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=az, ellipticity=el, amplitude=A)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), A * np.array([
            np.cos(el) * np.cos(az) - 1j * np.sin(el) * np.sin(az),
            np.cos(el) * np.sin(az) + 1j * np.sin(el) * np.cos(az)
        ]))

    def test_general_azimuth_ellipticity_mixed(self, dims_array):
        el = rand_angle(dims_array, -45, 45)
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=20 * degrees, ellipticity=el, intensity=3)
        assert_obj_shape(J, dims_array)
        az = 20 * degrees
        assert_close(obj_matrix(J), np.sqrt(3) * np.array([
            np.cos(el) * np.cos(az) - 1j * np.sin(el) * np.sin(az),
            np.cos(el) * np.sin(az) + 1j * np.sin(el) * np.cos(az)
        ]))

    def test_general_charac_angles_force_limits_0D(self):
        J = Jones_vector().general_charac_angles(alpha=0.3, delay=0.7,
                                                 force_limits=True)
        J0 = Jones_vector().general_charac_angles(alpha=0.3, delay=0.7)
        assert_obj_shape(J, None)
        assert_close(J.M, J0.M)
        J = Jones_vector().general_charac_angles(alpha=0.3,
                                                 delay=0.7 + 2 * np.pi,
                                                 force_limits=True)
        assert_obj_shape(J, None)
        assert_close(J.M, J0.M)

    def test_general_azimuth_ellipticity_force_limits(self):
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=200 * degrees, ellipticity=10 * degrees,
            force_limits=True)
        assert_angle_close(J.parameters.azimuth(), 20 * degrees)

    def test_general_azimuth_ellipticity_force_limits_ND(self, dims_array):
        az = rand_angle(dims_array, 180, 360)
        el = rand_angle(dims_array, -40, 40)
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=az, ellipticity=el, force_limits=True)
        assert_obj_shape(J, dims_array)
        assert_close(J.parameters.azimuth(), az - np.pi)

    def test_general_azimuth_ellipticity_force_limits_mixed(self, dims_array):
        az = rand_angle(dims_array, 180, 360)
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=az, ellipticity=10 * degrees, force_limits=True)
        assert_obj_shape(J, dims_array)
        assert_close(J.parameters.azimuth(), az - np.pi)

    def test_general_azimuth_ellipticity_nan_azimuth_circular(self, dims):
        # Circular light: the azimuth is undefined (NaN) and is set to 0
        az = as_array(np.nan, dims) * 1.0 if dims else np.nan
        el = 45 * degrees * (np.sign(rand(dims, -1, 1)) if dims else 1)
        J = Jones_vector().general_azimuth_ellipticity(azimuth=az,
                                                       ellipticity=el)
        assert_obj_shape(J, dims)
        assert not np.any(np.isnan(J.M))
        assert_close(J.parameters.ellipticity_angle(), el)

    def test_general_azimuth_ellipticity_nan_azimuth_not_circular(self):
        # Not circular light: a NaN azimuth is not replaced
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=np.array([np.nan, 10 * degrees]),
            ellipticity=np.array([20 * degrees, 20 * degrees]))
        assert np.all(np.isnan(J.M[:, 0]))
        assert not np.any(np.isnan(J.M[:, 1]))

    def test_general_azimuth_ellipticity_nan_both(self, dims):
        az = as_array(np.nan, dims) * 1.0 if dims else np.nan
        with pytest.raises(ValueError):
            Jones_vector().general_azimuth_ellipticity(azimuth=az,
                                                       ellipticity=az)

    def test_general_azimuth_ellipticity_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_vector().general_azimuth_ellipticity(
                azimuth=rand(dims_array), ellipticity=rand(BAD_SHAPE))

    # general_charac_angles
    def test_general_charac_angles(self, dims):
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        I, gp = rand(dims, 0.5, 2), rand_angle(dims, 0, 360)
        J = Jones_vector().general_charac_angles(
            alpha=alpha, delay=delay, intensity=I, global_phase=gp)
        assert_obj_shape(J, dims)
        A = np.sqrt(I) * np.exp(1j * gp)
        assert_close(obj_matrix(J), np.array([
            A * np.cos(alpha) * np.exp(-0.5j * delay),
            A * np.sin(alpha) * np.exp(0.5j * delay)
        ]))

    def test_general_charac_angles_mixed(self, dims_array):
        delay = rand_angle(dims_array, 0, 360)
        J = Jones_vector().general_charac_angles(alpha=30 * degrees,
                                                 delay=delay)
        assert_obj_shape(J, dims_array)
        assert_close(obj_matrix(J), np.array([
            np.cos(30 * degrees) * np.exp(-0.5j * delay),
            np.sin(30 * degrees) * np.exp(0.5j * delay)
        ]))

    def test_general_charac_angles_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_vector().general_charac_angles(alpha=rand(dims_array),
                                                 delay=rand(BAD_SHAPE))

    # general
    def test_general_dispatch(self, dims):
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        J = Jones_vector().general(azimuth=az, ellipticity=el, intensity=2)
        J0 = Jones_vector().general_azimuth_ellipticity(
            azimuth=az, ellipticity=el, intensity=2)
        assert_obj_shape(J, dims)
        assert_close(J.M, J0.M)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        J = Jones_vector().general(alpha=alpha, delay=delay)
        J0 = Jones_vector().general_charac_angles(alpha=alpha, delay=delay)
        assert_obj_shape(J, dims)
        assert_close(J.M, J0.M)

    # from_Stokes
    def test_from_Stokes(self, dims):
        az, el = rand_angle(dims), rand_angle(dims, -44, 44)
        I = rand(dims, 0.5, 2)
        S = Stokes().general_azimuth_ellipticity(azimuth=az, ellipticity=el,
                                                 intensity=I)
        J = Jones_vector().from_Stokes(S)
        assert_obj_shape(J, dims)
        assert_angle_close(J.parameters.azimuth(), as_array(az, dims) if dims else az)
        assert_close(J.parameters.ellipticity_angle(), el)
        assert_close(J.parameters.intensity(), I)

    # from_distribution
    def test_from_distribution(self):
        t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
        E0x, E0y, delay = 1.5, 0.7, 60 * degrees
        Ex = E0x * np.cos(t)
        Ey = E0y * np.cos(t + delay)
        J = Jones_vector().from_distribution(Ex, Ey)
        E0x_p, E0y_p = J.parameters.amplitudes()
        assert_close(E0x_p, E0x, tol=1e-2)
        assert_close(E0y_p, E0y, tol=1e-2)
        assert_angle_close(J.parameters.delay(), delay, period=2 * np.pi,
                           tol=1e-2)

    # Fibonacci_spiral
    @pytest.mark.parametrize("N", [50, 51, np.int64(20)])
    def test_Fibonacci_spiral(self, N):
        J = Jones_vector().Fibonacci_spiral(N=N)
        Nint = int(N)
        assert_obj_shape(J, (Nint, ))
        assert_close(J.parameters.intensity(), np.ones(Nint))
        # All the states are different points of the Poincare sphere
        S = Stokes().from_Jones(J)
        _, S1, S2, S3 = S.parameters.components()
        points = np.round(np.array([S1, S2, S3]).T, 6)
        assert len(np.unique(points, axis=0)) == Nint

    def test_Fibonacci_spiral_intensity_phase(self):
        I, gp = rand((30, ), 0.5, 2), rand_angle((30, ), 0, 360)
        J = Jones_vector().Fibonacci_spiral(N=30, intensity=I,
                                            global_phase=gp)
        assert_obj_shape(J, (30, ))
        assert_close(J.parameters.intensity(), I)
        J0 = Jones_vector().Fibonacci_spiral(N=30, intensity=I)
        assert_close(J.M, J0.M * np.exp(1j * gp))

    @pytest.mark.parametrize(
        "N", [(4, 5), [7], np.array([20]), np.array([[3, 4]]), 2.5, 3.0])
    def test_Fibonacci_spiral_wrong_N(self, N):
        with pytest.raises(ValueError):
            Jones_vector().Fibonacci_spiral(N=N)


################################################################################
# Operations
################################################################################


class TestOperations:

    def test_add(self, dims):
        J1, _ = random_vector(dims)
        J2, _ = random_vector(dims)
        J3 = J1 + J2
        assert_obj_shape(J3, dims)
        assert_close(J3.M, J1.M + J2.M)

    def test_add_0D_ND(self, dims_array):
        J1, _ = random_vector(None)
        J2, _ = random_vector(dims_array)
        J3 = J1 + J2
        assert_obj_shape(J3, dims_array)
        assert_close(J3.M, J1.M + J2.M)

    def test_add_orthogonal_linear(self):
        J1 = Jones_vector().linear_light(azimuth=0)
        J2 = Jones_vector().linear_light(azimuth=90 * degrees)
        assert_close((J1 + J2).M, np.array([[1], [1]]))

    def test_sub(self, dims):
        J1, _ = random_vector(dims)
        J2, _ = random_vector(dims)
        J3 = J1 - J2
        assert_obj_shape(J3, dims)
        assert_close(J3.M, J1.M - J2.M)

    def test_add_wrong_type(self):
        J = Jones_vector().linear_light()
        S = Stokes().linear_light()
        with pytest.raises(ValueError):
            J + S

    @pytest.mark.parametrize("number", [2, 0.5, 1j, np.float64(3)])
    def test_mul_number(self, dims, number):
        J, _ = random_vector(dims)
        for J2 in (J * number, number * J):
            assert_obj_shape(J2, dims)
            assert_close(J2.M, J.M * number)

    def test_mul_array(self, dims_array):
        J, _ = random_vector(dims_array)
        a = rand(dims_array)
        for J2 in (J * a, a * J):
            assert_obj_shape(J2, dims_array)
            assert_close(J2.M, J.M * a.flatten())

    def test_mul_array_0D_object(self, dims_array):
        J, _ = random_vector(None)
        a = rand(dims_array)
        J2 = J * a
        assert_obj_shape(J2, dims_array)
        assert_close(J2.M, J.M * a.flatten())

    def test_mul_array_mismatch(self, dims_array):
        J, _ = random_vector(dims_array)
        with pytest.raises(ValueError):
            J * rand(BAD_SHAPE)

    def test_div(self, dims):
        J, _ = random_vector(dims)
        J2 = J / 2
        assert_obj_shape(J2, dims)
        assert_close(J2.M, J.M / 2)

    def test_div_array(self, dims_array):
        J, _ = random_vector(dims_array)
        a = rand(dims_array, 1, 2)
        J2 = J / a
        assert_obj_shape(J2, dims_array)
        assert_close(J2.M, J.M / a.flatten())

    def test_eq(self, dims):
        J, _ = random_vector(dims)
        cond = J == J.copy()
        assert np.all(cond)
        cond = J == (2 * J)
        assert not np.any(cond)
        assert not (J == 3)

    def test_getitem_1D(self):
        J, _ = random_vector((5, ))
        J2 = J[1:3]
        assert_obj_shape(J2, (2, ))
        assert_close(J2.M, J.M[:, 1:3])
        J3 = J[2]
        assert J3.size == 1
        assert_close(J3.M, J.M[:, 2:3])

    def test_getitem_ND(self):
        J, _ = random_vector((3, 4))
        M = obj_matrix(J)
        J2 = J[1, :]
        assert J2.size == 4
        assert_close(J2.M, M[:, 1, :])
        J3 = J[1, 2]
        assert J3.size == 1
        assert_close(J3.M[:, 0], M[:, 1, 2])

    def test_getitem_ND_bool(self):
        J, p = random_vector((3, 4))
        cond = p["azimuth"] > 90 * degrees
        J2 = J[cond]
        assert J2.size == np.sum(cond)
        assert_close(J2.M, obj_matrix(J)[:, cond])

    def test_setitem(self):
        J, _ = random_vector((5, ))
        J0 = Jones_vector().circular_light()
        J[2] = J0
        assert_close(J.M[:, 2], J0.M[:, 0])

    def test_setitem_ND(self):
        J, _ = random_vector((3, 4))
        J0 = Jones_vector().circular_light()
        J[1, 2] = J0
        assert_close(obj_matrix(J)[:, 1, 2], J0.M[:, 0])

    def test_iter_len(self):
        J, _ = random_vector((5, ))
        assert len(J) == 5
        elems = [j for j in J]
        assert len(elems) == 5
        for ind, j in enumerate(elems):
            assert_close(j.M[:, 0], J.M[:, ind])

    def test_repr(self, dims):
        J, _ = random_vector(dims)
        assert isinstance(repr(J), str)


################################################################################
# Manipulation
################################################################################


class TestManipulation:

    def test_rotate(self, dims):
        J, _ = random_vector(dims)
        Ex, Ey = obj_matrix(J)
        angle = rand_angle(dims, 0, 90)
        J.rotate(angle=angle)
        assert_obj_shape(J, dims)
        # Counterclockwise rotation: [[cos, -sin], [sin, cos]] @ E
        c, s = np.cos(angle), np.sin(angle)
        assert_close(obj_matrix(J), np.array([c * Ex - s * Ey, s * Ex + c * Ey]))

    def test_rotate_number(self, dims):
        J, _ = random_vector(dims)
        Ex, Ey = obj_matrix(J)
        J.rotate(angle=30 * degrees)
        assert_obj_shape(J, dims)
        c, s = np.cos(30 * degrees), np.sin(30 * degrees)
        assert_close(obj_matrix(J), np.array([c * Ex - s * Ey, s * Ex + c * Ey]))

    def test_rotate_0D_object_ND_angle(self, dims_array):
        J, _ = random_vector(None)
        Ex, Ey = J.M[:, 0]
        angle = rand_angle(dims_array)
        J.rotate(angle=angle)
        assert_obj_shape(J, dims_array)
        c, s = np.cos(angle), np.sin(angle)
        assert_close(obj_matrix(J), np.array([c * Ex - s * Ey, s * Ex + c * Ey]))

    def test_rotate_azimuth(self, dims):
        J, p = random_vector(dims)
        angle = rand_angle(dims, 0, 90)
        J.rotate(angle=angle)
        assert_angle_close(J.parameters.azimuth(), p["azimuth"] + angle)
        assert_close(J.parameters.ellipticity_angle(), p["ellipticity"])
        assert_close(J.parameters.intensity(), p["intensity"])

    def test_rotate_keep(self):
        J, _ = random_vector((5, ))
        M = J.M.copy()
        J2 = J.rotate(angle=10 * degrees, keep=True)
        assert_close(J.M, M)
        assert J2 is not J
        J3 = J.rotate(angle=10 * degrees, keep=False)
        assert J3 is J

    def test_rotate_mismatch(self, dims_array):
        J, _ = random_vector(dims_array)
        with pytest.raises(ValueError):
            J.rotate(angle=rand(BAD_SHAPE))

    def test_reciprocal(self, dims):
        J, _ = random_vector(dims)
        M = J.M.copy()
        J.reciprocal()
        assert_obj_shape(J, dims)
        assert_close(J.M, np.array([M[0], -M[1]]))

    def test_orthogonal_intensity(self, dims):
        J, _ = random_vector(dims)
        J2 = J.orthogonal(keep=True)
        assert_close(J2.parameters.intensity(), J.parameters.intensity())

    def test_orthogonal(self, dims):
        J, _ = random_vector(dims)
        J2 = J.orthogonal(keep=True)
        assert_obj_shape(J2, dims)
        inner = np.sum(np.conj(J.M) * J2.M, axis=0)
        assert_close(inner, np.zeros(J.size))

    def test_sum_all(self, dims):
        J, _ = random_vector(dims)
        J2 = J.sum(keep=True)
        assert J2.size == 1
        assert_close(J2.M[:, 0], np.sum(J.M, axis=1))

    def test_sum_axis(self):
        J, _ = random_vector((2, 3, 2))
        M = obj_matrix(J)
        J2 = J.sum(axis=1, keep=True)
        assert_obj_shape(J2, (2, 2))
        assert_close(obj_matrix(J2), np.sum(M, axis=2))
        J3 = J.sum(axis=(0, 2), keep=True)
        assert_obj_shape(J3, (3, ))
        assert_close(obj_matrix(J3), np.sum(M, axis=(1, 3)))

    def test_normalize(self, dims):
        J, p = random_vector(dims)
        az, el = J.parameters.azimuth_ellipticity()
        J.normalize()
        assert_obj_shape(J, dims)
        assert_close(J.parameters.intensity(), as_array(1.0, dims))
        assert_close(J.parameters.norm(), as_array(1.0, dims))
        # The polarization state does not change
        assert_close(J.parameters.azimuth(), az)
        assert_close(J.parameters.ellipticity_angle(), el)

    def test_normalize_keep(self):
        J, _ = random_vector((5, ))
        M = J.M.copy()
        J2 = J.normalize(keep=True)
        assert_close(J.M, M)
        assert_close(J2.parameters.intensity(), np.ones(5))

    def test_rotate_to_azimuth(self, dims):
        J, p = random_vector(dims)
        az = rand_angle(dims)
        J.rotate_to_azimuth(azimuth=az)
        assert_obj_shape(J, dims)
        assert_angle_close(J.parameters.azimuth(), az)
        assert_close(J.parameters.ellipticity_angle(), p["ellipticity"])
        assert_close(J.parameters.intensity(), p["intensity"])

    @pytest.mark.parametrize("text, angle", [("X", 0), ("Y", 90),
                                             ("-X", 180)])
    def test_rotate_to_azimuth_str(self, text, angle):
        J = Jones_vector().linear_light(azimuth=10 * degrees)
        J.rotate_to_azimuth(azimuth=text)
        assert_angle_close(J.parameters.azimuth(), angle * degrees)

    def test_remove_global_phase(self, dims):
        J, p = random_vector(dims)
        J.remove_global_phase()
        assert_obj_shape(J, dims)
        assert_close(np.imag(J.M[0]), np.zeros(J.size))
        assert np.all(np.real(J.M[0]) >= 0)
        J0 = Jones_vector().general_azimuth_ellipticity(
            azimuth=p["azimuth"], ellipticity=p["ellipticity"],
            intensity=p["intensity"])
        phase0 = J0.parameters.global_phase(shape=False, out_number=False)
        assert_close(J.M, J0.M * np.exp(-1j * phase0))

    def test_add_global_phase(self, dims):
        J, _ = random_vector(dims)
        M = obj_matrix(J)
        phase = rand_angle(dims, 0, 360)
        J.add_global_phase(phase=phase)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), M * np.exp(1j * phase))

    def test_add_global_phase_number(self, dims):
        J, _ = random_vector(dims)
        M = obj_matrix(J)
        J.add_global_phase(phase=1)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), M * np.exp(1j))

    def test_add_global_phase_mismatch(self, dims_array):
        J, _ = random_vector(dims_array)
        with pytest.raises(ValueError):
            J.add_global_phase(phase=rand(BAD_SHAPE))

    def test_set_global_phase(self, dims):
        J, _ = random_vector(dims)
        phase = rand_angle(dims, 0, 360)
        J.set_global_phase(phase=phase)
        assert_obj_shape(J, dims)
        assert_angle_close(J.parameters.global_phase(), phase,
                           period=2 * np.pi)

    def test_add_delay(self, dims):
        J, _ = random_vector(dims)
        M = obj_matrix(J)
        delay = rand_angle(dims, 0, 360)
        J.add_delay(delay=delay)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), np.array([M[0], M[1] * np.exp(1j * delay)]))


################################################################################
# Parameters
################################################################################


class TestParameters:

    def test_matrix(self, dims):
        J, _ = random_vector(dims)
        M = J.parameters.matrix()
        assert_close(M, J.M if dims is None else obj_matrix(J))

    def test_components(self, dims):
        J, p = random_vector(dims)
        Ex, Ey = J.parameters.components()
        assert_param_shape(Ex, dims)
        assert_param_shape(Ey, dims)
        E = J.M[:, 0] if dims is None else obj_matrix(J)
        assert_close(Ex, E[0])
        assert_close(Ey, E[1])

    def test_components_Ez(self, dims):
        J, _ = random_vector(dims)
        Ex, Ey, Ez = J.parameters.components(give_Ez=True)
        assert_param_shape(Ex, dims)
        assert_param_shape(Ey, dims)
        assert_param_shape(Ez, dims)
        assert_close(Ez, np.zeros_like(Ex))

    def test_components_out_number_false(self):
        J, _ = random_vector(None)
        Ex, Ey = J.parameters.components(out_number=False)
        assert np.shape(Ex) == (1, )
        Ex, Ey, Ez = J.parameters.components(out_number=False, give_Ez=True)
        assert np.shape(Ez) == (1, )

    def test_components_shape(self):
        J, _ = random_vector((12, ))
        Ex, Ey = J.parameters.components(shape=(3, 4))
        assert np.shape(Ex) == (3, 4)

    def test_amplitudes(self, dims):
        J, p = random_vector(dims)
        E0x, E0y = J.parameters.amplitudes()
        assert_param_shape(E0x, dims)
        Ex, Ey = J.parameters.components()
        assert_close(E0x, np.abs(Ex))
        assert_close(E0y, np.abs(Ey))

    def test_norm(self, dims):
        J, p = random_vector(dims)
        n = J.parameters.norm()
        assert_param_shape(n, dims)
        assert_close(n, np.sqrt(p["intensity"]))

    def test_intensity(self, dims):
        J, p = random_vector(dims)
        I = J.parameters.intensity()
        assert_param_shape(I, dims)
        assert_close(I, p["intensity"])

    def test_irradiance(self, dims):
        J, p = random_vector(dims)
        n = 1.5
        Irr = J.parameters.irradiance(n=n)
        assert_param_shape(Irr, dims)
        assert_close(Irr, n / (2 * eta) * p["intensity"])

    def test_charac_angles(self, dims):
        alpha, delay = rand_angle(dims, 1, 89), rand_angle(dims, 1, 359)
        J = Jones_vector().general_charac_angles(
            alpha=alpha, delay=delay, global_phase=rand_angle(dims, 0, 360))
        a, d = J.parameters.charac_angles()
        assert_param_shape(a, dims)
        assert_param_shape(d, dims)
        assert_close(a, alpha)
        assert_close(d, delay)
        assert_close(J.parameters.alpha(), alpha)
        assert_close(J.parameters.delay(), delay)
        assert_close(J.parameters.delta(), delay)

    def test_azimuth_ellipticity(self, dims):
        J, p = random_vector(dims)
        az, el = J.parameters.azimuth_ellipticity()
        assert_param_shape(az, dims)
        assert_param_shape(el, dims)
        assert_close(az, p["azimuth"])
        assert_close(el, p["ellipticity"])
        assert_close(J.parameters.azimuth(), p["azimuth"])
        assert_close(J.parameters.ellipticity_angle(), p["ellipticity"])

    def test_global_phase(self, dims):
        J, p = random_vector(dims)
        gp = J.parameters.global_phase()
        assert_param_shape(gp, dims)
        Ex, _ = J.parameters.components()
        assert_angle_close(gp, np.angle(Ex), period=2 * np.pi)

    def test_ellipse_axes(self, dims):
        J, p = random_vector(dims)
        a, b = J.parameters.ellipse_axes()
        assert_param_shape(a, dims)
        assert_param_shape(b, dims)
        A = np.sqrt(p["intensity"])
        assert_close(a, A * np.cos(p["ellipticity"]))
        assert_close(b, A * np.abs(np.sin(p["ellipticity"])))

    def test_ellipticity_param(self, dims):
        J, p = random_vector(dims)
        e = J.parameters.ellipticity_param()
        assert_param_shape(e, dims)
        assert_close(e, np.abs(np.tan(p["ellipticity"])))

    def test_eccentricity(self, dims):
        J, p = random_vector(dims)
        e = J.parameters.eccentricity()
        assert_param_shape(e, dims)
        assert_close(e, np.sqrt(1 - np.tan(p["ellipticity"])**2))

    def test_degree_circular_polarization(self, dims):
        J, p = random_vector(dims)
        d = J.parameters.degree_circular_polarization()
        assert_param_shape(d, dims)
        assert_close(d, np.sin(2 * p["ellipticity"]))

    def test_degree_linear_polarization(self, dims):
        J, p = random_vector(dims)
        d = J.parameters.degree_linear_polarization()
        assert_param_shape(d, dims)
        assert_close(d, np.abs(np.cos(2 * p["ellipticity"])))

    def test_get_all(self, dims):
        J, _ = random_vector(dims)
        d = J.parameters.get_all()
        assert isinstance(d, dict)
        assert "intensity" in d

    def test_verbose(self, capsys):
        J, _ = random_vector((3, ))
        J.parameters.intensity(verbose=True)
        assert len(capsys.readouterr().out) > 0


################################################################################
# Checks
################################################################################


class TestChecks:

    def test_is_linear(self, dims):
        J = Jones_vector().linear_light(azimuth=rand_angle(dims))
        cond = J.checks.is_linear()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, 10, 40))
        assert not np.any(J.checks.is_linear())

    @pytest.mark.parametrize("kind", ["r", "l"])
    def test_is_circular(self, dims, kind):
        J = Jones_vector().circular_light(kind=kind,
                                          intensity=rand(dims, 0.5, 2))
        cond = J.checks.is_circular()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        J = Jones_vector().linear_light(azimuth=rand_angle(dims))
        assert not np.any(J.checks.is_circular())
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, 5, 40))
        assert not np.any(J.checks.is_circular())

    def test_is_circular_out_number(self):
        J = Jones_vector().circular_light()
        assert isinstance(J.checks.is_circular(), bool)
        cond = J.checks.is_circular(out_number=False)
        assert np.shape(cond) == (1, )
        assert cond[0]

    def test_is_right_handed(self, dims):
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, 5, 45))
        cond = J.checks.is_right_handed()
        assert_param_shape(cond, dims)
        assert np.all(cond == 1)
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, -45, -5))
        assert np.all(J.checks.is_right_handed() == 0)

    def test_is_left_handed(self, dims):
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, -45, -5))
        cond = J.checks.is_left_handed()
        assert_param_shape(cond, dims)
        assert np.all(cond == 1)
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, 5, 45))
        assert np.all(J.checks.is_left_handed() == 0)

    def test_handedness_linear_is_nan(self, dims):
        J = Jones_vector().linear_light(azimuth=rand_angle(dims))
        for cond in (J.checks.is_right_handed(), J.checks.is_left_handed()):
            assert_param_shape(cond, dims)
            assert np.all(np.isnan(cond))

    def test_handedness_mixed(self):
        el = np.array([20, -20, 0, 45, -45]) * degrees
        J = Jones_vector().general_azimuth_ellipticity(azimuth=0,
                                                       ellipticity=el)
        assert_close(J.checks.is_right_handed(),
                     np.array([1, 0, np.nan, 1, 0]))
        assert_close(J.checks.is_left_handed(),
                     np.array([0, 1, np.nan, 0, 1]))

    def test_handedness_no_print(self, capsys):
        J, _ = random_vector((3, ))
        J.checks.is_right_handed()
        J.checks.is_left_handed()
        assert capsys.readouterr().out == ""

    def test_get_all(self):
        J, _ = random_vector((3, ))
        d = J.checks.get_all()
        assert isinstance(d, dict)


################################################################################
# Drawing
################################################################################


class TestDrawing:

    @pytest.mark.parametrize("shape", [None, (3, )])
    def test_draw_ellipse(self, shape):
        J, _ = random_vector(shape)
        ax, fig = J.draw_ellipse()
        assert fig is not None

    def test_draw_poincare(self):
        J, _ = random_vector((4, ))
        fig = J.draw_poincare()
        assert fig is not None
