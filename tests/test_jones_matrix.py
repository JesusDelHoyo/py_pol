# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the Jones_matrix class (py_pol.jones_matrix)."""

import numpy as np
import pytest

from py_pol import degrees
from py_pol.jones_matrix import Jones_matrix, create_Jones_matrices
from py_pol.jones_vector import Jones_vector
from py_pol.mueller import Mueller
from py_pol.stokes import Stokes

from conftest import (BAD_SHAPE, as_array, assert_angle_close, assert_close,
                      assert_obj_shape, assert_param_shape, is_nd, obj_matrix,
                      rand, rand_angle, size_of, xfail_if)


################################################################################
# Auxiliar functions
################################################################################


def random_matrix(shape):
    """Random general Jones matrix of the given shape (created with py_pol)."""
    comps = [rand(shape, -1, 1) + 1j * rand(shape, -1, 1) for _ in range(4)]
    return Jones_matrix("J").from_components(comps)


def random_vector(shape):
    """Random general Jones vector of the given shape (created with py_pol)."""
    return Jones_vector("E").general_azimuth_ellipticity(
        azimuth=rand_angle(shape), ellipticity=rand_angle(shape, -40, 40),
        amplitude=rand(shape, 0.5, 2))


def random_diattenuator(shape):
    """Random homogeneous diattenuator (created with py_pol) and the
    parameters used to create it."""
    p = dict(p1=rand(shape, 0.6, 1), p2=rand(shape, 0.1, 0.5),
             azimuth=rand_angle(shape, 5, 175),
             ellipticity=rand_angle(shape, -40, 40))
    J = Jones_matrix("D").diattenuator_azimuth_ellipticity(**p)
    return J, p


################################################################################
# Creation
################################################################################


class TestCreation:

    def test_init(self):
        J = Jones_matrix("name")
        assert J.name == "name"
        assert J.type == "Jones_matrix"
        assert J.no_rotation is False

    def test_create_Jones_matrices(self):
        J = create_Jones_matrices("J")
        assert isinstance(J, Jones_matrix)
        J1, J2 = create_Jones_matrices(("A", "B"))
        assert (J1.name, J2.name) == ("A", "B")
        Js = create_Jones_matrices(N=3)
        assert len(Js) == 3

    # from_components
    def test_from_components(self, dims):
        comps = [rand(dims, -1, 1) + 1j * rand(dims, -1, 1) for _ in range(4)]
        J = Jones_matrix().from_components(comps)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J),
                     np.array([[comps[0], comps[1]], [comps[2], comps[3]]]))

    def test_from_components_global_phase(self, dims):
        comps = [rand(dims) + 1j * rand(dims) for _ in range(4)]
        gp = rand_angle(dims, 0, 360)
        J = Jones_matrix().from_components(comps, global_phase=gp)
        assert_obj_shape(J, dims)
        M = np.array([[comps[0], comps[1]], [comps[2], comps[3]]])
        assert_close(obj_matrix(J), M * np.exp(1j * gp))

    def test_from_components_mixed(self, dims_array):
        J00 = rand(dims_array)
        J = Jones_matrix().from_components((J00, 0.5, 0, 1j))
        assert_obj_shape(J, dims_array)
        a = lambda x: as_array(x, dims_array)
        assert_close(obj_matrix(J),
                     np.array([[J00, a(0.5)], [a(0), a(1j)]]))
        gp = rand_angle(dims_array, 0, 360)
        J = Jones_matrix().from_components((1, 0, 0, 1), global_phase=gp)
        assert_obj_shape(J, dims_array)
        assert_close(obj_matrix(J),
                     np.array([[a(1), a(0)], [a(0), a(1)]]) * np.exp(1j * gp))

    def test_from_components_length(self):
        J = Jones_matrix().from_components((1, 2, 3, 4), length=6)
        assert_obj_shape(J, (6, ))
        assert_close(J.M, np.multiply.outer([[1, 2], [3, 4]], np.ones(6)))

    def test_from_components_shape(self):
        x = rand((12, ))
        J = Jones_matrix().from_components((x, x, x, x), shape=(3, 4))
        assert_obj_shape(J, (3, 4))
        J2 = Jones_matrix().from_components((x, x, x, x), shape_like=J)
        assert_obj_shape(J2, (3, 4))

    def test_from_components_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().from_components(
                (rand(dims_array), rand(BAD_SHAPE), 0, 0))
        with pytest.raises(ValueError):
            Jones_matrix().from_components((rand(dims_array), 0, 0, 0),
                                           global_phase=rand(BAD_SHAPE))

    # from_matrix
    def test_from_matrix(self, dims):
        shape = (2, 2) if dims is None else (2, 2) + dims
        M = rand(shape, -1, 1) + 1j * rand(shape, -1, 1)
        J = Jones_matrix().from_matrix(M)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), M)

    def test_from_matrix_global_phase(self, dims):
        shape = (2, 2) if dims is None else (2, 2) + dims
        M = rand(shape, -1, 1) + 1j * rand(shape, -1, 1)
        gp = rand_angle(dims, 0, 360)
        J = Jones_matrix().from_matrix(M, global_phase=gp)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), M * np.exp(1j * gp))

    def test_from_matrix_matrix_axes_last(self):
        M = rand((2, 2, 5)) + 1j * rand((2, 2, 5))
        J = Jones_matrix().from_matrix(np.moveaxis(M, -1, 0))  # (5, 2, 2)
        assert_obj_shape(J, (5, ))
        assert_close(J.M, M)

    def test_from_matrix_length_shape(self):
        J = Jones_matrix().from_matrix(np.eye(2), length=4)
        assert_obj_shape(J, (4, ))
        J = Jones_matrix().from_matrix(rand((2, 2, 12)), shape=(3, 4))
        assert_obj_shape(J, (3, 4))

    def test_from_matrix_wrong(self):
        with pytest.raises(ValueError):
            Jones_matrix().from_matrix(np.ones((3, 3, 3)))
        with pytest.raises(ValueError):
            Jones_matrix().from_matrix(np.ones(3))

    # from_list
    def test_from_list(self):
        mats = [rand((2, 2)) + 1j * rand((2, 2)) for _ in range(4)]
        J = Jones_matrix().from_list(mats)
        assert_obj_shape(J, (4, ))
        assert_close(J.M, np.moveaxis(np.array(mats), 0, -1))

    # from_Mueller (Mueller.from_Jones keeps the global phase of the Jones
    # matrix, so the round trip must recover the original matrix)
    def test_from_Mueller(self, dims):
        J0 = random_matrix(dims)
        Mu = Mueller().from_Jones(J0)
        J = Jones_matrix().from_Mueller(Mu)
        assert_close(J.M, J0.M)
        assert_obj_shape(J, dims)

    def test_from_Mueller_shape_arg(self):
        J0 = random_matrix((3, 4))
        Mu = Mueller().from_Jones(J0)
        J = Jones_matrix().from_Mueller(Mu, shape=(2, 6))
        assert_obj_shape(J, (2, 6))

    def test_from_Mueller_J11_zero(self, dims, request):
        comps = [rand(dims, -1, 1) + 1j * rand(dims, -1, 1) for _ in range(3)]
        comps.append(as_array(0, dims) if dims else 0)
        J0 = Jones_matrix().from_components(comps)
        J = Jones_matrix().from_Mueller(Mueller().from_Jones(J0))
        assert_close(J.M, J0.M)
        assert_obj_shape(J, dims)

    def test_from_Mueller_polarizer(self):
        Mu = Mueller().diattenuator_perfect(azimuth=30 * degrees)
        J = Jones_matrix().from_Mueller(Mu)
        J0 = Jones_matrix().diattenuator_perfect(azimuth=30 * degrees)
        assert_close(J.M, J0.M)

    # vacuum
    def test_vacuum(self, dims):
        gp = rand_angle(dims, 0, 360)
        J = Jones_matrix().vacuum(global_phase=gp)
        assert_obj_shape(J, dims)
        one, zero = np.ones_like(gp), np.zeros_like(gp)
        assert_close(obj_matrix(J),
                     np.array([[one, zero], [zero, one]]) * np.exp(1j * gp))

    def test_vacuum_length(self):
        J = Jones_matrix().vacuum(length=3)
        assert_obj_shape(J, (3, ))
        one, zero = np.ones(3), np.zeros(3)
        assert_close(J.M, np.array([[one, zero], [zero, one]]))

    # filter_amplifier
    def test_filter_amplifier(self, dims):
        D, gp = rand(dims, 0, 2), rand_angle(dims, 0, 360)
        J = Jones_matrix().filter_amplifier(D=D, global_phase=gp)
        assert_obj_shape(J, dims)
        z = np.zeros_like(D)
        assert_close(obj_matrix(J),
                     np.array([[D, z], [z, D]]) * np.exp(1j * gp))

    def test_filter_amplifier_mixed(self, dims_array):
        D = rand(dims_array, 0, 2)
        z = np.zeros_like(D)
        J = Jones_matrix().filter_amplifier(D=D, global_phase=1)
        assert_obj_shape(J, dims_array)
        assert_close(obj_matrix(J), np.array([[D, z], [z, D]]) * np.exp(1j))
        gp = rand_angle(dims_array, 0, 360)
        J = Jones_matrix().filter_amplifier(D=0.5, global_phase=gp)
        assert_obj_shape(J, dims_array)
        h = 0.5 * np.exp(1j * gp)
        assert_close(obj_matrix(J), np.array([[h, z], [z, h]]))

    def test_filter_amplifier_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().filter_amplifier(D=rand(dims_array),
                                            global_phase=rand(BAD_SHAPE))

    # mirror
    def test_mirror(self, dims):
        ref, gp = rand(dims), rand_angle(dims, 0, 360)
        J = Jones_matrix().mirror(ref=ref, global_phase=gp)
        assert_obj_shape(J, dims)
        r, z = np.sqrt(ref), np.zeros_like(ref)
        assert_close(obj_matrix(J),
                     np.array([[r, z], [z, -r]]) * np.exp(1j * gp))
        assert J.no_rotation

    def test_mirror_ref_field(self, dims):
        r = rand(dims) * np.exp(1j * rand_angle(dims, 0, 360))
        J = Jones_matrix().mirror(ref=0.1, ref_field=r)
        assert_obj_shape(J, dims)
        z = np.zeros_like(r)
        assert_close(obj_matrix(J), np.array([[r, z], [z, -r]]))

    def test_mirror_mixed(self, dims_array):
        gp = rand_angle(dims_array, 0, 360)
        J = Jones_matrix().mirror(ref=0.25, global_phase=gp)
        assert_obj_shape(J, dims_array)
        h, z = 0.5 * np.exp(1j * gp), np.zeros_like(gp)
        assert_close(obj_matrix(J), np.array([[h, z], [z, -h]]))

    def test_mirror_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().mirror(ref=rand(dims_array),
                                  global_phase=rand(BAD_SHAPE))

    # diattenuator_perfect
    @pytest.mark.parametrize("angle, M", [
        (0, [[1, 0], [0, 0]]),
        (90, [[0, 0], [0, 1]]),
        (45, [[0.5, 0.5], [0.5, 0.5]]),
        (135, [[0.5, -0.5], [-0.5, 0.5]]),
    ])
    def test_diattenuator_perfect_known(self, angle, M):
        J = Jones_matrix().diattenuator_perfect(azimuth=angle * degrees)
        assert_close(J.M[:, :, 0], np.array(M))

    def test_diattenuator_perfect(self, dims):
        az, gp = rand_angle(dims), rand_angle(dims, 0, 360)
        J = Jones_matrix().diattenuator_perfect(azimuth=az, global_phase=gp)
        assert_obj_shape(J, dims)
        c, s = np.cos(az), np.sin(az)
        assert_close(obj_matrix(J),
                     np.array([[c * c, c * s], [c * s, s * s]]) *
                     np.exp(1j * gp))

    def test_diattenuator_perfect_mixed(self, dims_array):
        az = rand_angle(dims_array)
        J = Jones_matrix().diattenuator_perfect(azimuth=az, global_phase=1)
        assert_obj_shape(J, dims_array)
        c, s = np.cos(az), np.sin(az)
        assert_close(obj_matrix(J),
                     np.array([[c * c, c * s], [c * s, s * s]]) * np.exp(1j))
        gp = rand_angle(dims_array, 0, 360)
        J = Jones_matrix().diattenuator_perfect(azimuth=1, global_phase=gp)
        assert_obj_shape(J, dims_array)
        c, s = np.cos(1), np.sin(1)
        assert_close(obj_matrix(J),
                     np.einsum("ij,...->ij...",
                               np.array([[c * c, c * s], [c * s, s * s]]),
                               np.exp(1j * gp)))

    def test_diattenuator_perfect_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().diattenuator_perfect(azimuth=rand(dims_array),
                                                global_phase=rand(BAD_SHAPE))

    # diattenuator_linear: R(-az) @ diag(p1, p2) @ R(az)
    def test_diattenuator_linear(self, dims):
        p1, p2 = rand(dims, 0.5, 1), rand(dims, 0, 0.5)
        az, gp = rand_angle(dims), rand_angle(dims, 0, 360)
        J = Jones_matrix().diattenuator_linear(p1=p1, p2=p2, azimuth=az,
                                               global_phase=gp)
        assert_obj_shape(J, dims)
        c, s = np.cos(az), np.sin(az)
        M = np.array([[p1 * c**2 + p2 * s**2, (p1 - p2) * c * s],
                      [(p1 - p2) * c * s, p1 * s**2 + p2 * c**2]])
        assert_close(obj_matrix(J), M * np.exp(1j * gp))

    def test_diattenuator_linear_T(self, dims):
        Tmax, Tmin, az = rand(dims, 0.5, 1), rand(dims, 0, 0.5), rand_angle(dims)
        J = Jones_matrix().diattenuator_linear(p1=5, p2=5, Tmax=Tmax,
                                               Tmin=Tmin, azimuth=az)
        assert_obj_shape(J, dims)
        J0 = Jones_matrix().diattenuator_linear(p1=np.sqrt(Tmax),
                                                p2=np.sqrt(Tmin), azimuth=az)
        assert_close(J.M, J0.M)

    def test_diattenuator_linear_mixed(self, dims_array):
        for p1, p2, az in ((0.9, 0.1, rand_angle(dims_array)),
                           (1, rand(dims_array, 0, 0.5), 30 * degrees)):
            J = Jones_matrix().diattenuator_linear(p1=p1, p2=p2, azimuth=az)
            assert_obj_shape(J, dims_array)
            c, s = np.cos(az), np.sin(az)
            M = np.array([[p1 * c**2 + p2 * s**2, (p1 - p2) * c * s],
                          [(p1 - p2) * c * s, p1 * s**2 + p2 * c**2]])
            assert_close(obj_matrix(J), M)

    def test_diattenuator_linear_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().diattenuator_linear(p1=rand(dims_array),
                                               azimuth=rand(BAD_SHAPE))

    # diattenuator_circular: p1 for the circular state (1, +-i)/sqrt(2), p2
    # for the orthogonal one
    @pytest.mark.parametrize("kind, sign", [("d", 1), ("r", 1), ("right", 1),
                                            ("l", -1), ("left", -1)])
    def test_diattenuator_circular_kind(self, kind, sign):
        J = Jones_matrix().diattenuator_circular(p1=1, p2=0, kind=kind)
        assert_close(J.M[:, :, 0],
                     0.5 * np.array([[1, -sign * 1j], [sign * 1j, 1]]))

    def test_diattenuator_circular(self, dims):
        p1, p2 = rand(dims, 0.5, 1), rand(dims, 0, 0.5)
        gp = rand_angle(dims, 0, 360)
        J = Jones_matrix().diattenuator_circular(p1=p1, p2=p2, kind="l",
                                                 global_phase=gp)
        assert_obj_shape(J, dims)
        a, b = (p1 + p2) / 2, 1j * (p1 - p2) / 2
        assert_close(obj_matrix(J),
                     np.array([[a, b], [-b, a]]) * np.exp(1j * gp))

    # diattenuator_charac_angles (Gil & Ossikovski, p. 137)
    def test_diattenuator_charac_angles(self, dims):
        p1, p2 = rand(dims, 0.5, 1), rand(dims, 0, 0.5)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        gp = rand_angle(dims, 0, 360)
        J = Jones_matrix().diattenuator_charac_angles(
            p1=p1, p2=p2, alpha=alpha, delay=delay, global_phase=gp)
        assert_obj_shape(J, dims)
        ca, sa, ed = np.cos(alpha), np.sin(alpha), np.exp(1j * delay)
        M = np.array([[p1 * ca**2 + p2 * sa**2, (p1 - p2) * ca * sa / ed],
                      [(p1 - p2) * ca * sa * ed, p1 * sa**2 + p2 * ca**2]])
        assert_close(obj_matrix(J), M * np.exp(1j * gp))

    def test_diattenuator_charac_angles_T(self, dims):
        Tmax, Tmin = rand(dims, 0.5, 1), rand(dims, 0, 0.5)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        J = Jones_matrix().diattenuator_charac_angles(
            Tmax=Tmax, Tmin=Tmin, alpha=alpha, delay=delay)
        assert_obj_shape(J, dims)
        J0 = Jones_matrix().diattenuator_charac_angles(
            p1=np.sqrt(Tmax), p2=np.sqrt(Tmin), alpha=alpha, delay=delay)
        assert_close(J.M, J0.M)

    def test_diattenuator_charac_angles_mixed(self, dims_array):
        delay = rand_angle(dims_array, 0, 360)
        J = Jones_matrix().diattenuator_charac_angles(
            p1=1, p2=0.2, alpha=30 * degrees, delay=delay)
        assert_obj_shape(J, dims_array)
        ca, sa = np.cos(30 * degrees), np.sin(30 * degrees)
        ed, one = np.exp(1j * delay), np.ones(dims_array)
        M = np.array([[(ca**2 + 0.2 * sa**2) * one, 0.8 * ca * sa / ed],
                      [0.8 * ca * sa * ed, (sa**2 + 0.2 * ca**2) * one]])
        assert_close(obj_matrix(J), M)

    def test_diattenuator_charac_angles_force_limits(self, dims_array):
        alpha = rand_angle(dims_array, 0, 90)
        delay = rand_angle(dims_array, 0, 360)
        J = Jones_matrix().diattenuator_charac_angles(
            alpha=alpha, delay=delay + 2 * np.pi, force_limits=True)
        J0 = Jones_matrix().diattenuator_charac_angles(alpha=alpha,
                                                       delay=delay)
        assert_obj_shape(J, dims_array)
        assert_close(J.M, J0.M)

    def test_diattenuator_charac_angles_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().diattenuator_charac_angles(alpha=rand(dims_array),
                                                      delay=rand(BAD_SHAPE))

    # diattenuator_azimuth_ellipticity: p1 |e1><e1| + p2 (I - |e1><e1|),
    # where e1 = (a, b) is the normalized eigenstate of the given azimuth and
    # ellipticity
    def test_diattenuator_azimuth_ellipticity(self, dims):
        _, p = random_diattenuator(dims)
        gp = rand_angle(dims, 0, 360)
        J = Jones_matrix().diattenuator_azimuth_ellipticity(global_phase=gp,
                                                            **p)
        assert_obj_shape(J, dims)
        a, b = obj_matrix(Jones_vector().general_azimuth_ellipticity(
            azimuth=p["azimuth"], ellipticity=p["ellipticity"]))
        p1, p2 = p["p1"], p["p2"]
        M = np.array([[p1 * abs(a)**2 + p2 * abs(b)**2,
                       (p1 - p2) * a * np.conj(b)],
                      [(p1 - p2) * b * np.conj(a),
                       p1 * abs(b)**2 + p2 * abs(a)**2]])
        assert_close(obj_matrix(J), M * np.exp(1j * gp))

    def test_diattenuator_azimuth_ellipticity_mixed(self, dims_array):
        el = rand_angle(dims_array, -45, 45)
        J = Jones_matrix().diattenuator_azimuth_ellipticity(
            p1=1, p2=0.3, azimuth=20 * degrees, ellipticity=el)
        assert_obj_shape(J, dims_array)
        a, b = obj_matrix(Jones_vector().general_azimuth_ellipticity(
            azimuth=20 * degrees, ellipticity=el))
        M = np.array([[abs(a)**2 + 0.3 * abs(b)**2, 0.7 * a * np.conj(b)],
                      [0.7 * b * np.conj(a), abs(b)**2 + 0.3 * abs(a)**2]])
        assert_close(obj_matrix(J), M)

    def test_diattenuator_azimuth_ellipticity_int_azimuth(self):
        J = Jones_matrix().diattenuator_azimuth_ellipticity(
            p1=1, p2=0, azimuth=1, ellipticity=0.2)
        J0 = Jones_matrix().diattenuator_azimuth_ellipticity(
            p1=1, p2=0, azimuth=1.0, ellipticity=0.2)
        assert_close(J.M, J0.M)

    def test_diattenuator_azimuth_ellipticity_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().diattenuator_azimuth_ellipticity(
                azimuth=rand(dims_array), ellipticity=rand(BAD_SHAPE))

    # diattenuator_general (dispatches to the previous methods)
    def test_diattenuator_general(self, dims):
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        p1, p2 = rand(dims, 0.5, 1), rand(dims, 0, 0.5)
        J = Jones_matrix().diattenuator_general(azimuth=az, ellipticity=el,
                                                p1=p1, p2=p2)
        assert_obj_shape(J, dims)
        J0 = Jones_matrix().diattenuator_azimuth_ellipticity(
            azimuth=az, ellipticity=el, p1=p1, p2=p2)
        assert_close(J.M, J0.M)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        J = Jones_matrix().diattenuator_general(alpha=alpha, delay=delay,
                                                Tmax=0.81, Tmin=0.04)
        assert_obj_shape(J, dims)
        J0 = Jones_matrix().diattenuator_charac_angles(
            alpha=alpha, delay=delay, p1=0.9, p2=0.2)
        assert_close(J.M, J0.M)

    # quarter_waveplate / half_waveplate (linear retarders of 90 / 180 deg)
    def test_quarter_waveplate_known(self):
        J = Jones_matrix().quarter_waveplate(azimuth=0)
        assert_close(J.M[:, :, 0], np.diag([1, -1j]))

    def test_quarter_waveplate_45_gives_circular(self):
        J = Jones_matrix().quarter_waveplate(azimuth=45 * degrees)
        E = J * Jones_vector().linear_light(azimuth=0)
        assert_close(E.M[1, 0] / E.M[0, 0], 1j)
        assert_close(E.parameters.intensity(), 1.0)

    def test_quarter_waveplate(self, dims):
        az, gp = rand_angle(dims), rand_angle(dims, 0, 360)
        J = Jones_matrix().quarter_waveplate(azimuth=az, global_phase=gp)
        assert_obj_shape(J, dims)
        J0 = Jones_matrix().retarder_linear(ret=90 * degrees, azimuth=az,
                                            global_phase=gp)
        assert_close(J.M, J0.M)
        assert_close(J.parameters.retardance(), as_array(90 * degrees, dims))

    def test_half_waveplate_known(self):
        J = Jones_matrix().half_waveplate(azimuth=0)
        assert_close(J.M[:, :, 0], np.diag([1, -1]))
        # A half-wave plate at 22.5 deg rotates linear light 45 deg
        J = Jones_matrix().half_waveplate(azimuth=22.5 * degrees)
        E = J * Jones_vector().linear_light(azimuth=0)
        assert_close(E.M, Jones_vector().linear_light(azimuth=45 * degrees).M)

    def test_half_waveplate(self, dims):
        az = rand_angle(dims)
        J = Jones_matrix().half_waveplate(azimuth=az)
        assert_obj_shape(J, dims)
        J0 = Jones_matrix().retarder_linear(ret=180 * degrees, azimuth=az)
        assert_close(J.M, J0.M)

    # retarder_linear: R(-az) @ diag(1, exp(-iR)) @ R(az), with the phase of
    # M00 set to global_phase
    def test_retarder_linear(self, dims):
        R, az = rand_angle(dims, 0, 180), rand_angle(dims)
        gp = rand_angle(dims, 0, 360)
        J = Jones_matrix().retarder_linear(ret=R, azimuth=az, global_phase=gp)
        assert_obj_shape(J, dims)
        c, s, e = np.cos(az), np.sin(az), np.exp(-1j * R)
        M = np.array([[c**2 + e * s**2, (1 - e) * c * s],
                      [(1 - e) * c * s, s**2 + e * c**2]])
        assert_close(obj_matrix(J), M * np.exp(1j * (gp - np.angle(M[0, 0]))))

    def test_retarder_linear_R(self, dims):
        R = rand_angle(dims, 0, 180)
        J = Jones_matrix().retarder_linear(ret=5, R=R)
        assert_obj_shape(J, dims)
        one, zero = np.ones_like(R), np.zeros_like(R)
        assert_close(obj_matrix(J),
                     np.array([[one, zero], [zero, np.exp(-1j * R)]]))

    def test_retarder_linear_mixed(self, dims_array):
        for R, az in ((60 * degrees, rand_angle(dims_array)),
                      (rand_angle(dims_array, 0, 180), 30 * degrees)):
            J = Jones_matrix().retarder_linear(ret=R, azimuth=az)
            assert_obj_shape(J, dims_array)
            c, s, e = np.cos(az), np.sin(az), np.exp(-1j * R)
            M = np.array([[c**2 + e * s**2, (1 - e) * c * s],
                          [(1 - e) * c * s, s**2 + e * c**2]])
            assert_close(obj_matrix(J), M * np.exp(-1j * np.angle(M[0, 0])))

    def test_retarder_linear_force_limits(self):
        J = Jones_matrix().retarder_linear(ret=300 * degrees,
                                           force_limits=True)
        assert_obj_shape(J, None)
        assert_close(J.parameters.retardance(), 60 * degrees)

    @pytest.mark.parametrize("method, kwargs", [
        ("retarder_linear", dict(ret=1.0, azimuth=0.3)),
        ("retarder_circular", dict(ret=1.0)),
        ("retarder_azimuth_ellipticity",
         dict(ret=1.0, azimuth=0.3, ellipticity=0.2)),
        ("retarder_charac_angles", dict(ret=1.0, alpha=0.3, delay=0.7)),
        ("retarder_general", dict(ret=1.0, azimuth=0.3, ellipticity=0.2)),
        ("diattenuator_azimuth_ellipticity",
         dict(p1=0.9, p2=0.2, azimuth=0.3, ellipticity=0.2)),
        ("diattenuator_charac_angles",
         dict(p1=0.9, p2=0.2, alpha=0.3, delay=0.7)),
        ("diattenuator_general",
         dict(p1=0.9, p2=0.2, azimuth=0.3, ellipticity=0.2)),
        ("diattenuator_retarder_azimuth_ellipticity",
         dict(p1=0.9, p2=0.2, ret=1.0, azimuth=0.3, ellipticity=0.2)),
        ("diattenuator_retarder_charac_angles",
         dict(p1=0.9, p2=0.2, ret=1.0, alpha=0.3, delay=0.7)),
        ("diattenuator_retarder_general",
         dict(p1=0.9, p2=0.2, ret=1.0, azimuth=0.3, ellipticity=0.2)),
    ])
    def test_force_limits_0D(self, method, kwargs):
        # force_limits must keep 0D objects as 0D (values already in limits)
        J = getattr(Jones_matrix(), method)(force_limits=True, **kwargs)
        J0 = getattr(Jones_matrix(), method)(**kwargs)
        assert_obj_shape(J, None)
        assert_close(J.M, J0.M)
        if "azimuth" in kwargs:
            # An azimuth out of limits gives the same element
            kw = dict(kwargs, azimuth=kwargs["azimuth"] + np.pi)
            J = getattr(Jones_matrix(), method)(force_limits=True, **kw)
            assert_obj_shape(J, None)
            assert_close(J.M, J0.M)

    def test_general_eigenstates_force_limits_0D(self):
        E1 = Jones_vector().linear_light(azimuth=0.3)
        E2 = Jones_vector().linear_light(azimuth=1.2)
        J = Jones_matrix().general_eigenstates(E1, E2, p1=1, p2=0.5, ret=1.0,
                                               force_limits=True)
        assert_obj_shape(J, None)

    def test_retarder_linear_force_limits_ND(self, dims_array):
        R = rand_angle(dims_array, 10, 170)
        J = Jones_matrix().retarder_linear(ret=2 * np.pi - R,
                                           force_limits=True)
        assert_obj_shape(J, dims_array)
        assert_close(J.M, Jones_matrix().retarder_linear(ret=R).M)

    def test_retarder_linear_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().retarder_linear(ret=rand(dims_array),
                                           azimuth=rand(BAD_SHAPE))

    # retarder_circular: the fast state (1, +-i)/sqrt(2) gets exp(iR/2) and
    # the slow one exp(-iR/2), which gives a rotation matrix of angle -+R/2
    @pytest.mark.parametrize("sign", [1, -1])
    def test_retarder_azimuth_ellipticity_circular_float(self, sign):
        # Same as retarder_circular, but with a float azimuth
        J = Jones_matrix().retarder_azimuth_ellipticity(
            ret=90 * degrees, azimuth=0.0, ellipticity=sign * 45 * degrees)
        c, s = np.cos(45 * degrees), np.sin(45 * degrees)
        assert_close(J.M[:, :, 0], np.array([[c, sign * s], [-sign * s, c]]))

    @pytest.mark.parametrize("kind, sign", [("d", 1), ("l", -1)])
    def test_retarder_circular(self, dims, kind, sign):
        R = rand_angle(dims, 0, 180)
        J = Jones_matrix().retarder_circular(ret=R, kind=kind)
        assert_obj_shape(J, dims)
        c, s = np.cos(R / 2), np.sin(R / 2)
        assert_close(obj_matrix(J), np.array([[c, sign * s], [-sign * s, c]]))

    # retarder_charac_angles (Gil & Ossikovski, p. 125): the fast state gets
    # exp(iR/2) and the slow one exp(-iR/2); then the phase of M00 is set to
    # global_phase
    def test_retarder_charac_angles(self, dims):
        R, gp = rand_angle(dims, 0, 180), rand_angle(dims, 0, 360)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        J = Jones_matrix().retarder_charac_angles(
            ret=R, alpha=alpha, delay=delay, global_phase=gp)
        assert_obj_shape(J, dims)
        ca, sa, ed = np.cos(alpha), np.sin(alpha), np.exp(1j * delay)
        eR = np.exp(0.5j * R)
        M = np.array([[ca**2 * eR + sa**2 / eR, (eR - 1 / eR) * ca * sa / ed],
                      [(eR - 1 / eR) * ca * sa * ed, sa**2 * eR + ca**2 / eR]])
        assert_close(obj_matrix(J), M * np.exp(1j * (gp - np.angle(M[0, 0]))))

    def test_retarder_charac_angles_mixed(self, dims_array):
        alpha = rand_angle(dims_array, 0, 90)
        J = Jones_matrix().retarder_charac_angles(ret=1, alpha=alpha, delay=2)
        assert_obj_shape(J, dims_array)
        ca, sa, ed = np.cos(alpha), np.sin(alpha), np.exp(2j)
        eR = np.exp(0.5j)
        M = np.array([[ca**2 * eR + sa**2 / eR, (eR - 1 / eR) * ca * sa / ed],
                      [(eR - 1 / eR) * ca * sa * ed, sa**2 * eR + ca**2 / eR]])
        assert_close(obj_matrix(J), M * np.exp(-1j * np.angle(M[0, 0])))

    def test_retarder_charac_angles_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().retarder_charac_angles(ret=rand(dims_array),
                                                  alpha=rand(BAD_SHAPE))

    # retarder_azimuth_ellipticity: exp(iR/2) |e1><e1| + exp(-iR/2) (I -
    # |e1><e1|), where e1 = (a, b) is the normalized fast eigenstate; then the
    # phase of M00 is set to global_phase
    def test_retarder_azimuth_ellipticity(self, dims):
        R, gp = rand_angle(dims, 0, 180), rand_angle(dims, 0, 360)
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        J = Jones_matrix().retarder_azimuth_ellipticity(
            ret=R, azimuth=az, ellipticity=el, global_phase=gp)
        assert_obj_shape(J, dims)
        a, b = obj_matrix(Jones_vector().general_azimuth_ellipticity(
            azimuth=az, ellipticity=el))
        eR = np.exp(0.5j * R)
        M = np.array([[eR * abs(a)**2 + abs(b)**2 / eR,
                       (eR - 1 / eR) * a * np.conj(b)],
                      [(eR - 1 / eR) * b * np.conj(a),
                       eR * abs(b)**2 + abs(a)**2 / eR]])
        assert_close(obj_matrix(J), M * np.exp(1j * (gp - np.angle(M[0, 0]))))

    def test_retarder_azimuth_ellipticity_mixed(self, dims_array):
        az = rand_angle(dims_array)
        J = Jones_matrix().retarder_azimuth_ellipticity(
            ret=90 * degrees, azimuth=az, ellipticity=10 * degrees)
        assert_obj_shape(J, dims_array)
        a, b = obj_matrix(Jones_vector().general_azimuth_ellipticity(
            azimuth=az, ellipticity=10 * degrees))
        eR = np.exp(45j * degrees)
        M = np.array([[eR * abs(a)**2 + abs(b)**2 / eR,
                       (eR - 1 / eR) * a * np.conj(b)],
                      [(eR - 1 / eR) * b * np.conj(a),
                       eR * abs(b)**2 + abs(a)**2 / eR]])
        assert_close(obj_matrix(J), M * np.exp(-1j * np.angle(M[0, 0])))

    def test_retarder_azimuth_ellipticity_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().retarder_azimuth_ellipticity(
                azimuth=rand(dims_array), ellipticity=rand(BAD_SHAPE))

    # retarder_general (dispatches to the previous methods)
    def test_retarder_general(self, dims):
        R = rand_angle(dims, 0, 180)
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        J = Jones_matrix().retarder_general(ret=R, azimuth=az, ellipticity=el)
        assert_obj_shape(J, dims)
        J0 = Jones_matrix().retarder_azimuth_ellipticity(ret=R, azimuth=az,
                                                         ellipticity=el)
        assert_close(J.M, J0.M)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        J = Jones_matrix().retarder_general(ret=R, alpha=alpha, delay=delay)
        assert_obj_shape(J, dims)
        J0 = Jones_matrix().retarder_charac_angles(ret=R, alpha=alpha,
                                                   delay=delay)
        assert_close(J.M, J0.M)

    # diattenuator_retarder_linear: R(-az) @ diag(p1, p2 exp(-iR)) @ R(az)
    def test_diattenuator_retarder_linear(self, dims):
        p1, p2 = rand(dims, 0.5, 1), rand(dims, 0, 0.5)
        R, az = rand_angle(dims, 0, 180), rand_angle(dims)
        gp = rand_angle(dims, 0, 360)
        J = Jones_matrix().diattenuator_retarder_linear(
            p1=p1, p2=p2, ret=R, azimuth=az, global_phase=gp)
        assert_obj_shape(J, dims)
        c, s, q = np.cos(az), np.sin(az), p2 * np.exp(-1j * R)
        M = np.array([[p1 * c**2 + q * s**2, (p1 - q) * c * s],
                      [(p1 - q) * c * s, p1 * s**2 + q * c**2]])
        # The global phase is the phase of J00 after rotating
        assert_close(obj_matrix(J), M * np.exp(1j * (gp - np.angle(M[0, 0]))))
        assert_close(np.exp(1j * J.parameters.global_phase()), np.exp(1j * gp))

    def test_diattenuator_retarder_linear_mixed(self, dims_array):
        R = rand_angle(dims_array, 0, 180)
        J = Jones_matrix().diattenuator_retarder_linear(
            Tmax=1, Tmin=0.25, ret=R, azimuth=1)
        assert_obj_shape(J, dims_array)
        c, s, q = np.cos(1), np.sin(1), 0.5 * np.exp(-1j * R)
        M = np.array([[c**2 + q * s**2, (1 - q) * c * s],
                      [(1 - q) * c * s, s**2 + q * c**2]])
        assert_close(obj_matrix(J), M * np.exp(-1j * np.angle(M[0, 0])))

    def test_diattenuator_retarder_linear_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().diattenuator_retarder_linear(
                p1=rand(dims_array), ret=rand(BAD_SHAPE))

    # diattenuator_retarder_azimuth_ellipticity / charac_angles: homogeneous
    # element with eigenstate e1 = (a, b) (eigenvalue l1 = p1 exp(iR/2)) and
    # its orthogonal state (eigenvalue l2 = p2 exp(-iR/2)). It is the product
    # of the diattenuator (with the global phase) and the retarder (whose M00
    # phase, phase_R, is removed)
    def test_diattenuator_retarder_azimuth_ellipticity(self, dims):
        p1, p2 = rand(dims, 0.5, 1), rand(dims, 0, 0.5)
        R, gp = rand_angle(dims, 0, 170), rand_angle(dims, 0, 360)
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        J = Jones_matrix().diattenuator_retarder_azimuth_ellipticity(
            p1=p1, p2=p2, ret=R, azimuth=az, ellipticity=el, global_phase=gp)
        assert_obj_shape(J, dims)
        a, b = obj_matrix(Jones_vector().general_azimuth_ellipticity(
            azimuth=az, ellipticity=el))
        eR = np.exp(0.5j * R)
        l1, l2 = p1 * eR, p2 / eR
        M = np.array([[l1 * abs(a)**2 + l2 * abs(b)**2,
                       (l1 - l2) * a * np.conj(b)],
                      [(l1 - l2) * b * np.conj(a),
                       l1 * abs(b)**2 + l2 * abs(a)**2]])
        phase_R = np.angle(eR * abs(a)**2 + abs(b)**2 / eR)
        assert_close(obj_matrix(J), M * np.exp(1j * (gp - phase_R)))

    def test_diattenuator_retarder_azimuth_ellipticity_mixed(self, dims_array):
        R = rand_angle(dims_array, 0, 170)
        J = Jones_matrix().diattenuator_retarder_azimuth_ellipticity(
            p1=1, p2=0.5, ret=R, azimuth=1.0, ellipticity=0.2)
        assert_obj_shape(J, dims_array)
        a, b = Jones_vector().general_azimuth_ellipticity(
            azimuth=1.0, ellipticity=0.2).M[:, 0]
        eR = np.exp(0.5j * R)
        l1, l2 = eR, 0.5 / eR
        M = np.array([[l1 * abs(a)**2 + l2 * abs(b)**2,
                       (l1 - l2) * a * np.conj(b)],
                      [(l1 - l2) * b * np.conj(a),
                       l1 * abs(b)**2 + l2 * abs(a)**2]])
        phase_R = np.angle(eR * abs(a)**2 + abs(b)**2 / eR)
        assert_close(obj_matrix(J), M * np.exp(-1j * phase_R))

    def test_diattenuator_retarder_azimuth_ellipticity_mismatch(
            self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().diattenuator_retarder_azimuth_ellipticity(
                p1=rand(dims_array), ret=rand(BAD_SHAPE))

    def test_diattenuator_retarder_charac_angles(self, dims):
        p1, p2 = rand(dims, 0.5, 1), rand(dims, 0, 0.5)
        R, gp = rand_angle(dims, 0, 170), rand_angle(dims, 0, 360)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        J = Jones_matrix().diattenuator_retarder_charac_angles(
            p1=p1, p2=p2, ret=R, alpha=alpha, delay=delay, global_phase=gp)
        assert_obj_shape(J, dims)
        ca, sa, ed = np.cos(alpha), np.sin(alpha), np.exp(1j * delay)
        eR = np.exp(0.5j * R)
        l1, l2 = p1 * eR, p2 / eR
        M = np.array([[l1 * ca**2 + l2 * sa**2, (l1 - l2) * ca * sa / ed],
                      [(l1 - l2) * ca * sa * ed, l1 * sa**2 + l2 * ca**2]])
        phase_R = np.angle(eR * ca**2 + sa**2 / eR)
        assert_close(obj_matrix(J), M * np.exp(1j * (gp - phase_R)))

    def test_diattenuator_retarder_charac_angles_mixed(self, dims_array):
        alpha = rand_angle(dims_array, 0, 90)
        J = Jones_matrix().diattenuator_retarder_charac_angles(
            Tmax=0.81, Tmin=0.09, ret=1, alpha=alpha, delay=2)
        assert_obj_shape(J, dims_array)
        ca, sa, ed = np.cos(alpha), np.sin(alpha), np.exp(2j)
        eR = np.exp(0.5j)
        l1, l2 = 0.9 * eR, 0.3 / eR
        M = np.array([[l1 * ca**2 + l2 * sa**2, (l1 - l2) * ca * sa / ed],
                      [(l1 - l2) * ca * sa * ed, l1 * sa**2 + l2 * ca**2]])
        phase_R = np.angle(eR * ca**2 + sa**2 / eR)
        assert_close(obj_matrix(J), M * np.exp(-1j * phase_R))

    def test_diattenuator_retarder_charac_angles_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().diattenuator_retarder_charac_angles(
                alpha=rand(dims_array), delay=rand(BAD_SHAPE))

    # diattenuator_retarder_general (dispatches to the previous methods)
    def test_diattenuator_retarder_general(self, dims):
        p1, p2 = rand(dims, 0.5, 1), rand(dims, 0, 0.5)
        R = rand_angle(dims, 0, 170)
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        J = Jones_matrix().diattenuator_retarder_general(
            p1=p1, p2=p2, ret=R, azimuth=az, ellipticity=el)
        assert_obj_shape(J, dims)
        J0 = Jones_matrix().diattenuator_retarder_azimuth_ellipticity(
            p1=p1, p2=p2, ret=R, azimuth=az, ellipticity=el)
        assert_close(J.M, J0.M)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        J = Jones_matrix().diattenuator_retarder_general(
            p1=p1, p2=p2, ret=R, alpha=alpha, delay=delay)
        assert_obj_shape(J, dims)
        J0 = Jones_matrix().diattenuator_retarder_charac_angles(
            p1=p1, p2=p2, ret=R, alpha=alpha, delay=delay)
        assert_close(J.M, J0.M)

    # biaxial_material: R(-az) @ diag(exp(i ne kd), exp(i no kd)) @ R(az)
    def test_biaxial_material(self, dims):
        ne, no = rand(dims, 1.4, 1.6), rand(dims, 1.4, 1.6)
        d, wl = rand(dims, 0.5, 2), rand(dims, 0.4, 0.8)
        az = rand_angle(dims)
        J = Jones_matrix().biaxial_material(ne=ne, no=no, thickness=d,
                                            wavelength=wl, azimuth=az)
        assert_obj_shape(J, dims)
        kd = 2 * np.pi * d / wl
        c, s = np.cos(az), np.sin(az)
        ee, eo = np.exp(1j * ne * kd), np.exp(1j * no * kd)
        M = np.array([[ee * c**2 + eo * s**2, (ee - eo) * c * s],
                      [(ee - eo) * c * s, ee * s**2 + eo * c**2]])
        assert_close(obj_matrix(J), M)

    def test_biaxial_material_rotation(self, dims):
        ne, no, rotation = 1.5, 1.6, rand_angle(dims, 0, 90)
        J = Jones_matrix().biaxial_material(ne=ne, no=no, rotation=rotation,
                                            thickness=1, wavelength=0.5)
        assert_obj_shape(J, dims)
        ne_eff = 1 / np.sqrt(np.cos(rotation)**2 / ne**2 +
                             np.sin(rotation)**2 / no**2)
        kd = 2 * np.pi * 1 / 0.5
        ee = np.exp(1j * ne_eff * kd)
        eo, z = np.exp(1j * no * kd) * np.ones_like(ee), np.zeros_like(ee)
        assert_close(obj_matrix(J), np.array([[ee, z], [z, eo]]))

    def test_biaxial_material_mixed(self, dims_array):
        d = rand(dims_array, 0.5, 2)
        J = Jones_matrix().biaxial_material(ne=1.5, no=1.6, thickness=d,
                                            wavelength=0.5, azimuth=0.3)
        assert_obj_shape(J, dims_array)
        kd = 2 * np.pi * d / 0.5
        c, s = np.cos(0.3), np.sin(0.3)
        ee, eo = np.exp(1.5j * kd), np.exp(1.6j * kd)
        M = np.array([[ee * c**2 + eo * s**2, (ee - eo) * c * s],
                      [(ee - eo) * c * s, ee * s**2 + eo * c**2]])
        assert_close(obj_matrix(J), M)

    def test_biaxial_material_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Jones_matrix().biaxial_material(ne=rand(dims_array, 1, 2),
                                            thickness=rand(BAD_SHAPE))

    def test_biaxial_material_retarder(self):
        # A wave plate of retardance 90 deg: (ne - no) * d = lambda / 4
        J = Jones_matrix().biaxial_material(ne=1.5, no=1.75, thickness=1,
                                            wavelength=1)
        assert_close(J.parameters.retardance(), 90 * degrees)

    # general_eigenstates
    def test_general_eigenstates_homogeneous(self, dims):
        E1 = random_vector(dims)
        p1, p2 = rand(dims, 0.5, 1), rand(dims, 0.1, 0.5)
        R = rand_angle(dims, 0, 170)
        J = Jones_matrix().general_eigenstates(E1, p1=p1, p2=p2, ret=R)
        assert_obj_shape(J, dims)
        alpha, delay = E1.parameters.charac_angles()
        J0 = Jones_matrix().diattenuator_retarder_charac_angles(
            p1=p1, p2=p2, ret=R, alpha=alpha, delay=delay)
        assert_close(J.M, J0.M)

    def test_general_eigenstates_inhomogeneous(self, dims):
        E1, E2 = random_vector(dims), random_vector(dims)
        p1, p2 = rand(dims, 0.5, 1), rand(dims, 0.1, 0.5)
        J = Jones_matrix().general_eigenstates(E1, E2, p1=p1, p2=p2, ret=0)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J * E1), p1 * obj_matrix(E1))
        assert_close(obj_matrix(J * E2), p2 * obj_matrix(E2))

    def test_general_eigenstates_inhomogeneous_global_phase(self):
        E1, E2 = random_vector(None), random_vector(None)
        J = Jones_matrix().general_eigenstates(E1, E2, p1=0.8, p2=0.3, ret=0,
                                               global_phase=1)
        assert_close((J * E1).M, (E1 * (0.8 * np.exp(1j))).M)

    def test_general_eigenstates_inhomogeneous_retardance_sign(self):
        E1 = Jones_vector().linear_light(azimuth=0)
        E2 = Jones_vector().linear_light(azimuth=90 * degrees)
        J1 = Jones_matrix().general_eigenstates(E1, E2, p1=1, p2=1,
                                                ret=60 * degrees)
        J2 = Jones_matrix().general_eigenstates(E1, p1=1, p2=1,
                                                ret=60 * degrees)
        assert_close(J1.M, J2.M)

    def test_general_eigenstates_inhomogeneous_retardance(self, dims):
        # E1 is the fast state: J E1 = p1 E1, J E2 = p2 exp(-i R) E2
        E1, E2 = random_vector(dims), random_vector(dims)
        R = rand_angle(dims, 10, 170)
        J = Jones_matrix().general_eigenstates(E1, E2, p1=0.9, p2=0.4, ret=R)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J * E1), 0.9 * obj_matrix(E1))
        assert_close(obj_matrix(J * E2),
                     0.4 * np.exp(-1j * R) * obj_matrix(E2))

    def test_general_eigenstates_inhomogeneous_scalar_shape(self):
        # Number parameters: the shape is taken from the eigenstates
        E1, E2 = random_vector((3, 4)), random_vector((3, 4))
        J = Jones_matrix().general_eigenstates(E1, E2, p1=1, p2=0.5)
        assert_obj_shape(J, (3, 4))

    def test_general_eigenstates_mismatch(self, dims_array):
        E1, E2 = random_vector(dims_array), random_vector(BAD_SHAPE)
        with pytest.raises(ValueError):
            Jones_matrix().general_eigenstates(E1, E2)


################################################################################
# Operations
################################################################################


class TestOperations:

    def test_add(self, dims):
        J1, J2 = random_matrix(dims), random_matrix(dims)
        J3 = J1 + J2
        assert_obj_shape(J3, dims)
        assert_close(obj_matrix(J3), obj_matrix(J1) + obj_matrix(J2))

    def test_sub(self, dims):
        J1, J2 = random_matrix(dims), random_matrix(dims)
        J3 = J1 - J2
        assert_obj_shape(J3, dims)
        assert_close(obj_matrix(J3), obj_matrix(J1) - obj_matrix(J2))

    def test_add_0D_ND(self, dims_array):
        J1, J2 = random_matrix(None), random_matrix(dims_array)
        J3 = J1 + J2
        assert_obj_shape(J3, dims_array)
        assert_close(obj_matrix(J3),
                     np.einsum("ij,...->ij...", obj_matrix(J1),
                               np.ones(dims_array)) + obj_matrix(J2))

    def test_add_mismatch(self, dims_array):
        J1, J2 = random_matrix(dims_array), random_matrix(BAD_SHAPE)
        with pytest.raises(ValueError):
            J1 + J2

    def test_add_wrong_type(self):
        J = Jones_matrix().vacuum()
        with pytest.raises(ValueError):
            J + Jones_vector().linear_light()
        with pytest.raises(ValueError):
            J - 3

    # Multiplication by matrices: (J1 J2)_ik = sum_j J1_ij J2_jk
    def test_mul_matrix(self, dims):
        J1, J2 = random_matrix(dims), random_matrix(dims)
        J3 = J1 * J2
        assert isinstance(J3, Jones_matrix)
        assert_obj_shape(J3, dims)
        assert_close(obj_matrix(J3),
                     np.einsum("ij...,jk...->ik...", obj_matrix(J1),
                               obj_matrix(J2)))

    def test_mul_matrix_0D_ND(self, dims_array):
        J1, J2 = random_matrix(None), random_matrix(dims_array)
        M1, M2 = obj_matrix(J1), obj_matrix(J2)
        J3 = J1 * J2
        assert_obj_shape(J3, dims_array)
        assert_close(obj_matrix(J3), np.einsum("ij,jk...->ik...", M1, M2))
        J3 = J2 * J1
        assert_obj_shape(J3, dims_array)
        assert_close(obj_matrix(J3), np.einsum("ij...,jk->ik...", M2, M1))

    def test_mul_matrix_not_commutative(self):
        P = Jones_matrix().diattenuator_perfect(azimuth=0)
        Q = Jones_matrix().quarter_waveplate(azimuth=45 * degrees)
        assert not np.allclose((P * Q).M, (Q * P).M)

    def test_mul_matrix_crossed_polarizers(self):
        P1 = Jones_matrix().diattenuator_perfect(azimuth=0)
        P2 = Jones_matrix().diattenuator_perfect(azimuth=90 * degrees)
        assert_close((P1 * P2).M, np.zeros((2, 2, 1)))

    def test_mul_matrix_mismatch(self, dims_array):
        J1, J2 = random_matrix(dims_array), random_matrix(BAD_SHAPE)
        with pytest.raises(ValueError):
            J1 * J2

    # Multiplication by vectors: (J E)_i = sum_j J_ij E_j
    def test_mul_vector(self, dims):
        J, E = random_matrix(dims), random_vector(dims)
        E2 = J * E
        assert isinstance(E2, Jones_vector)
        assert_obj_shape(E2, dims)
        assert_close(obj_matrix(E2),
                     np.einsum("ij...,j...->i...", obj_matrix(J),
                               obj_matrix(E)))

    def test_mul_vector_0D_ND(self, dims_array):
        J, E = random_matrix(None), random_vector(dims_array)
        E2 = J * E
        assert_obj_shape(E2, dims_array)
        assert_close(obj_matrix(E2),
                     np.einsum("ij,j...->i...", obj_matrix(J), obj_matrix(E)))
        J, E = random_matrix(dims_array), random_vector(None)
        E2 = J * E
        assert_obj_shape(E2, dims_array)
        assert_close(obj_matrix(E2),
                     np.einsum("ij...,j->i...", obj_matrix(J), obj_matrix(E)))

    def test_mul_vector_mismatch(self, dims_array):
        J, E = random_matrix(dims_array), random_vector(BAD_SHAPE)
        with pytest.raises(ValueError):
            J * E

    def test_mul_vector_Malus(self, dims):
        theta = rand_angle(dims)
        P = Jones_matrix().diattenuator_perfect(azimuth=theta)
        E = Jones_vector().linear_light(azimuth=0)
        E2 = P * E
        assert_obj_shape(E2, dims)
        assert_close(E2.parameters.intensity(), np.cos(theta)**2)

    def test_mul_stokes_wrong(self):
        J = Jones_matrix().vacuum()
        with pytest.raises(ValueError):
            J * Stokes().linear_light()

    # Multiplication by numbers and arrays
    @pytest.mark.parametrize("number", [2, 0.5, 1j, np.float64(3)])
    def test_mul_number(self, dims, number):
        J = random_matrix(dims)
        for J2 in (J * number, number * J):
            assert_obj_shape(J2, dims)
            assert_close(obj_matrix(J2), obj_matrix(J) * number)

    def test_mul_array(self, dims_array):
        J = random_matrix(dims_array)
        a = rand(dims_array)
        for J2 in (J * a, a * J):
            assert_obj_shape(J2, dims_array)
            assert_close(obj_matrix(J2), obj_matrix(J) * a)

    def test_mul_array_0D_object(self, dims_array):
        J = random_matrix(None)
        a = rand(dims_array)
        for J2 in (J * a, a * J):
            assert_obj_shape(J2, dims_array)
            assert_close(obj_matrix(J2),
                         np.einsum("ij,...->ij...", obj_matrix(J), a))

    def test_mul_array_mismatch(self, dims_array):
        J = random_matrix(dims_array)
        with pytest.raises(ValueError):
            J * rand(BAD_SHAPE)
        with pytest.raises(ValueError):
            rand(BAD_SHAPE) * J

    def test_div(self, dims):
        J = random_matrix(dims)
        J2 = J / 2
        assert_obj_shape(J2, dims)
        assert_close(obj_matrix(J2), obj_matrix(J) / 2)

    def test_div_array(self, dims_array):
        J = random_matrix(dims_array)
        a = rand(dims_array, 1, 2)
        J2 = J / a
        assert_obj_shape(J2, dims_array)
        assert_close(obj_matrix(J2), obj_matrix(J) / a)

    def test_div_array_0D_object(self, dims_array):
        J = random_matrix(None)
        a = rand(dims_array, 1, 2)
        J2 = J / a
        assert_obj_shape(J2, dims_array)
        assert_close(obj_matrix(J2),
                     np.einsum("ij,...->ij...", obj_matrix(J), 1 / a))

    def test_div_mismatch(self, dims_array):
        J = random_matrix(dims_array)
        with pytest.raises(ValueError):
            J / rand(BAD_SHAPE)

    def test_eq(self, dims):
        J = random_matrix(dims)
        cond = J == J.copy()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        assert not np.any(J == (2 * J))
        assert not (J == 3)

    # Indexing
    def test_getitem_1D(self):
        J = random_matrix((5, ))
        J2 = J[1:3]
        assert_obj_shape(J2, (2, ))
        assert_close(J2.M, J.M[:, :, 1:3])
        J3 = J[2]
        assert J3.size == 1
        assert_close(J3.M, J.M[:, :, 2:3])

    def test_getitem_ND(self):
        J = random_matrix((3, 4))
        M = obj_matrix(J)
        J2 = J[1, :]
        assert J2.size == 4
        assert_close(J2.M, M[:, :, 1, :])
        J3 = J[1, 2]
        assert J3.size == 1
        assert_close(J3.M[:, :, 0], M[:, :, 1, 2])

    def test_getitem_ND_bool(self):
        J = random_matrix((3, 4))
        cond = rand((3, 4)) > 0.5
        J2 = J[cond]
        assert J2.size == np.sum(cond)
        assert_close(J2.M, obj_matrix(J)[:, :, cond])

    def test_setitem_1D(self):
        J = random_matrix((5, ))
        M = J.M.copy()
        J0 = Jones_matrix().vacuum()
        J[2] = J0
        M[:, :, 2] = J0.M[:, :, 0]
        assert_close(J.M, M)

    def test_setitem_slice(self):
        J = random_matrix((5, ))
        M = J.M.copy()
        J0 = Jones_matrix().vacuum()
        J[1:3] = J0
        M[:, :, 1:3] = J0.M
        assert_close(J.M, M)

    def test_setitem_ND(self):
        J = random_matrix((3, 4))
        M = obj_matrix(J).copy()
        J0 = Jones_matrix().vacuum()
        J[1, 2] = J0
        M[:, :, 1, 2] = J0.M[:, :, 0]
        assert_close(obj_matrix(J), M)

    def test_setitem_wrong_type(self):
        J = random_matrix((3, ))
        with pytest.raises(ValueError):
            J[0] = Jones_vector().linear_light()

    def test_iter_len(self):
        J = random_matrix((5, ))
        assert len(J) == 5
        elems = [j for j in J]
        assert len(elems) == 5
        for ind, j in enumerate(elems):
            assert_close(j.M[:, :, 0], J.M[:, :, ind])

    def test_repr(self, dims):
        J = random_matrix(dims)
        assert isinstance(repr(J), str)
        assert "empty" in repr(Jones_matrix("E"))


################################################################################
# Manipulation
################################################################################


class TestManipulation:

    # rotate: R(-angle) @ M @ R(angle), with R(t) = [[cos t, sin t],
    # [-sin t, cos t]]
    def test_rotate(self, dims):
        J = random_matrix(dims)
        M = obj_matrix(J).copy()
        angle = rand_angle(dims, 0, 180)
        J.rotate(angle=angle)
        assert_obj_shape(J, dims)
        c, s = np.cos(angle), np.sin(angle)
        R_pos, R_neg = np.array([[c, s], [-s, c]]), np.array([[c, -s], [s, c]])
        assert_close(obj_matrix(J), np.einsum(
            "ij...,jk...,kl...->il...", R_neg, M, R_pos))

    def test_rotate_number(self, dims):
        J = random_matrix(dims)
        M = obj_matrix(J).copy()
        J.rotate(angle=30 * degrees)
        assert_obj_shape(J, dims)
        c, s = np.cos(30 * degrees), np.sin(30 * degrees)
        R_pos, R_neg = np.array([[c, s], [-s, c]]), np.array([[c, -s], [s, c]])
        assert_close(obj_matrix(J), np.einsum(
            "ij,jk...,kl->il...", R_neg, M, R_pos))

    def test_rotate_0D_object_ND_angle(self, dims_array):
        J = random_matrix(None)
        M = obj_matrix(J).copy()
        angle = rand_angle(dims_array)
        J.rotate(angle=angle)
        assert_obj_shape(J, dims_array)
        c, s = np.cos(angle), np.sin(angle)
        R_pos, R_neg = np.array([[c, s], [-s, c]]), np.array([[c, -s], [s, c]])
        assert_close(obj_matrix(J), np.einsum(
            "ij...,jk,kl...->il...", R_neg, M, R_pos))

    def test_rotate_polarizer(self):
        J = Jones_matrix().diattenuator_perfect(azimuth=0)
        J.rotate(angle=30 * degrees)
        J2 = Jones_matrix().diattenuator_perfect(azimuth=30 * degrees)
        assert_close(J.M, J2.M)

    def test_rotate_keep(self):
        J = random_matrix((5, ))
        M = J.M.copy()
        J2 = J.rotate(angle=10 * degrees, keep=True)
        assert_close(J.M, M)
        assert J2 is not J
        J3 = J.rotate(angle=10 * degrees, keep=False)
        assert J3 is J

    def test_rotate_no_rotation(self, capsys):
        J = Jones_matrix().mirror()
        M = J.M.copy()
        J.rotate(angle=30 * degrees)
        assert_close(J.M, M)
        assert "Warning" in capsys.readouterr().out

    def test_rotate_mismatch(self, dims_array):
        J = random_matrix(dims_array)
        with pytest.raises(ValueError):
            J.rotate(angle=rand(BAD_SHAPE))

    # reciprocal: X @ M^T @ X, with X = diag(1, -1)
    def test_reciprocal(self, dims, request):
        J = random_matrix(dims)
        M = obj_matrix(J).copy()
        J.reciprocal()
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J),
                     np.array([[M[0, 0], -M[1, 0]], [-M[0, 1], M[1, 1]]]))

    def test_reciprocal_global_phase(self, dims):
        J = random_matrix(dims)
        M = obj_matrix(J).copy()
        gp = rand_angle(dims, 0, 360)
        J2 = J.reciprocal(keep=True, global_phase=gp)
        assert_obj_shape(J2, dims)
        assert_close(obj_matrix(J), M)
        expected = np.array([[M[0, 0], -M[1, 0]], [-M[0, 1], M[1, 1]]])
        assert_close(obj_matrix(J2), expected * np.exp(1j * gp))

    def test_transpose(self, dims):
        J = random_matrix(dims)
        M = obj_matrix(J).copy()
        gp = rand_angle(dims, 0, 360)
        J.transpose(global_phase=gp)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), np.swapaxes(M, 0, 1) * np.exp(1j * gp))

    def test_transpose_keeps_shape(self, dims, request):
        J = random_matrix(dims)
        M = obj_matrix(J).copy()
        J.transpose()
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), np.swapaxes(M, 0, 1))

    def test_hermitian(self, dims, request):
        J = random_matrix(dims)
        M = obj_matrix(J).copy()
        J2 = J.hermitian(keep=True)
        assert_obj_shape(J2, dims)
        assert_close(obj_matrix(J2), np.conj(np.swapaxes(M, 0, 1)))
        assert_close(obj_matrix(J), M)

    def test_inverse(self, dims):
        J = random_matrix(dims)
        J2 = J.inverse(keep=True)
        assert_obj_shape(J2, dims)
        assert_close((J2 * J).M, Jones_matrix().vacuum(length=J.size).M)
        Minv = np.moveaxis(np.linalg.inv(np.moveaxis(J.M, -1, 0)), 0, -1)
        assert_close(J2.M, Minv)

    def test_inverse_global_phase(self, dims):
        J = random_matrix(dims)
        Minv = np.moveaxis(np.linalg.inv(np.moveaxis(J.M, -1, 0)), 0, -1)
        gp = rand_angle(dims, 0, 360)
        J.inverse(global_phase=gp)
        assert_obj_shape(J, dims)
        assert_close(J.M, Minv * np.exp(1j * np.ravel(gp)))

    def test_add_global_phase_mismatch_in_transpose(self, dims_array):
        J = random_matrix(dims_array)
        with pytest.raises(ValueError):
            J.transpose(global_phase=rand(BAD_SHAPE))

    # sum / prod
    def test_sum_all(self, dims):
        J = random_matrix(dims)
        J2 = J.sum(keep=True)
        assert J2.size == 1
        assert_close(J2.M[:, :, 0], np.sum(J.M, axis=2))

    def test_sum_axis(self):
        J = random_matrix((2, 3, 2))
        M = obj_matrix(J)
        J2 = J.sum(axis=1, keep=True)
        assert_obj_shape(J2, (2, 2))
        assert_close(obj_matrix(J2), np.sum(M, axis=3))
        J3 = J.sum(axis=(0, 2), keep=True)
        assert_obj_shape(J3, (3, ))
        assert_close(obj_matrix(J3), np.sum(M, axis=(2, 4)))

    def test_sum_axis_wrong(self):
        J = random_matrix((3, 4))
        with pytest.raises(ValueError):
            J.sum(axis=2)

    def test_prod_all(self, dims):
        J = random_matrix(dims)
        J2 = J.prod(keep=True)
        assert J2.size == 1
        expected = J.M[:, :, 0]
        for ind in range(1, J.size):
            expected = expected @ J.M[:, :, ind]
        assert_close(J2.M[:, :, 0], expected)

    def test_prod_axis(self):
        J = random_matrix((2, 3, 2))
        M = obj_matrix(J)
        J2 = J.prod(axis=1, keep=True)
        assert_obj_shape(J2, (2, 2))
        expected = np.zeros((2, 2, 2, 2), dtype=complex)
        for i in range(2):
            for k in range(2):
                expected[:, :, i, k] = (M[:, :, i, 0, k] @ M[:, :, i, 1, k] @
                                        M[:, :, i, 2, k])
        assert_close(obj_matrix(J2), expected)

    # global phase (py_pol convention: the global phase is the phase of M00)
    def test_remove_global_phase(self, dims):
        J = random_matrix(dims)
        M = obj_matrix(J).copy()
        J.remove_global_phase()
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), M * np.exp(-1j * np.angle(M[0, 0])))
        assert_close(np.imag(J.M[0, 0]), np.zeros(J.size))

    def test_remove_global_phase_keep(self):
        J = random_matrix((3, ))
        M = J.M.copy()
        J2 = J.remove_global_phase(keep=True)
        assert_close(J.M, M)
        assert_close(J2.M, M * np.exp(-1j * np.angle(M[0, 0])))

    def test_add_global_phase(self, dims):
        J = random_matrix(dims)
        M = obj_matrix(J).copy()
        phase = rand_angle(dims, 0, 360)
        J.add_global_phase(global_phase=phase)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), M * np.exp(1j * phase))

    def test_add_global_phase_number(self, dims):
        J = random_matrix(dims)
        M = obj_matrix(J).copy()
        J.add_global_phase(global_phase=1)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J), M * np.exp(1j))

    def test_add_global_phase_0D_object(self, dims_array):
        J = random_matrix(None)
        M = obj_matrix(J).copy()
        phase = rand_angle(dims_array, 0, 360)
        J.add_global_phase(global_phase=phase)
        assert_obj_shape(J, dims_array)
        assert_close(obj_matrix(J),
                     np.einsum("ij,...->ij...", M, np.exp(1j * phase)))

    def test_add_global_phase_mismatch(self, dims_array):
        J = random_matrix(dims_array)
        with pytest.raises(ValueError):
            J.add_global_phase(global_phase=rand(BAD_SHAPE))

    def test_set_global_phase(self, dims):
        J = random_matrix(dims)
        M = obj_matrix(J).copy()
        phase = rand_angle(dims, 0, 360)
        J.set_global_phase(global_phase=phase)
        assert_obj_shape(J, dims)
        assert_close(obj_matrix(J),
                     M * np.exp(1j * (phase - np.angle(M[0, 0]))))
        assert_angle_close(J.parameters.global_phase(), phase,
                           period=2 * np.pi)

    def test_set_global_phase_mismatch(self, dims_array):
        J = random_matrix(dims_array)
        with pytest.raises(ValueError):
            J.set_global_phase(global_phase=rand(BAD_SHAPE))

    # Parent methods
    def test_copy(self):
        J = random_matrix((3, ))
        M = J.M.copy()
        J2 = J.copy()
        J2.M = 2 * J2.M
        assert_close(J.M, M)
        assert len(J.copy(N=3)) == 3

    def test_stretch(self):
        J = random_matrix(None)
        M = obj_matrix(J).copy()
        J.stretch(length=4)
        assert_obj_shape(J, (4, ))
        assert_close(J.M, np.einsum("ij,k->ijk", M, np.ones(4)))

    def test_reshape_flatten_shape_like(self):
        J = random_matrix((12, ))
        M = J.M.copy()
        J.reshape((3, 4))
        assert_obj_shape(J, (3, 4))
        assert_close(obj_matrix(J), M.reshape(2, 2, 3, 4))
        J.flatten()
        assert_obj_shape(J, (12, ))
        J.shape_like(random_matrix((2, 6)))
        assert_obj_shape(J, (2, 6))
        with pytest.raises(ValueError):
            J.reshape((5, ))

    def test_get_list(self):
        J = random_matrix((3, ))
        lst = J.get_list()
        assert len(lst) == 3
        for ind in range(3):
            assert_close(lst[ind], J.M[:, :, ind])
        J0 = random_matrix(None)
        assert_close(J0.get_list(), J0.M[:, :, 0])

    def test_concatenate(self):
        J1, J2 = random_matrix((3, )), random_matrix((2, ))
        M1, M2 = J1.M.copy(), J2.M.copy()
        J1.concatenate([J2])
        assert_obj_shape(J1, (5, ))
        assert_close(J1.M, np.concatenate((M1, M2), axis=2))
        with pytest.raises(ValueError):
            J1.concatenate([Jones_vector().linear_light()])

    def test_flip(self):
        J = random_matrix((4, ))
        M = J.M.copy()
        J.flip()
        assert_close(J.M, M[:, :, ::-1])

    def test_flip_axis(self):
        J = random_matrix((3, 4))
        M = obj_matrix(J).copy()
        J.flip(axis=1)
        assert_obj_shape(J, (3, 4))
        assert_close(obj_matrix(J), M[:, :, :, ::-1])

    def test_clear(self):
        J = random_matrix((3, ))
        J.clear()
        assert J.size == 1
        assert_close(J.M, np.zeros((2, 2, 1)))


################################################################################
# Parameters
################################################################################


class TestParameters:

    def test_matrix(self, dims):
        J = random_matrix(dims)
        Mp = J.parameters.matrix()
        assert_close(Mp, obj_matrix(J) if is_nd(dims) else J.M)

    def test_matrix_shape(self):
        J = random_matrix((12, ))
        assert_close(J.parameters.matrix(shape=(3, 4)),
                     J.M.reshape(2, 2, 3, 4))

    def test_components(self, dims):
        J = random_matrix(dims)
        M = obj_matrix(J)
        comps = J.parameters.components()
        for c, expected in zip(comps, (M[0, 0], M[0, 1], M[1, 0], M[1, 1])):
            assert_param_shape(c, dims)
            assert_close(c, expected)

    def test_components_out_number_false(self):
        J = random_matrix(None)
        J00, _, _, _ = J.parameters.components(out_number=False)
        assert np.shape(J00) == (1, )

    def test_components_shape(self):
        J = random_matrix((12, ))
        J00, _, _, _ = J.parameters.components(shape=(3, 4))
        assert_close(J00, J.M[0, 0].reshape(3, 4))
        J00, _, _, _ = J.parameters.components(shape_like=random_matrix((2, 6)))
        assert np.shape(J00) == (2, 6)

    def test_components_verbose(self, capsys):
        J = random_matrix((3, ))
        J.parameters.components(verbose=True)
        assert len(capsys.readouterr().out) > 0

    # det, trace, norm
    def test_det(self, dims):
        J = random_matrix(dims)
        M = obj_matrix(J)
        d = J.parameters.det()
        assert_param_shape(d, dims)
        assert_close(d, M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0])

    def test_trace(self, dims):
        J = random_matrix(dims)
        M = obj_matrix(J)
        t = J.parameters.trace()
        assert_param_shape(t, dims)
        assert_close(t, M[0, 0] + M[1, 1])

    def test_norm(self, dims):
        J = random_matrix(dims)
        n = J.parameters.norm()
        assert_param_shape(n, dims)
        assert_close(n, np.sqrt(np.sum(np.abs(obj_matrix(J))**2, axis=(0, 1))))

    def test_det_trace_norm_out_number_false(self):
        J = random_matrix(None)
        for fun in (J.parameters.det, J.parameters.trace, J.parameters.norm):
            assert np.shape(fun(out_number=False)) == (1, )

    def test_det_shape_like(self):
        J = random_matrix((12, ))
        assert np.shape(J.parameters.det(shape=(3, 4))) == (3, 4)
        assert np.shape(J.parameters.trace(
            shape_like=random_matrix((4, 3)))) == (4, 3)

    def test_verbose(self, capsys):
        J = random_matrix((3, ))
        J.parameters.det(verbose=True)
        J.parameters.norm(verbose=True)
        assert len(capsys.readouterr().out) > 0

    # global_phase
    def test_global_phase(self, dims):
        J = random_matrix(dims)
        gp = J.parameters.global_phase()
        assert_param_shape(gp, dims)
        assert_close(gp, np.mod(np.angle(obj_matrix(J)[0, 0]), 2 * np.pi))

    def test_global_phase_created(self, dims):
        gp = rand_angle(dims, 0, 360)
        J = Jones_matrix().diattenuator_linear(p1=1, p2=0.5,
                                               azimuth=rand_angle(dims),
                                               global_phase=gp)
        assert_angle_close(J.parameters.global_phase(), gp, period=2 * np.pi)

    # eigenvalues / eigenstates (v1 + v2 = trace, v1 * v2 = det, J e = v e)
    def test_eigenvalues(self, dims, request):
        J = random_matrix(dims)
        v1, v2 = J.parameters.eigenvalues()
        assert_param_shape(v1, dims)
        assert_param_shape(v2, dims)
        assert_close(v1 + v2, J.parameters.trace())
        assert_close(v1 * v2, J.parameters.det())

    def test_eigenvalues_values(self, dims):
        J = random_matrix(dims)
        v1, v2 = J.parameters.eigenvalues(out_number=False)
        assert_close(np.ravel(v1 + v2),
                     J.parameters.trace(shape=False, out_number=False))
        assert_close(np.ravel(v1 * v2),
                     J.parameters.det(shape=False, out_number=False))

    def test_eigenvalues_diattenuator(self, dims):
        J, p = random_diattenuator(dims)
        v1, v2 = J.parameters.eigenvalues(out_number=False)
        vals = np.sort(np.real(np.array([np.ravel(v1), np.ravel(v2)])),
                       axis=0)
        assert_close(vals[0], np.ravel(as_array(p["p2"], dims)))
        assert_close(vals[1], np.ravel(as_array(p["p1"], dims)))

    def test_eigenvalues_out_number(self):
        J = Jones_matrix().diattenuator_linear(p1=1, p2=0.5)
        for v in J.parameters.eigenvalues() + J.parameters.eig()[:2]:
            assert np.ndim(v) == 0
        for v in (J.parameters.eigenvalues(out_number=False) +
                  J.parameters.eig(out_number=False)[:2]):
            assert np.shape(v) == (1, )

    def test_eig(self, dims, request):
        J = random_matrix(dims)
        v1, v2, e1, e2 = J.parameters.eig()
        assert_param_shape(v1, dims)
        shape_e = (2, ) if dims is None else (2, ) + dims
        assert np.shape(e1) == shape_e
        for v, e in ((v1, e1), (v2, e2)):
            E = Jones_vector().from_components(e[0], e[1])
            assert_close(obj_matrix(J * E), v * obj_matrix(E))

    def test_eig_values(self, dims):
        J = random_matrix(dims)
        v1, v2, e1, e2 = J.parameters.eig(out_number=False)
        sh = () if dims is None else dims
        for v, e in ((v1, e1), (v2, e2)):
            e = np.reshape(e, (2, ) + sh)
            E = Jones_vector().from_components(e[0], e[1])
            assert_close(obj_matrix(J * E), np.reshape(v, sh) * obj_matrix(E))

    def test_eig_as_objects(self, dims):
        J = random_matrix(dims)
        v1, v2, E1, E2 = J.parameters.eig(as_objects=True, out_number=False)
        assert isinstance(E1, Jones_vector)
        assert_obj_shape(E1, dims)
        sh = () if dims is None else dims
        for v, E in ((v1, E1), (v2, E2)):
            assert_close(obj_matrix(J * E), np.reshape(v, sh) * obj_matrix(E))

    def test_eigenstates(self, dims):
        J = random_matrix(dims)
        E1, E2 = J.parameters.eigenstates()
        assert isinstance(E1, Jones_vector)
        assert_obj_shape(E1, dims)
        assert_obj_shape(E2, dims)
        for E in (E1, E2):
            e, Je = obj_matrix(E), obj_matrix(J * E)
            # J e must be proportional to e
            assert_close(Je[0] * e[1] - Je[1] * e[0], np.zeros(np.shape(e)[1:]))

    def test_eigenvectors(self, dims):
        J = random_matrix(dims)
        e1, e2 = J.parameters.eigenvectors()
        for E in (e1, e2):
            if not isinstance(E, Jones_vector):
                E = Jones_vector().from_components(E[0], E[1])
            e, Je = obj_matrix(E), obj_matrix(J * E)
            assert_close(Je[0] * e[1] - Je[1] * e[0], np.zeros(np.shape(e)[1:]))

    def test_eigenvectors_arrays_verbose(self, capsys):
        J = random_matrix((3, ))
        e1, e2 = J.parameters.eigenvectors(verbose=True)
        assert isinstance(e1, np.ndarray)
        assert np.shape(e1) == (2, 3)
        assert len(capsys.readouterr().out) > 0

    def test_eigenvectors_eigenvalues(self, dims):
        J = random_matrix(dims)
        v1, v2 = J.parameters.eigenvalues(out_number=False, shape=False)
        e1, e2 = J.parameters.eigenvectors(shape=False)
        assert np.shape(e1) == (2, size_of(dims))
        for v, e in ((v1, e1), (v2, e2)):
            E = Jones_vector().from_matrix(e)
            assert_close((J.copy().flatten() * E).M, v * E.M)

    def test_eigenstates_known(self):
        J = Jones_matrix().diattenuator_linear(p1=1, p2=0.5, azimuth=0)
        E1, E2 = J.parameters.eigenstates()
        # The eigenstates are the X and Y linear states
        for E in (E1, E2):
            assert_close(E.parameters.ellipticity_angle(), 0.0)
        assert_close(np.sort([E1.parameters.azimuth(),
                              E2.parameters.azimuth()]),
                     np.array([0, 90 * degrees]))

    # transmissions (Tmax, Tmin are the squared singular values of J)
    def test_transmissions(self, dims):
        J = random_matrix(dims)
        Tmax, Tmin = J.parameters.transmissions()
        assert_param_shape(Tmax, dims)
        assert_param_shape(Tmin, dims)
        s = np.linalg.svd(np.moveaxis(J.M, -1, 0), compute_uv=False)
        assert_close(np.ravel(Tmax), s[:, 0]**2)
        assert_close(np.ravel(Tmin), s[:, 1]**2)

    def test_transmissions_field_all(self, dims):
        J = random_matrix(dims)
        Tmax, Tmin = J.parameters.transmissions(kind="intensity")
        p1, p2 = J.parameters.transmissions(kind="field")
        assert_param_shape(p1, dims)
        assert_close(p1, np.sqrt(Tmax))
        assert_close(p2, np.sqrt(Tmin))
        Tmax2, Tmin2, p1, p2 = J.parameters.transmissions(kind="all")
        assert_close(Tmax2, Tmax)
        assert_close(Tmin2, Tmin)
        assert_close(p1, np.sqrt(Tmax))
        assert_close(p2, np.sqrt(Tmin))

    def test_transmissions_diattenuator(self, dims):
        J, p = random_diattenuator(dims)
        Tmax, Tmin = J.parameters.transmissions()
        assert_close(Tmax, p["p1"]**2)
        assert_close(Tmin, p["p2"]**2)

    def test_transmissions_out_number_shape(self, capsys):
        J = random_matrix(None)
        Tmax, _ = J.parameters.transmissions(out_number=False)
        assert np.shape(Tmax) == (1, )
        J = random_matrix((12, ))
        Tmax, _ = J.parameters.transmissions(shape=(3, 4))
        assert np.shape(Tmax) == (3, 4)
        J.parameters.transmissions(kind="all", verbose=True)
        assert len(capsys.readouterr().out) > 0

    def test_mean_transmission_vacuum(self):
        assert_close(Jones_matrix().vacuum().parameters.mean_transmission(),
                     1.0)

    def test_mean_transmission(self, dims):
        J = random_matrix(dims)
        T = J.parameters.mean_transmission()
        assert_param_shape(T, dims)
        Tmax, Tmin = J.parameters.transmissions()
        assert_close(T, (Tmax + Tmin) / 2)

    def test_mean_transmission_shape(self, dims):
        J = random_matrix(dims)
        T = J.parameters.mean_transmission()
        assert_param_shape(T, dims)

    # diattenuation
    def test_diattenuation_homogeneous(self, dims):
        J, p = random_diattenuator(dims)
        D = J.parameters.diattenuation()
        assert_param_shape(D, dims)
        assert_close(D, (p["p1"]**2 - p["p2"]**2) / (p["p1"]**2 + p["p2"]**2))
        assert_close(J.parameters.polarizance(), D)

    def test_diattenuation_general(self, dims):
        J = random_matrix(dims)
        D = J.parameters.diattenuation()
        assert_param_shape(D, dims)
        Tmax, Tmin = J.parameters.transmissions()
        assert_close(D, (Tmax - Tmin) / (Tmax + Tmin))

    def test_diattenuation_known(self):
        assert_close(Jones_matrix().diattenuator_perfect().parameters.
                     diattenuation(), 1.0)
        assert_close(Jones_matrix().quarter_waveplate(azimuth=0.3).
                     parameters.diattenuation(), 0.0)

    def test_diattenuation_out_number_shape(self, capsys):
        J, _ = random_diattenuator(None)
        assert np.shape(J.parameters.diattenuation(out_number=False)) == (1, )
        J, _ = random_diattenuator((12, ))
        assert np.shape(J.parameters.diattenuation(shape=(3, 4))) == (3, 4)
        J.parameters.diattenuation(verbose=True)
        J.parameters.polarizance(verbose=True)
        assert len(capsys.readouterr().out) > 0

    # retardance
    def test_retardance_retarder(self, dims):
        R = rand_angle(dims, 5, 175)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        J = Jones_matrix().retarder_charac_angles(ret=R, alpha=alpha,
                                                  delay=delay)
        r = J.parameters.retardance()
        assert_param_shape(r, dims)
        assert_close(r, R)

    def test_retardance_diattenuator_retarder(self, dims):
        R = rand_angle(dims, 5, 175)
        J = Jones_matrix().diattenuator_retarder_linear(
            p1=rand(dims, 0.6, 1), p2=rand(dims, 0.1, 0.5), ret=R,
            azimuth=rand_angle(dims))
        r = J.parameters.retardance()
        assert_param_shape(r, dims)
        assert_close(r, R)

    def test_retardance_known(self):
        J = Jones_matrix().quarter_waveplate(azimuth=0.3)
        assert_close(J.parameters.retardance(), 90 * degrees)
        J = Jones_matrix().half_waveplate(azimuth=1.2)
        assert_close(J.parameters.retardance(), 180 * degrees)

    @pytest.mark.parametrize("J", [
        Jones_matrix().vacuum(),
        Jones_matrix().filter_amplifier(D=0.5),
        Jones_matrix().filter_amplifier(D=0.3, global_phase=1),
        Jones_matrix().filter_amplifier(D=1e-4),
    ])
    def test_isotropic_parameters(self, J):
        for method in ("val", "eig"):
            assert_close(J.parameters.inhomogeneity(method=method), 0.0)
        assert J.checks.is_homogeneous()
        assert_close(J.parameters.retardance(), 0.0)
        assert_close(J.parameters.diattenuation(), 0.0)

    def test_inhomogeneity_in_range(self, dims):
        J = random_matrix(dims)
        for method in ("val", "eig"):
            eta = J.parameters.inhomogeneity(method=method)
            assert_param_shape(eta, dims)
            assert np.all((eta >= 0) & (eta <= 1 + 1e-10))
        assert_close(J.parameters.inhomogeneity(method="val"),
                     J.parameters.inhomogeneity(method="eig"), tol=1e-5)

    def test_retardance_out_number_shape(self, capsys):
        J = Jones_matrix().retarder_linear(ret=1)
        assert np.shape(J.parameters.retardance(out_number=False)) == (1, )
        J = Jones_matrix().retarder_linear(ret=rand((12, ), 0.1, 3))
        assert np.shape(J.parameters.retardance(shape=(3, 4))) == (3, 4)
        J.parameters.retardance(verbose=True)
        assert len(capsys.readouterr().out) > 0

    # inhomogeneity
    @pytest.mark.parametrize("method", ["val", "eig"])
    def test_inhomogeneity_homogeneous(self, dims, method, request):
        J, _ = random_diattenuator(dims)
        eta = J.parameters.inhomogeneity(method=method)
        assert_param_shape(eta, dims)
        assert_close(eta, as_array(0.0, dims), tol=1e-5)

    @pytest.mark.parametrize("method", ["val", "eig"])
    def test_inhomogeneity_inhomogeneous(self, dims, method, request):
        # Eigenstates: X linear light and linear light at theta, so
        # eta = |<e1|e2>| = |cos(theta)|. The shape is given explicitly
        # because of the general_eigenstates N-D bug.
        theta = rand_angle(dims, 10, 80)
        E1 = Jones_vector().linear_light(azimuth=0 * theta)
        E2 = Jones_vector().linear_light(azimuth=theta)
        J = Jones_matrix().general_eigenstates(E1, E2, p1=1, p2=0.3, ret=0,
                                               shape=dims)
        eta = J.parameters.inhomogeneity(method=method)
        assert_param_shape(eta, dims)
        assert_close(eta, np.abs(np.cos(theta)))

    def test_inhomogeneity_wrong_method(self):
        J = random_matrix(None)
        with pytest.raises(ValueError):
            J.parameters.inhomogeneity(method="foo")

    def test_get_all(self, dims):
        J, _ = random_diattenuator(dims)
        d = J.parameters.get_all()
        assert isinstance(d, dict)
        for key in ("J00", "diattenuation", "retardance", "T_max", "det"):
            assert key in d

    def test_get_all_verbose(self, capsys):
        J, _ = random_diattenuator((3, ))
        J.parameters.get_all(verbose=True)
        assert len(capsys.readouterr().out) > 0


################################################################################
# Checks
################################################################################


class TestChecks:

    @pytest.mark.parametrize("method", [
        "is_physical", "is_homogeneous", "is_retarder", "is_diattenuator",
        "is_polarizer", "is_symmetric", "is_conjugate_symmetric"
    ])
    def test_checks_out_number(self, method):
        J = Jones_matrix().diattenuator_linear(p1=1, p2=0.5)
        cond = getattr(J.checks, method)()
        assert isinstance(cond, bool)
        cond = getattr(J.checks, method)(out_number=False)
        assert np.shape(cond) == (1, )

    def test_is_physical_all_info_out_number(self):
        J = Jones_matrix().vacuum()
        c1, c2 = J.checks.is_physical(all_info=True)
        assert isinstance(c1, bool) and isinstance(c2, bool)
        c1, c2 = J.checks.is_physical(all_info=True, out_number=False)
        assert np.shape(c1) == (1, ) and np.shape(c2) == (1, )

    def test_is_eigenstate_out_number(self):
        J = Jones_matrix().diattenuator_linear(p1=1, p2=0.5, azimuth=0.3)
        E = Jones_vector().general_azimuth_ellipticity(azimuth=0.3,
                                                       ellipticity=0.1)
        assert isinstance(J.checks.is_eigenstate(E), bool)
        assert np.shape(J.checks.is_eigenstate(E, out_number=False)) == (1, )

    def test_is_physical(self, dims, request):
        J, _ = random_diattenuator(dims)
        cond = J.checks.is_physical()
        assert np.all(cond)
        J = Jones_matrix().filter_amplifier(D=rand(dims, 1.5, 2))
        assert not np.any(J.checks.is_physical())
        assert_param_shape(cond, dims)

    def test_is_physical_all_info(self, dims, request):
        J = Jones_matrix().filter_amplifier(D=rand(dims, 1.1, 1.3))
        c1, c2 = J.checks.is_physical(all_info=True)
        assert not np.any(c1)  # |det| = D**2 > 1
        assert not np.any(c2)  # trace of J J^+ = 2 D**2 > 2
        assert_param_shape(c1, dims)

    def test_is_homogeneous(self, dims, request):
        J, _ = random_diattenuator(dims)
        cond = J.checks.is_homogeneous()
        assert np.all(cond)
        E1 = random_vector(dims)
        E2 = Jones_vector().linear_light(azimuth=rand_angle(dims, 10, 80) +
                                         E1.parameters.azimuth())
        J = Jones_matrix().general_eigenstates(E1, E2, p1=1, p2=0.5, ret=0)
        assert not np.any(J.checks.is_homogeneous())
        assert_param_shape(cond, dims)

    def test_is_retarder(self, dims, request):
        J = Jones_matrix().retarder_charac_angles(
            ret=rand_angle(dims, 0, 180), alpha=rand_angle(dims, 0, 90),
            delay=rand_angle(dims, 0, 360),
            global_phase=rand_angle(dims, 0, 360))
        cond = J.checks.is_retarder()
        assert np.all(cond)
        J, _ = random_diattenuator(dims)
        assert not np.any(J.checks.is_retarder())
        assert_param_shape(cond, dims)

    def test_is_diattenuator(self, dims, request):
        J, _ = random_diattenuator(dims)
        cond = J.checks.is_diattenuator()
        assert np.all(cond)
        J = Jones_matrix().retarder_linear(ret=rand_angle(dims, 10, 170),
                                           azimuth=rand_angle(dims))
        assert not np.any(J.checks.is_diattenuator())
        assert_param_shape(cond, dims)

    def test_is_polarizer(self, dims, request):
        J = Jones_matrix().diattenuator_linear(
            p1=rand(dims, 0.6, 1), p2=rand(dims, 0, 0.5),
            azimuth=rand_angle(dims), global_phase=rand_angle(dims, 0, 360))
        cond = J.checks.is_polarizer()
        assert np.all(cond)
        J = Jones_matrix().retarder_linear(ret=rand_angle(dims, 10, 170),
                                           azimuth=rand_angle(dims))
        assert not np.any(J.checks.is_polarizer())
        assert_param_shape(cond, dims)

    def test_is_symmetric(self, dims, request):
        J = Jones_matrix().diattenuator_retarder_linear(
            p1=1, p2=rand(dims, 0, 0.5), ret=rand_angle(dims),
            azimuth=rand_angle(dims))
        cond = J.checks.is_symmetric()
        assert np.all(cond)
        J = random_matrix(dims)
        assert not np.any(J.checks.is_symmetric())
        assert_param_shape(cond, dims)

    def test_is_conjugate_symmetric(self, dims, request):
        J, _ = random_diattenuator(dims)
        cond = J.checks.is_conjugate_symmetric()
        assert np.all(cond)
        J = Jones_matrix().retarder_linear(ret=rand_angle(dims, 10, 170),
                                           azimuth=rand_angle(dims))
        assert not np.any(J.checks.is_conjugate_symmetric())
        assert_param_shape(cond, dims)

    def test_checks_out_number_shape(self, capsys):
        J, _ = random_diattenuator((12, ))
        for fun in (J.checks.is_physical, J.checks.is_homogeneous,
                    J.checks.is_retarder, J.checks.is_diattenuator,
                    J.checks.is_symmetric, J.checks.is_conjugate_symmetric):
            assert np.shape(fun(shape=(3, 4))) == (3, 4)
            fun(verbose=True)
        assert len(capsys.readouterr().out) > 0

    def test_is_eigenstate(self, dims, request):
        J, p = random_diattenuator(dims)
        E = Jones_vector().general_azimuth_ellipticity(
            azimuth=p["azimuth"], ellipticity=p["ellipticity"])
        cond = J.checks.is_eigenstate(E)
        assert np.all(cond)
        E = Jones_vector().general_azimuth_ellipticity(
            azimuth=p["azimuth"] + 30 * degrees, ellipticity=p["ellipticity"])
        assert not np.any(J.checks.is_eigenstate(E))
        assert_param_shape(cond, dims)

    def test_is_eigenstate_zero_component(self):
        J = Jones_matrix().diattenuator_perfect(azimuth=0)
        E = Jones_vector().linear_light(azimuth=0)
        assert J.checks.is_eigenstate(E)
        # Blocked state (eigenvalue 0)
        E = Jones_vector().linear_light(azimuth=90 * degrees)
        assert J.checks.is_eigenstate(E)
        # Not an eigenstate
        E = Jones_vector().linear_light(azimuth=30 * degrees)
        assert not J.checks.is_eigenstate(E)

    def test_is_eigenstate_Stokes(self, dims):
        J, p = random_diattenuator(dims)
        S = Stokes().general_azimuth_ellipticity(azimuth=p["azimuth"],
                                                 ellipticity=p["ellipticity"])
        cond = J.checks.is_eigenstate(S)
        assert_param_shape(cond, dims)
        assert np.all(cond)
        S = Stokes().general_azimuth_ellipticity(
            azimuth=p["azimuth"] + 30 * degrees, ellipticity=p["ellipticity"])
        assert not np.any(J.checks.is_eigenstate(S))

    def test_is_eigenstate_Stokes_partially_polarized(self):
        J = Jones_matrix().vacuum()
        S = Stokes().general_azimuth_ellipticity(
            azimuth=0.3, ellipticity=0.1, degree_pol=np.array([1, 0.5, 0.1]))
        assert_close(J.checks.is_eigenstate(S), np.array([True, False, False]))

    def test_get_all(self):
        J, _ = random_diattenuator((3, ))
        d = J.checks.get_all()
        assert isinstance(d, dict)
        assert "is_physical" in d


################################################################################
# Analysis
################################################################################


class TestAnalysis:

    @pytest.mark.parametrize("decomposition", ["RP", "PR"])
    def test_decompose_pure(self, dims, decomposition):
        J = random_matrix(dims)
        Jr, Jd = J.analysis.decompose_pure(decomposition=decomposition)
        assert_obj_shape(Jr, dims)
        assert_obj_shape(Jd, dims)
        product = Jr * Jd if decomposition == "RP" else Jd * Jr
        assert_close(product.M, J.M)
        assert np.all(Jr.checks.is_retarder())
        assert np.all(Jd.checks.is_diattenuator())

    def test_decompose_pure_known(self):
        Jd0 = Jones_matrix().diattenuator_linear(p1=0.9, p2=0.4, azimuth=0.2)
        Jr0 = Jones_matrix().retarder_linear(ret=1, azimuth=1.1)
        J = Jr0 * Jd0
        Jr, Jd = J.analysis.decompose_pure(decomposition="RP")
        assert_close(Jd.M, Jd0.M)
        assert_close(Jr.M, Jr0.M)

    def test_decompose_pure_all_info(self, dims):
        J = random_matrix(dims)
        Jr, Jd, param = J.analysis.decompose_pure(all_info=True)
        Tmax, Tmin = J.parameters.transmissions()
        assert_close(param["Tmax"], Tmax)
        assert_close(param["Tmin"], Tmin)
        assert_close(param["error"], as_array(0.0, dims))
        assert_close(param["R"], Jr.parameters.retardance())

    # diattenuator
    def test_diattenuator(self, dims):
        J, p = random_diattenuator(dims)
        trans, ang = J.analysis.diattenuator()
        Tmax, Tmin, p1, p2 = trans
        alpha, delay, az, el = ang
        for x in trans + ang:
            assert_param_shape(x, dims)
        assert_close(Tmax, p["p1"]**2)
        assert_close(Tmin, p["p2"]**2)
        assert_close(p1, p["p1"])
        assert_close(p2, p["p2"])
        assert_angle_close(az, p["azimuth"])
        assert_close(el, p["ellipticity"])
        a, d = Jones_vector().general_azimuth_ellipticity(
            azimuth=p["azimuth"],
            ellipticity=p["ellipticity"]).parameters.charac_angles()
        assert_close(alpha, a)
        assert_angle_close(delay, d, period=2 * np.pi)

    @pytest.mark.parametrize("transmissions, angles, nt, na", [
        ("FIELD", "CHARAC", 2, 2), ("INTENSITY", "AZIMUTH", 2, 2),
        ("ALL", "ALL", 4, 4)])
    def test_diattenuator_options(self, transmissions, angles, nt, na):
        J, _ = random_diattenuator((3, ))
        trans, ang = J.analysis.diattenuator(transmissions=transmissions,
                                             angles=angles)
        assert len(trans) == nt
        assert len(ang) == na

    def test_diattenuator_verbose(self, capsys):
        J, _ = random_diattenuator((3, ))
        J.analysis.diattenuator(verbose=True)
        assert len(capsys.readouterr().out) > 0

    def test_polarizer(self):
        J, p = random_diattenuator((3, ))
        trans, ang = J.analysis.polarizer()
        assert_close(trans[0], p["p1"]**2)

    def test_polarizer_same_as_diattenuator(self, dims):
        J, _ = random_diattenuator(dims)
        for kw in ({}, {"transmissions": "FIELD", "angles": "AZIMUTH"},
                   {"transmissions": "INTENSITY", "angles": "CHARAC"}):
            tp, ap = J.analysis.polarizer(**kw)
            td, ad = J.analysis.diattenuator(**kw)
            assert len(tp) == len(td) and len(ap) == len(ad)
            for x, y in zip(list(tp) + list(ap), list(td) + list(ad)):
                assert_close(x, y)

    # retarder
    def test_retarder(self, dims):
        R = rand_angle(dims, 10, 170)
        alpha, delay = rand_angle(dims, 5, 85), rand_angle(dims, 5, 355)
        J = Jones_matrix().retarder_charac_angles(ret=R, alpha=alpha,
                                                  delay=delay)
        Rp, ang = J.analysis.retarder()
        alpha_p, delay_p, az_p, el_p = ang
        assert_param_shape(Rp, dims)
        assert_param_shape(alpha_p, dims)
        assert_close(Rp, R)
        assert_close(alpha_p, alpha)
        assert_angle_close(delay_p, delay, period=2 * np.pi)

    def test_retarder_linear_known(self):
        J = Jones_matrix().retarder_linear(ret=60 * degrees,
                                           azimuth=30 * degrees)
        R, (alpha, delay, az, el) = J.analysis.retarder()
        assert_close(R, 60 * degrees)
        assert_angle_close(az, 30 * degrees)
        assert_close(el, 0.0)

    def test_retarder_verbose(self, capsys):
        J = Jones_matrix().retarder_linear(ret=rand((3, ), 0.5, 2.5))
        J.analysis.retarder(verbose=True)
        assert len(capsys.readouterr().out) > 0


################################################################################
# Drawing
################################################################################


class TestDrawing:

    @pytest.mark.parametrize("shape", [(5, ), (3, 4)])
    def test_draw(self, shape):
        J = random_matrix(shape)
        J.draw(verbose=False)


def test_retardance_inhomogeneous_vs_polar_decomposition():
    # Inhomogeneous retardance (Lu & Chipman): equal to the retardance of the
    # unitary part of the polar decomposition (SVD)
    import warnings
    E1 = Jones_vector().general_azimuth_ellipticity(azimuth=0.4, ellipticity=0.2)
    E2 = Jones_vector().general_azimuth_ellipticity(azimuth=1.5,
                                                    ellipticity=-0.1)
    for p1, p2, ret in [(1, 1, 1.0), (0.9, 0.6, 1.0), (1, 1, 2.5),
                        (0.8, 0.3, 0.4)]:
        J = Jones_matrix().general_eigenstates(E1, E2, p1=p1, p2=p2, ret=ret)
        assert J.parameters.inhomogeneity() > 0.1
        U, _, Vh = np.linalg.svd(J.M[:, :, 0])
        w = np.linalg.eigvals(U @ Vh)
        R_polar = np.abs(np.angle(w[0] / w[1]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            R = J.parameters.retardance()
            J.parameters.diattenuation()
        assert_close(R, R_polar)
