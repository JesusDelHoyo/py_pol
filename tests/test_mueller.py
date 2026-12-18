# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the Mueller class (py_pol.mueller)."""

import numpy as np
import pytest

from py_pol import degrees
from py_pol.jones_matrix import Jones_matrix
from py_pol.jones_vector import Jones_vector
from py_pol.mueller import Mueller, create_Mueller
from py_pol.stokes import Stokes

from conftest import (BAD_SHAPE, as_array, assert_angle_close, assert_close,
                      assert_obj_shape, assert_param_shape, is_nd, obj_matrix,
                      rand, rand_angle, size_of, xfail_if)

################################################################################
# Known bugs (root causes, see the final report for file:line references)
################################################################################

################################################################################
# Auxiliar functions (random py_pol objects, created with py_pol methods)
################################################################################


def random_jones(shape, amplitude=1):
    """Random general Jones matrix (py_pol object)."""
    comps = [
        rand(shape, -amplitude, amplitude) +
        1j * rand(shape, -amplitude, amplitude) for _ in range(4)
    ]
    return Jones_matrix("J").from_components(comps)


def random_diattenuator(shape):
    """Random homogeneous elliptical diattenuator and its parameters."""
    p = dict(Tmax=rand(shape, 0.6, 1), Tmin=rand(shape, 0.05, 0.4),
             azimuth=rand_angle(shape, 5, 175),
             ellipticity=rand_angle(shape, -40, 40))
    M = Mueller("Md").diattenuator_azimuth_ellipticity(**p)
    return M, p


def random_retarder(shape):
    """Random homogeneous elliptical retarder and its parameters."""
    p = dict(ret=rand_angle(shape, 10, 170), azimuth=rand_angle(shape, 5, 175),
             ellipticity=rand_angle(shape, -40, 40))
    M = Mueller("Mr").retarder_azimuth_ellipticity(**p)
    return M, p


def random_pure(shape):
    """Random general pure (non-depolarizing) Mueller matrix, obtained from a
    random Jones matrix, and a copy of its matrix."""
    M = Mueller("Mpure").from_Jones(random_jones(shape, amplitude=0.5))
    return M, obj_matrix(M).copy()


def random_depolarizer(shape):
    """Physically realizable depolarizing matrix (sum of two pure ones) and a
    copy of its matrix."""
    M = random_pure(shape)[0] + random_pure(shape)[0]
    return M, obj_matrix(M).copy()


def shp(x, shape, lead=()):
    """Reshape a result to lead + shape (shape None -> 0D)."""
    return np.reshape(x, tuple(lead) + (() if shape is None else tuple(shape)))


################################################################################
# Creation
################################################################################


class TestCreation:

    def test_init(self):
        M = Mueller("name")
        assert M.name == "name"
        assert M.type == "Mueller"
        assert M.no_rotation is False

    def test_create_Mueller(self):
        M = create_Mueller("A")
        assert isinstance(M, Mueller)
        M1, M2 = create_Mueller(("A", "B"))
        assert (M1.name, M2.name) == ("A", "B")
        assert len(create_Mueller(N=3)) == 3

    # from_components
    def test_from_components(self, dims):
        comps = [rand(dims, -1, 1) for _ in range(16)]
        M = Mueller().from_components(comps)
        assert_obj_shape(M, dims)
        assert_close(obj_matrix(M), shp(comps, dims, lead=(4, 4)))

    def test_from_components_mixed(self, dims_array):
        comps = [0.5] * 16
        comps[5] = rand(dims_array)
        M = Mueller().from_components(comps)
        assert_obj_shape(M, dims_array)
        full = [np.broadcast_to(c, dims_array) for c in comps]
        assert_close(obj_matrix(M), shp(full, dims_array, lead=(4, 4)))

    def test_from_components_length(self):
        M = Mueller().from_components(list(range(16)), length=6)
        assert_obj_shape(M, (6, ))
        assert_close(M.M[:, :, 3], np.arange(16).reshape(4, 4))

    def test_from_components_shape(self):
        comps = [rand((12, )) for _ in range(16)]
        M = Mueller().from_components(comps, shape=(3, 4))
        assert_obj_shape(M, (3, 4))
        M2 = Mueller().from_components(comps, shape_like=M)
        assert_obj_shape(M2, (3, 4))

    def test_from_components_mismatch(self, dims_array):
        comps = [rand(dims_array) for _ in range(16)]
        comps[3] = rand(BAD_SHAPE)
        with pytest.raises(ValueError):
            Mueller().from_components(comps)

    # from_matrix
    def test_from_matrix(self, dims):
        arr = rand((4, 4) + (() if dims is None else dims))
        M = Mueller().from_matrix(arr)
        assert_obj_shape(M, dims)
        assert_close(obj_matrix(M), arr)

    def test_from_matrix_int(self):
        # Integer arrays are stored as float
        M = Mueller().from_matrix(np.eye(4, dtype=int))
        assert M.M.dtype == float
        assert_close(obj_matrix(M), np.eye(4))

    def test_from_matrix_other_axes(self):
        arr = rand((5, 4, 4))
        M = Mueller().from_matrix(arr)
        assert_obj_shape(M, (5, ))
        assert_close(M.M, np.moveaxis(arr, 0, -1))

    def test_from_matrix_length_shape(self):
        M = Mueller().from_matrix(np.eye(4), length=6)
        assert_obj_shape(M, (6, ))
        M = Mueller().from_matrix(rand((4, 4, 12)), shape=(3, 4))
        assert_obj_shape(M, (3, 4))

    def test_from_matrix_wrong(self):
        with pytest.raises(ValueError):
            Mueller().from_matrix(np.ones((3, 3)))
        with pytest.raises(ValueError):
            Mueller().from_matrix(np.ones((3, 3, 3)))

    # from_list
    def test_from_list(self):
        mats = [rand((4, 4)) for _ in range(4)]
        M = Mueller().from_list(mats)
        assert_obj_shape(M, (4, ))
        assert_close(M.M, np.moveaxis(np.array(mats), 0, -1))

    # from_normalized
    def test_from_normalized_number(self, dims):
        m = rand((4, 4) + (() if dims is None else dims), -1, 1)
        m[0, 0] = 1
        M = Mueller().from_normalized(m, M00=0.5)
        assert_obj_shape(M, dims)
        assert_close(obj_matrix(M), 0.5 * m)

    def test_from_normalized_array(self, dims_array):
        m = rand((4, 4) + dims_array, -1, 1)
        M00 = rand(dims_array)
        M = Mueller().from_normalized(m, M00=M00)
        assert_obj_shape(M, dims_array)
        assert_close(obj_matrix(M), m * M00)

    def test_from_normalized_single_m_array_M00(self, dims_array):
        m = rand((4, 4), -1, 1)
        M00 = rand(dims_array)
        M = Mueller().from_normalized(m, M00=M00)
        assert_obj_shape(M, dims_array)
        assert_close(obj_matrix(M), m[(...,) + (None,) * len(dims_array)] * M00)

    def test_from_normalized_None(self, dims):
        # Maximum M00 compatible with passivity: diattenuator with D = 0.6
        M0 = Mueller().diattenuator_linear(p1=1, p2=0.5, azimuth=rand_angle(dims))
        m = obj_matrix(M0) / obj_matrix(M0)[0, 0]
        M = Mueller().from_normalized(m)
        assert_obj_shape(M, dims)
        assert np.all(M.checks.is_physical())
        assert_close(obj_matrix(M)[0, 0], as_array(1 / 1.6, dims))

    def test_from_normalized_wrong(self):
        with pytest.raises(ValueError):
            Mueller().from_normalized(np.ones((4, 4, 3)), M00=np.ones(5))

    # from_blocks
    def test_from_blocks(self, dims, request):
        sh = () if dims is None else dims
        Dv, Pv = rand((3, ) + sh, -0.3, 0.3), rand((3, ) + sh, -0.3, 0.3)
        m, M00 = rand((3, 3) + sh, -0.5, 0.5), rand(dims, 0.5, 1)
        M = Mueller().from_blocks(Dv=Dv, Pv=Pv, m=m, M00=M00)
        assert_obj_shape(M, dims)
        # M = M00 [[1, D^T], [P, m]]
        exp = np.ones((4, 4) + sh)
        exp[0, 1:], exp[1:, 0], exp[1:, 1:] = Dv, Pv, m
        assert_close(obj_matrix(M), exp * M00)

    def test_from_blocks_not_multiplied(self, dims):
        sh = () if dims is None else dims
        Dv, Pv = rand((3, ) + sh, -0.3, 0.3), rand((3, ) + sh, -0.3, 0.3)
        m, M00 = rand((3, 3) + sh, -0.5, 0.5), rand(dims, 0.5, 1)
        M = Mueller().from_blocks(Dv=Dv, Pv=Pv, m=m, M00=M00,
                                  multiply_by_M00=False)
        assert_obj_shape(M, dims)
        exp = np.ones((4, 4) + sh)
        exp[0, 0], exp[0, 1:], exp[1:, 0], exp[1:, 1:] = M00, Dv, Pv, m
        assert_close(obj_matrix(M), exp)

    def test_diattenuator_vector_M00_0D(self):
        Dv = np.array([0.3, 0.2, -0.1])
        M1 = Mueller().diattenuator_vector(Dv=Dv, M00=1)
        M2 = Mueller().diattenuator_vector(Dv=Dv, M00=0.5)
        assert_close(M2.M, 0.5 * M1.M)

    def test_from_blocks_mixed(self, dims_array):
        Dv = rand((3, ) + dims_array, -0.3, 0.3)
        M = Mueller().from_blocks(Dv=Dv, M00=0.5)
        assert_obj_shape(M, dims_array)
        exp = np.zeros((4, 4) + dims_array)
        exp[0, 0], exp[0, 1:] = 1, Dv
        assert_close(obj_matrix(M), exp * 0.5)

    def test_from_blocks_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().from_blocks(Dv=rand((3, ) + dims_array),
                                  M00=rand(BAD_SHAPE))

    # from_Jones
    def test_from_Jones(self, dims):
        Jm = random_jones(dims)
        M = Mueller().from_Jones(Jm)
        assert_obj_shape(M, dims)
        # M = A (J x J*) A^-1
        J = obj_matrix(Jm)
        A = np.array([[1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0],
                      [0, 1j, -1j, 0]])
        K = np.einsum("ab...,cd...->acbd...", J, np.conj(J))
        K = K.reshape((4, 4) + J.shape[2:])
        exp = np.einsum("ij,jk...,kl->il...", A, K, np.linalg.inv(A))
        assert_close(obj_matrix(M), np.real(exp))

    def test_from_Jones_global_phase(self, dims):
        Jm = random_jones(dims)
        M = Mueller().from_Jones(Jm)
        assert_angle_close(M.parameters.global_phase(),
                           Jm.parameters.global_phase(), period=2 * np.pi)

    # from_covariance
    def test_from_covariance_round_trip(self, dims):
        M, ref = random_pure(dims)
        H = M.covariance_matrix(keep=True)
        M2 = Mueller().from_covariance(H)
        assert_obj_shape(M2, dims)
        assert_close(obj_matrix(M2), ref)

    def test_from_covariance_array(self):
        M, ref = random_pure((5, ))
        H = M.covariance_matrix(keep=True)
        M2 = Mueller().from_covariance(H.M)
        assert_close(M2.M, ref)

    # vacuum
    def test_vacuum(self):
        M = Mueller().vacuum()
        assert_obj_shape(M, None)
        assert_close(M.M[:, :, 0], np.eye(4))

    def test_vacuum_length_shape(self):
        assert_obj_shape(Mueller().vacuum(length=6), (6, ))
        assert_obj_shape(Mueller().vacuum(length=12, shape=(3, 4)), (3, 4))

    def test_vacuum_global_phase(self, dims_array):
        gp = rand_angle(dims_array, 0, 360)
        M = Mueller().vacuum(global_phase=gp)
        assert_obj_shape(M, dims_array)
        assert_close(M.parameters.global_phase(), gp)

    # filter_amplifier
    def test_filter_amplifier(self, dims):
        D = rand(dims, 0, 2)
        M = Mueller().filter_amplifier(D=D)
        assert_obj_shape(M, dims)
        assert_close(obj_matrix(M),
                     np.multiply.outer(np.eye(4), as_array(D, dims)))

    def test_filter_amplifier_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().filter_amplifier(D=rand(dims_array),
                                       global_phase=rand(BAD_SHAPE))

    # mirror
    def test_mirror(self, dims, request):
        ref = rand(dims)
        M = Mueller().mirror(ref=ref)
        assert_obj_shape(M, dims)
        assert M.no_rotation
        assert_close(obj_matrix(M),
                     np.multiply.outer(np.diag([1, 1, -1, -1]),
                                       as_array(ref, dims)))

    def test_mirror_ref_field(self, dims, request):
        r = rand(dims) * np.exp(1j * rand_angle(dims, 0, 360))
        M = Mueller().mirror(ref_field=r)
        assert_obj_shape(M, dims)
        assert_close(M.parameters.mean_transmission(), np.abs(r)**2)

    def test_mirror_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().mirror(ref=rand(dims_array),
                             global_phase=rand(BAD_SHAPE))

    # depolarizer_perfect
    def test_depolarizer_perfect(self, dims):
        M00 = rand(dims)
        M = Mueller().depolarizer_perfect(M00=M00)
        assert_obj_shape(M, dims)
        exp = np.zeros((4, 4) + (() if dims is None else dims))
        exp[0, 0] = M00
        assert_close(obj_matrix(M), exp)

    # depolarizer_diagonal
    def test_depolarizer_diagonal_list(self, dims):
        d = [rand(dims) for _ in range(3)]
        M00 = rand(dims, 0.5, 1)
        M = Mueller().depolarizer_diagonal(d=d, M00=M00)
        assert_obj_shape(M, dims)
        z = 0 * M00
        exp = np.array([[M00, z, z, z], [z, d[0], z, z], [z, z, d[1], z],
                        [z, z, z, d[2]]])
        assert_close(obj_matrix(M), exp)

    def test_depolarizer_diagonal_number(self, dims_array):
        d = rand(dims_array)
        M = Mueller().depolarizer_diagonal(d=d)
        assert_obj_shape(M, dims_array)
        z = 0 * d
        exp = np.array([[z + 1, z, z, z], [z, d, z, z], [z, z, d, z],
                        [z, z, z, d]])
        assert_close(obj_matrix(M), exp)

    def test_depolarizer_diagonal_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().depolarizer_diagonal(d=rand(dims_array),
                                           M00=rand(BAD_SHAPE))

    # depolarizer_states
    def test_depolarizer_states(self, dims):
        d = [rand(dims) for _ in range(3)]
        az = 20 * degrees
        S = [
            Stokes().general_azimuth_ellipticity(azimuth=az),
            Stokes().general_azimuth_ellipticity(azimuth=az + 45 * degrees),
            Stokes().circular_light()
        ]
        M = Mueller().depolarizer_states(d=list(d), S=S, M00=0.8)
        assert_obj_shape(M, dims)
        # M = M00 [[1, 0], [0, m]], m = sum_i d_i s_i s_i^T
        sh = () if dims is None else dims
        exp = np.zeros((4, 4) + sh)
        exp[0, 0] = 1
        for Si, di in zip(S, d):
            s = np.array(Si.parameters.components()[1:])
            exp[1:, 1:] += np.multiply.outer(np.outer(s, s), as_array(di, dims))
        assert_close(obj_matrix(M), 0.8 * exp)

    def test_depolarizer_states_does_not_modify_input(self):
        d = [rand((3, 4)) for _ in range(3)]
        S = [Stokes().linear_light(azimuth=0),
             Stokes().linear_light(azimuth=45 * degrees),
             Stokes().circular_light()]
        Mueller().depolarizer_states(d=d, S=S)
        assert d[0].shape == (3, 4)
        assert_close(S[0].M, Stokes().linear_light(azimuth=0).M)

    def test_depolarizer_states_mismatch(self, dims_array):
        S = [Stokes().linear_light(azimuth=0),
             Stokes().linear_light(azimuth=45 * degrees),
             Stokes().circular_light()]
        with pytest.raises(ValueError):
            Mueller().depolarizer_states(d=[rand(dims_array), 0.5,
                                            rand(BAD_SHAPE)], S=S)

    # diattenuator_perfect
    def test_diattenuator_perfect(self, dims):
        az = rand_angle(dims)
        M = Mueller().diattenuator_perfect(azimuth=az)
        assert_obj_shape(M, dims)
        exp = Mueller().diattenuator_linear(p1=1, p2=0, azimuth=az)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_perfect_length(self):
        assert_obj_shape(Mueller().diattenuator_perfect(length=4), (4, ))

    # diattenuator_linear
    def test_diattenuator_linear(self, dims):
        p1, p2, az = rand(dims, 0.6, 1), rand(dims, 0, 0.5), rand_angle(dims)
        M = Mueller().diattenuator_linear(p1=p1, p2=p2, azimuth=az)
        assert_obj_shape(M, dims)
        # R(-az) M0 R(az), M0 = [[a, b, 0, 0], [b, a, 0, 0], [0, 0, k, 0],
        # [0, 0, 0, k]]
        a, b, k = (p1**2 + p2**2) / 2, (p1**2 - p2**2) / 2, p1 * p2
        c, s = np.cos(2 * az), np.sin(2 * az)
        z = 0 * c
        exp = np.array([[a, b * c, b * s, z],
                        [b * c, a * c**2 + k * s**2, (a - k) * c * s, z],
                        [b * s, (a - k) * c * s, a * s**2 + k * c**2, z],
                        [z, z, z, k]])
        assert_close(obj_matrix(M), exp)

    def test_diattenuator_linear_T(self, dims):
        Tmax, Tmin, az = rand(dims, 0.6, 1), rand(dims, 0, 0.3), rand_angle(dims)
        M = Mueller().diattenuator_linear(Tmax=Tmax, Tmin=Tmin, azimuth=az)
        assert_obj_shape(M, dims)
        exp = Mueller().diattenuator_linear(p1=np.sqrt(Tmax),
                                            p2=np.sqrt(Tmin), azimuth=az)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_linear_mixed(self, dims_array):
        az = rand_angle(dims_array)
        M = Mueller().diattenuator_linear(p1=0.9, p2=0.2, azimuth=az)
        assert_obj_shape(M, dims_array)
        exp = Mueller().diattenuator_linear(p1=np.full(dims_array, 0.9),
                                            p2=np.full(dims_array, 0.2),
                                            azimuth=az)
        assert_close(obj_matrix(M), obj_matrix(exp))
        p2 = rand(dims_array, 0, 0.5)
        M = Mueller().diattenuator_linear(p1=0.9, p2=p2, azimuth=0.3)
        assert_obj_shape(M, dims_array)
        exp = Mueller().diattenuator_linear(p1=np.full(dims_array, 0.9),
                                            p2=p2,
                                            azimuth=np.full(dims_array, 0.3))
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_linear_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().diattenuator_linear(p1=rand(dims_array),
                                          azimuth=rand(BAD_SHAPE))

    # diattenuator_circular
    @pytest.mark.parametrize("kind, sign", [("d", 1), ("r", 1), ("l", -1),
                                            ("left", -1)])
    def test_diattenuator_circular(self, dims, kind, sign):
        p1, p2 = rand(dims, 0.6, 1), rand(dims, 0, 0.5)
        M = Mueller().diattenuator_circular(p1=p1, p2=p2, kind=kind)
        assert_obj_shape(M, dims)
        a, b, k = (p1**2 + p2**2) / 2, (p1**2 - p2**2) / 2, p1 * p2
        z = 0 * a
        exp = np.array([[a, z, z, sign * b], [z, k, z, z], [z, z, k, z],
                        [sign * b, z, z, a]])
        assert_close(obj_matrix(M), exp)

    # diattenuator_azimuth_ellipticity
    def test_diattenuator_azimuth_ellipticity(self, dims):
        M, p = random_diattenuator(dims)
        assert_obj_shape(M, dims)
        # Homogeneous diattenuator: D = D u, u = Stokes vector of az, el
        S = Stokes().general_azimuth_ellipticity(azimuth=p["azimuth"],
                                                 ellipticity=p["ellipticity"])
        u = np.array(S.parameters.components()[1:])
        D = (p["Tmax"] - p["Tmin"]) / (p["Tmax"] + p["Tmin"])
        exp = Mueller().diattenuator_vector(Dv=D * u,
                                            M00=(p["Tmax"] + p["Tmin"]) / 2)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_azimuth_ellipticity_p(self, dims):
        p1, p2 = rand(dims, 0.6, 1), rand(dims, 0, 0.5)
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        M = Mueller().diattenuator_azimuth_ellipticity(p1=p1, p2=p2,
                                                       azimuth=az,
                                                       ellipticity=el)
        assert_obj_shape(M, dims)
        exp = Mueller().diattenuator_azimuth_ellipticity(
            Tmax=p1**2, Tmin=p2**2, azimuth=az, ellipticity=el)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_azimuth_ellipticity_linear(self, dims):
        p1, p2, az = rand(dims, 0.6, 1), rand(dims, 0, 0.5), rand_angle(dims)
        M = Mueller().diattenuator_azimuth_ellipticity(p1=p1, p2=p2,
                                                       azimuth=az)
        exp = Mueller().diattenuator_linear(p1=p1, p2=p2, azimuth=az)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_azimuth_ellipticity_mixed(self, dims_array):
        el = rand_angle(dims_array, -45, 45)
        M = Mueller().diattenuator_azimuth_ellipticity(Tmax=0.9, Tmin=0.1,
                                                       azimuth=0.4,
                                                       ellipticity=el)
        assert_obj_shape(M, dims_array)
        exp = Mueller().diattenuator_azimuth_ellipticity(
            Tmax=np.full(dims_array, 0.9), Tmin=np.full(dims_array, 0.1),
            azimuth=np.full(dims_array, 0.4), ellipticity=el)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_azimuth_ellipticity_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().diattenuator_azimuth_ellipticity(
                azimuth=rand(dims_array), ellipticity=rand(BAD_SHAPE))

    # diattenuator_charac_angles
    def test_diattenuator_charac_angles(self, dims):
        Tmax, Tmin = rand(dims, 0.6, 1), rand(dims, 0, 0.4)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        M = Mueller().diattenuator_charac_angles(Tmax=Tmax, Tmin=Tmin,
                                                 alpha=alpha, delay=delay)
        assert_obj_shape(M, dims)
        S = Stokes().general_charac_angles(alpha=alpha, delay=delay)
        u = np.array(S.parameters.components()[1:])
        D = (Tmax - Tmin) / (Tmax + Tmin)
        exp = Mueller().diattenuator_vector(Dv=D * u, M00=(Tmax + Tmin) / 2)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_charac_angles_mixed(self, dims_array):
        delay = rand_angle(dims_array, 0, 360)
        M = Mueller().diattenuator_charac_angles(p1=1, p2=0.5, alpha=0.3,
                                                 delay=delay)
        assert_obj_shape(M, dims_array)
        exp = Mueller().diattenuator_charac_angles(
            p1=np.full(dims_array, 1.0), p2=np.full(dims_array, 0.5),
            alpha=np.full(dims_array, 0.3), delay=delay)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_charac_angles_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().diattenuator_charac_angles(alpha=rand(dims_array),
                                                 delay=rand(BAD_SHAPE))

    # diattenuator_general
    def test_diattenuator_general(self, dims):
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        M = Mueller().diattenuator_general(azimuth=az, ellipticity=el,
                                           alpha=None, Tmax=1, Tmin=0.25)
        assert_obj_shape(M, dims)
        exp = Mueller().diattenuator_azimuth_ellipticity(
            Tmax=1, Tmin=0.25, azimuth=az, ellipticity=el)
        assert_close(obj_matrix(M), obj_matrix(exp))
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        M = Mueller().diattenuator_general(alpha=alpha, delay=delay, Tmax=1,
                                           Tmin=0.25)
        exp = Mueller().diattenuator_charac_angles(Tmax=1, Tmin=0.25,
                                                   alpha=alpha, delay=delay)
        assert_close(obj_matrix(M), obj_matrix(exp))

    # diattenuator_vector
    def test_diattenuator_vector(self, dims):
        sh = () if dims is None else dims
        Dv = rand((3, ) + sh, -0.5, 0.5)
        M00 = rand(dims, 0.2, 0.6)
        M = Mueller().diattenuator_vector(Dv=Dv, M00=M00)
        assert_obj_shape(M, dims)
        # Gil, p 142: M = M00 [[1, D^T], [D, m]],
        # m = sqrt(1 - D^2) I + (1 - sqrt(1 - D^2)) D D^T / D^2
        d = np.linalg.norm(Dv, axis=0)
        sk = np.sqrt(1 - d**2)
        exp = np.ones((4, 4) + sh)
        exp[0, 1:] = exp[1:, 0] = Dv
        exp[1:, 1:] = np.multiply.outer(np.eye(3), sk) + \
            np.einsum("i...,j...->ij...", Dv, Dv) * (1 - sk) / d**2
        assert_close(obj_matrix(M), exp * M00)

    def test_diattenuator_vector_M00_None(self, dims):
        sh = () if dims is None else dims
        Dv = rand((3, ) + sh, -0.5, 0.5)
        M = Mueller().diattenuator_vector(Dv=Dv)
        d = np.linalg.norm(Dv, axis=0)
        exp = Mueller().diattenuator_vector(Dv=Dv, M00=1 / (1 + d))
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_vector_some_zero(self):
        Dv = rand((3, 5), -0.5, 0.5)
        Dv[:, 0] = 0
        M = Mueller().diattenuator_vector(Dv=Dv, M00=1)
        exp = Mueller().diattenuator_vector(Dv=Dv[:, 1:], M00=1)
        assert_close(M.M[:, :, 1:], exp.M)
        assert_close(M.M[:, :, 0], np.eye(4))

    def test_diattenuator_vector_some_zero_ND(self):
        Dv = rand((3, 2, 3), -0.5, 0.5)
        Dv[:, 1, 2] = 0
        M = Mueller().diattenuator_vector(Dv=Dv, M00=1)
        assert_obj_shape(M, (2, 3))
        assert_close(M.M[:, :, 5], np.eye(4))
        assert np.all(M.checks.is_pure())

    def test_diattenuator_vector_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().diattenuator_vector(Dv=rand((3, ) + dims_array),
                                          M00=rand(BAD_SHAPE))

    # quarter / half waveplates
    def test_quarter_waveplate(self, dims):
        az = rand_angle(dims)
        M = Mueller().quarter_waveplate(azimuth=az)
        assert_obj_shape(M, dims)
        exp = Mueller().retarder_linear(ret=90 * degrees, azimuth=az)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_half_waveplate(self, dims):
        az = rand_angle(dims)
        M = Mueller().half_waveplate(azimuth=az)
        assert_obj_shape(M, dims)
        exp = Mueller().retarder_linear(ret=180 * degrees, azimuth=az)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_waveplate_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().quarter_waveplate(azimuth=rand(BAD_SHAPE),
                                        global_phase=rand(dims_array))

    # retarder_linear
    def test_retarder_linear(self, dims):
        ret, az = rand_angle(dims, 0, 180), rand_angle(dims)
        M = Mueller().retarder_linear(ret=ret, azimuth=az)
        assert_obj_shape(M, dims)
        # R(-az) M0 R(az), M0 = [[1, 0, 0, 0], [0, 1, 0, 0],
        # [0, 0, cos(ret), sin(ret)], [0, 0, -sin(ret), cos(ret)]]
        cr, sr = np.cos(ret), np.sin(ret)
        c, s = np.cos(2 * az), np.sin(2 * az)
        z = 0 * (c + cr)
        exp = np.array([[z + 1, z, z, z],
                        [z, c**2 + s**2 * cr, c * s * (1 - cr), -s * sr],
                        [z, c * s * (1 - cr), s**2 + c**2 * cr, c * sr],
                        [z, s * sr, -c * sr, cr]])
        assert_close(obj_matrix(M), exp)

    def test_retarder_linear_R(self):
        M = Mueller().retarder_linear(ret=10, R=30 * degrees)
        exp = Mueller().retarder_linear(ret=30 * degrees)
        assert_close(M.M, exp.M)

    def test_retarder_linear_mixed(self, dims_array):
        ret = rand_angle(dims_array, 0, 180)
        M = Mueller().retarder_linear(ret=ret, azimuth=0.3)
        assert_obj_shape(M, dims_array)
        exp = Mueller().retarder_linear(ret=ret,
                                        azimuth=np.full(dims_array, 0.3))
        assert_close(obj_matrix(M), obj_matrix(exp))
        az = rand_angle(dims_array)
        M = Mueller().retarder_linear(ret=1, azimuth=az)
        assert_obj_shape(M, dims_array)
        exp = Mueller().retarder_linear(ret=np.full(dims_array, 1.0),
                                        azimuth=az)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_retarder_linear_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().retarder_linear(ret=rand(dims_array),
                                      azimuth=rand(BAD_SHAPE))

    # retarder_circular
    @pytest.mark.parametrize("kind, sign", [("d", 1), ("r", 1), ("l", -1)])
    def test_retarder_circular(self, dims, kind, sign):
        ret = rand_angle(dims, 0, 180)
        M = Mueller().retarder_circular(ret=ret, kind=kind)
        assert_obj_shape(M, dims)
        c, s = np.cos(ret), sign * np.sin(ret)
        z = 0 * c
        exp = np.array([[z + 1, z, z, z], [z, c, s, z], [z, -s, c, z],
                        [z, z, z, z + 1]])
        assert_close(obj_matrix(M), exp)

    # retarder_azimuth_ellipticity
    def test_retarder_azimuth_ellipticity(self, dims):
        M, p = random_retarder(dims)
        assert_obj_shape(M, dims)
        S = Stokes().general_azimuth_ellipticity(azimuth=p["azimuth"],
                                                 ellipticity=p["ellipticity"])
        u = np.array(S.parameters.components()[1:])
        exp = Mueller().retarder_vector(Rv=u, ret=p["ret"])
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_retarder_azimuth_ellipticity_linear(self, dims):
        ret, az = rand_angle(dims, 0, 180), rand_angle(dims)
        M = Mueller().retarder_azimuth_ellipticity(ret=ret, azimuth=az)
        exp = Mueller().retarder_linear(ret=ret, azimuth=az)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_retarder_azimuth_ellipticity_M00(self, dims):
        M00 = rand(dims, 0.2, 1)
        M = Mueller().retarder_azimuth_ellipticity(ret=1, azimuth=0.3,
                                                   ellipticity=0.2, M00=M00)
        assert_obj_shape(M, dims)
        M1 = Mueller().retarder_azimuth_ellipticity(ret=1, azimuth=0.3,
                                                    ellipticity=0.2)
        assert_close(obj_matrix(M),
                     np.multiply.outer(obj_matrix(M1), as_array(M00, dims)))

    def test_retarder_azimuth_ellipticity_mixed(self, dims_array):
        el = rand_angle(dims_array, -45, 45)
        M = Mueller().retarder_azimuth_ellipticity(ret=1, azimuth=0.3,
                                                   ellipticity=el)
        assert_obj_shape(M, dims_array)
        exp = Mueller().retarder_azimuth_ellipticity(
            ret=np.full(dims_array, 1.0), azimuth=np.full(dims_array, 0.3),
            ellipticity=el)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_retarder_azimuth_ellipticity_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().retarder_azimuth_ellipticity(ret=rand(dims_array),
                                                   azimuth=rand(BAD_SHAPE))

    # retarder_charac_angles
    def test_retarder_charac_angles(self, dims):
        ret = rand_angle(dims, 0, 180)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        M = Mueller().retarder_charac_angles(ret=ret, alpha=alpha, delay=delay)
        assert_obj_shape(M, dims)
        S = Stokes().general_charac_angles(alpha=alpha, delay=delay)
        u = np.array(S.parameters.components()[1:])
        exp = Mueller().retarder_vector(Rv=u, ret=ret)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_retarder_charac_angles_mixed(self, dims_array):
        alpha = rand_angle(dims_array, 0, 90)
        M = Mueller().retarder_charac_angles(ret=1, alpha=alpha, delay=0.5)
        assert_obj_shape(M, dims_array)
        exp = Mueller().retarder_charac_angles(
            ret=np.full(dims_array, 1.0), alpha=alpha,
            delay=np.full(dims_array, 0.5))
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_retarder_charac_angles_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().retarder_charac_angles(alpha=rand(dims_array),
                                             delay=rand(BAD_SHAPE))

    # retarder_vector
    def test_retarder_vector_normalized(self, dims):
        sh = () if dims is None else dims
        Rv = rand((3, ) + sh, -1, 1)
        ret = rand_angle(dims, 0, 180)
        M = Mueller().retarder_vector(Rv=Rv, ret=ret)
        assert_obj_shape(M, dims)
        # Rodrigues: m_ij = d_ij cos(R) + u_i u_j (1 - cos(R))
        #                   + eps_ijk u_k sin(R)
        u = Rv / np.linalg.norm(Rv, axis=0)
        c, s = np.cos(ret), np.sin(ret)
        z = 0 * u[0]
        cross = np.array([[z, u[2], -u[1]], [-u[2], z, u[0]],
                          [u[1], -u[0], z]])
        exp = np.zeros((4, 4) + sh)
        exp[0, 0] = 1
        exp[1:, 1:] = np.multiply.outer(np.eye(3), c) + \
            np.einsum("i...,j...->ij...", u, u) * (1 - c) + cross * s
        assert_close(obj_matrix(M), exp)

    @pytest.mark.parametrize("kind, factor", [("complete", 1),
                                              ("straight", np.pi)])
    def test_retarder_vector_kind(self, dims, kind, factor):
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        S = Stokes().general_azimuth_ellipticity(azimuth=az, ellipticity=el)
        u = np.array(S.parameters.components()[1:])
        ret = rand_angle(dims, 1, 179)
        M = Mueller().retarder_vector(Rv=u * ret / factor, kind=kind)
        assert_obj_shape(M, dims)
        exp = Mueller().retarder_vector(Rv=u, ret=ret)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_retarder_vector_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().retarder_vector(Rv=rand((3, ) + dims_array),
                                      ret=rand(BAD_SHAPE))

    # retarder_general
    def test_retarder_general(self, dims):
        ret, az, el = (rand_angle(dims, 0, 180), rand_angle(dims),
                       rand_angle(dims, -45, 45))
        M = Mueller().retarder_general(azimuth=az, ellipticity=el, ret=ret)
        assert_obj_shape(M, dims)
        exp = Mueller().retarder_azimuth_ellipticity(ret=ret, azimuth=az,
                                                     ellipticity=el)
        assert_close(obj_matrix(M), obj_matrix(exp))
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        M = Mueller().retarder_general(alpha=alpha, delay=delay, ret=ret)
        exp = Mueller().retarder_charac_angles(ret=ret, alpha=alpha,
                                               delay=delay)
        assert_close(obj_matrix(M), obj_matrix(exp))

    # diattenuator_retarder_linear
    def test_diattenuator_retarder_linear(self, dims, request):
        p1, p2 = rand(dims, 0.6, 1), rand(dims, 0.1, 0.5)
        ret, az = rand_angle(dims, 0, 180), rand_angle(dims)
        M = Mueller().diattenuator_retarder_linear(p1=p1, p2=p2, ret=ret,
                                                   azimuth=az)
        assert_obj_shape(M, dims)
        # Linear diattenuator and retarder with the same axes
        exp = Mueller().diattenuator_linear(p1=p1, p2=p2, azimuth=az) * \
            Mueller().retarder_linear(ret=ret, azimuth=az)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_retarder_linear_T(self, dims):
        Tmax, Tmin = rand(dims, 0.6, 1), rand(dims, 0.1, 0.3)
        M = Mueller().diattenuator_retarder_linear(Tmax=Tmax, Tmin=Tmin,
                                                   R=0.5, azimuth=0.2)
        assert_obj_shape(M, dims)
        exp = Mueller().diattenuator_linear(Tmax=Tmax, Tmin=Tmin,
                                            azimuth=0.2) * \
            Mueller().retarder_linear(ret=0.5, azimuth=0.2)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_retarder_linear_mixed(self, dims_array):
        ret = rand_angle(dims_array, 0, 180)
        M = Mueller().diattenuator_retarder_linear(p1=0.9, p2=0.3, ret=ret,
                                                   azimuth=0.2)
        assert_obj_shape(M, dims_array)
        exp = Mueller().diattenuator_linear(p1=0.9, p2=0.3, azimuth=0.2) * \
            Mueller().retarder_linear(ret=ret, azimuth=0.2)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_retarder_linear_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().diattenuator_retarder_linear(ret=rand(dims_array),
                                                   azimuth=rand(BAD_SHAPE))

    # diattenuator_retarder_azimuth_ellipticity
    def test_diattenuator_retarder_azimuth_ellipticity(self, dims, request):
        p1, p2 = rand(dims, 0.6, 1), rand(dims, 0.1, 0.5)
        ret, az, el = (rand_angle(dims, 0, 180), rand_angle(dims),
                       rand_angle(dims, -45, 45))
        M = Mueller().diattenuator_retarder_azimuth_ellipticity(
            p1=p1, p2=p2, ret=ret, azimuth=az, ellipticity=el)
        assert_obj_shape(M, dims)
        exp = Mueller().diattenuator_azimuth_ellipticity(
            p1=p1, p2=p2, azimuth=az, ellipticity=el) * \
            Mueller().retarder_azimuth_ellipticity(ret=ret, azimuth=az,
                                                   ellipticity=el)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_retarder_azimuth_ellipticity_mixed(self, dims_array,
                                                             request):
        ret = rand_angle(dims_array, 0, 180)
        M = Mueller().diattenuator_retarder_azimuth_ellipticity(
            p1=0.9, p2=0.3, ret=ret, azimuth=0.4, ellipticity=0.2)
        assert_obj_shape(M, dims_array)
        exp = Mueller().diattenuator_azimuth_ellipticity(
            p1=0.9, p2=0.3, azimuth=0.4, ellipticity=0.2) * \
            Mueller().retarder_azimuth_ellipticity(ret=ret, azimuth=0.4,
                                                   ellipticity=0.2)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_retarder_azimuth_ellipticity_mismatch(
            self, dims_array):
        with pytest.raises(ValueError):
            Mueller().diattenuator_retarder_azimuth_ellipticity(
                ret=rand(dims_array), azimuth=rand(BAD_SHAPE))

    def test_diattenuator_retarder_azimuth_ellipticity_self(self):
        M = Mueller()
        M.diattenuator_retarder_azimuth_ellipticity(p1=0.9, p2=0.3, ret=1,
                                                    azimuth=0.4,
                                                    ellipticity=0.2)
        exp = Mueller().diattenuator_azimuth_ellipticity(
            p1=0.9, p2=0.3, azimuth=0.4, ellipticity=0.2) * \
            Mueller().retarder_azimuth_ellipticity(ret=1, azimuth=0.4,
                                                   ellipticity=0.2)
        assert_close(M.M, exp.M)

    # diattenuator_retarder_charac_angles
    def test_diattenuator_retarder_charac_angles(self, dims, request):
        p1, p2 = rand(dims, 0.6, 1), rand(dims, 0.1, 0.5)
        ret = rand_angle(dims, 0, 180)
        alpha, delay = rand_angle(dims, 0, 90), rand_angle(dims, 0, 360)
        M = Mueller().diattenuator_retarder_charac_angles(
            p1=p1, p2=p2, ret=ret, alpha=alpha, delay=delay)
        assert_obj_shape(M, dims)
        exp = Mueller().diattenuator_charac_angles(
            p1=p1, p2=p2, alpha=alpha, delay=delay) * \
            Mueller().retarder_charac_angles(ret=ret, alpha=alpha,
                                             delay=delay)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_retarder_charac_angles_mismatch(self, dims_array):
        with pytest.raises(ValueError):
            Mueller().diattenuator_retarder_charac_angles(
                alpha=rand(dims_array), delay=rand(BAD_SHAPE))

    def test_diattenuator_retarder_charac_angles_self(self):
        M = Mueller()
        M.diattenuator_retarder_charac_angles(p1=0.9, p2=0.3, ret=1,
                                              alpha=0.4, delay=0.2)
        assert M.parameters.mean_transmission() > 0

    # diattenuator_retarder_general
    @pytest.mark.parametrize("R", [200, 330])
    def test_diattenuator_retarder_R_over_180_vs_Jones(self, R):
        # Reference: Jones diattenuator retarders transformed to Mueller
        R = R * degrees
        J = Jones_matrix().diattenuator_retarder_azimuth_ellipticity(
            p1=1, p2=0.5, R=R, azimuth=0.5, ellipticity=0.2)
        M = Mueller().diattenuator_retarder_azimuth_ellipticity(
            p1=1, p2=0.5, R=R, azimuth=0.5, ellipticity=0.2)
        assert_close(M.M, Mueller().from_Jones(J).M)

    @pytest.mark.parametrize("R", [200, 330])
    def test_diattenuator_retarder_charac_angles_R_over_180_vs_Jones(self, R):
        R = R * degrees
        J = Jones_matrix().diattenuator_retarder_charac_angles(
            p1=1, p2=0.5, R=R, alpha=0.4, delay=0.7)
        M = Mueller().diattenuator_retarder_charac_angles(
            p1=1, p2=0.5, R=R, alpha=0.4, delay=0.7)
        assert_close(M.M, Mueller().from_Jones(J).M)

    @pytest.mark.parametrize("method, angles", [
        ("diattenuator_retarder_azimuth_ellipticity",
         dict(azimuth=0.5, ellipticity=0.2)),
        ("diattenuator_retarder_charac_angles", dict(alpha=0.4, delay=0.7))])
    def test_diattenuator_retarder_force_limits_R(self, method, angles):
        # force_limits puts R in [0, 180] deg (as in the retarders): the
        # result is the element with R' = 360 - R and the same eigenstates
        R = np.array([30, 200, 330]) * degrees
        M = getattr(Mueller(), method)(p1=1, p2=0.5, R=R, force_limits=True,
                                       **angles)
        exp = getattr(Mueller(), method)(p1=1, p2=0.5, R=[30 * degrees,
                                         160 * degrees, 30 * degrees],
                                         **angles)
        assert_close(M.M, exp.M)
        M2 = getattr(Mueller(), method)(p1=1, p2=0.5, R=R, **angles)
        assert not np.allclose(M2.M[:, :, 1:], M.M[:, :, 1:])

    def test_diattenuator_retarder_general(self):
        M = Mueller().diattenuator_retarder_general(azimuth=0.4,
                                                    ellipticity=0.2, p1=0.9,
                                                    p2=0.3, ret=1)
        exp = Mueller().diattenuator_azimuth_ellipticity(
            p1=0.9, p2=0.3, azimuth=0.4, ellipticity=0.2) * \
            Mueller().retarder_azimuth_ellipticity(ret=1, azimuth=0.4,
                                                   ellipticity=0.2)
        assert_close(M.M, exp.M)

    # biaxial_material
    def test_biaxial_material(self, dims):
        dn = rand(dims, 0.01, 0.2)
        az = rand_angle(dims)
        wl, th = 0.6328, 1.0
        M = Mueller().biaxial_material(ne=1.5 + dn, no=1.5, thickness=th,
                                       wavelength=wl, azimuth=az)
        assert_obj_shape(M, dims)
        R = np.mod(2 * np.pi * dn * th / wl, 2 * np.pi)
        R = np.where(R > np.pi, 2 * np.pi - R, R)
        # Pure linear retarder with eigen axes along azimuth and azimuth + 90
        assert_close(M.parameters.retardance(), R)
        assert_close(M.parameters.diattenuation(), as_array(0.0, dims))
        m = obj_matrix(M)
        opt1 = obj_matrix(Mueller().retarder_linear(ret=R, azimuth=az))
        opt2 = obj_matrix(
            Mueller().retarder_linear(ret=R, azimuth=az + 90 * degrees))
        assert np.allclose(m, opt1, atol=1e-6) or np.allclose(m, opt2,
                                                               atol=1e-6)

    def test_biaxial_material_convention(self):
        # py_pol uses the monochromatic wave convention exp(i(kz - wt)): the
        # extraordinary axis (at the given azimuth) gets the phase exp(i ne k d),
        # so with ne > no it is the fast axis of the equivalent retarder
        R = 0.5
        M = Mueller().biaxial_material(ne=1.5 + R * 0.6328 / (2 * np.pi),
                                       no=1.5, thickness=1, wavelength=0.6328,
                                       azimuth=0.3)
        exp = Mueller().retarder_linear(ret=R, azimuth=0.3)
        assert_close(M.M, exp.M)

    def test_biaxial_material_absorption(self):
        M = Mueller().biaxial_material(ne=1.5 + 0.1j, no=1.5, thickness=1,
                                       wavelength=0.6328)
        assert M.parameters.diattenuation() > 0.5

    # Generic mixed / mismatch cases of the remaining creation methods
    def test_retarder_vector_mixed(self, dims_array):
        ret = rand_angle(dims_array, 0, 180)
        M = Mueller().retarder_vector(Rv=[0.3, 0.4, 0.5], ret=ret)
        assert_obj_shape(M, dims_array)
        Rv = np.multiply.outer([0.3, 0.4, 0.5], np.ones(dims_array))
        exp = Mueller().retarder_vector(Rv=Rv, ret=ret)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_diattenuator_vector_mixed(self, dims_array):
        M00 = rand(dims_array, 0.2, 0.6)
        M = Mueller().diattenuator_vector(Dv=[0.3, 0.2, 0.1], M00=M00)
        assert_obj_shape(M, dims_array)
        Dv = np.multiply.outer([0.3, 0.2, 0.1], np.ones(dims_array))
        exp = Mueller().diattenuator_vector(Dv=Dv, M00=M00)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_biaxial_material_mixed(self, dims_array):
        az = rand_angle(dims_array)
        M = Mueller().biaxial_material(ne=1.6, no=1.5, azimuth=az)
        assert_obj_shape(M, dims_array)
        assert_close(M.parameters.mean_transmission(),
                     as_array(1.0, dims_array))

    def test_depolarizer_perfect_mixed(self, dims_array):
        gp = rand_angle(dims_array, 0, 360)
        M = Mueller().depolarizer_perfect(M00=0.5, global_phase=gp)
        assert_obj_shape(M, dims_array)
        assert_close(M.parameters.mean_transmission(),
                     as_array(0.5, dims_array))

    @pytest.mark.parametrize("method, kwargs", [
        ("depolarizer_perfect", ("M00", "global_phase")),
        ("diattenuator_perfect", ("azimuth", "global_phase")),
        ("diattenuator_circular", ("p1", "p2")),
        ("retarder_circular", ("ret", "global_phase")),
        ("half_waveplate", ("azimuth", "global_phase")),
        ("retarder_general", ("azimuth", "ellipticity")),
        ("diattenuator_general", ("alpha", "delay")),
        ("biaxial_material", ("ne", "no")),
        ("diattenuator_retarder_charac_angles", ("p1", "ret")),
    ])
    def test_mismatch_generic(self, dims_array, method, kwargs):
        args = {kwargs[0]: rand(dims_array, 0.1, 1),
                kwargs[1]: rand(BAD_SHAPE, 0.1, 1)}
        with pytest.raises(ValueError):
            getattr(Mueller(), method)(**args)

    # general_eigenstates
    def test_general_eigenstates_homogeneous(self):
        E1 = Jones_vector().general_azimuth_ellipticity(azimuth=0.4,
                                                        ellipticity=0.2)
        M = Mueller().general_eigenstates(E1, p1=0.9, p2=0.3, ret=1)
        exp = Mueller().diattenuator_azimuth_ellipticity(
            p1=0.9, p2=0.3, azimuth=0.4, ellipticity=0.2) * \
            Mueller().retarder_azimuth_ellipticity(ret=1, azimuth=0.4,
                                                   ellipticity=0.2)
        assert_close(M.M, exp.M)

    def test_general_eigenstates_inhomogeneous(self):
        E1 = Jones_vector().general_azimuth_ellipticity(azimuth=0.4,
                                                        ellipticity=0.2)
        E2 = Jones_vector().general_azimuth_ellipticity(azimuth=1.2,
                                                        ellipticity=-0.3)
        M = Mueller().general_eigenstates(E1, E2, p1=0.9, p2=0.3, ret=1)
        J = Jones_matrix().general_eigenstates(E1, E2, p1=0.9, p2=0.3, ret=1)
        assert_close(M.M, Mueller().from_Jones(J).M)

    def test_general_eigenstates_inhomogeneous_ND(self, dims):
        E1 = Jones_vector().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, -40, 40))
        E2 = Jones_vector().general_azimuth_ellipticity(
            azimuth=rand_angle(dims), ellipticity=rand_angle(dims, -40, 40))
        M = Mueller("M").general_eigenstates(E1, E2, p1=0.9, p2=0.3, ret=1)
        J = Jones_matrix().general_eigenstates(E1, E2, p1=0.9, p2=0.3, ret=1)
        assert_obj_shape(M, dims)
        assert M.name == "M"
        assert_close(M.M, Mueller().from_Jones(J).M)


################################################################################
# Operations
################################################################################


class TestOperations:

    def test_add(self, dims):
        M1, m1 = random_pure(dims)
        M2, m2 = random_pure(dims)
        M3 = M1 + M2
        assert_obj_shape(M3, dims)
        assert_close(obj_matrix(M3), m1 + m2)

    def test_add_0D_ND(self, dims_array):
        M1, m1 = random_pure(None)
        M2, m2 = random_pure(dims_array)
        M3 = M1 + M2
        assert_obj_shape(M3, dims_array)
        assert_close(obj_matrix(M3),
                     m2 + m1.reshape((4, 4) + (1, ) * len(dims_array)))

    def test_add_Jones(self):
        Jm = random_jones(None)
        M1, m1 = random_pure(None)
        M3 = M1 + Jm
        assert_close(M3.M, M1.M + Mueller().from_Jones(Jm).M)

    def test_add_wrong(self):
        with pytest.raises(ValueError):
            Mueller().vacuum() + Stokes().linear_light()
        with pytest.raises(ValueError):
            Mueller().vacuum() + 1

    def test_sub(self, dims):
        # In py_pol the minus sign means a change of the global phase (pi),
        # not a change of the sign of the matrix: M1 - M2 = M1 + (-1) * M2
        M1, m1 = random_pure(dims)
        M2, m2 = random_pure(dims)
        M3 = M1 - M2
        assert_obj_shape(M3, dims)
        exp = M1 + ((-1) * M2)
        assert_close(obj_matrix(M3), obj_matrix(exp))
        assert_close(obj_matrix(M3), m1 + m2)
        assert_close(obj_matrix(M2), m2)

    @pytest.mark.parametrize("number", [2, 0.5, np.float64(3)])
    def test_mul_number(self, dims, number):
        M, m = random_pure(dims)
        for M2 in (M * number, number * M):
            assert_obj_shape(M2, dims)
            assert_close(obj_matrix(M2), m * number)

    def test_mul_negative_number(self):
        M, m = random_pure(None)
        M2 = -2 * M
        assert_close(obj_matrix(M2), 2 * m)
        assert_angle_close(M2.parameters.global_phase(),
                           M.parameters.global_phase() + np.pi,
                           period=2 * np.pi)

    def test_mul_array(self, dims_array):
        M, m = random_pure(dims_array)
        a = rand(dims_array)
        for M2 in (M * a, a * M):
            assert_obj_shape(M2, dims_array)
            assert_close(obj_matrix(M2), m * a)

    def test_mul_array_0D_object(self, dims_array):
        M, m = random_pure(None)
        a = rand(dims_array)
        M2 = M * a
        assert_obj_shape(M2, dims_array)
        assert_close(obj_matrix(M2), np.multiply.outer(m, a))

    def test_mul_array_mismatch(self, dims_array):
        M, _ = random_pure(dims_array)
        with pytest.raises(ValueError):
            M * rand(BAD_SHAPE)

    def test_div(self, dims):
        M, m = random_pure(dims)
        M2 = M / 2
        assert_obj_shape(M2, dims)
        assert_close(obj_matrix(M2), m / 2)

    def test_mul_Stokes(self, dims):
        M, m = random_pure(dims)
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        I, dp = rand(dims, 0.5, 2), rand(dims)
        S = Stokes().general_azimuth_ellipticity(azimuth=az, ellipticity=el,
                                                 intensity=I, degree_pol=dp)
        S2 = M * S
        assert S2.type == "Stokes"
        assert_obj_shape(S2, dims)
        assert_close(obj_matrix(S2),
                     np.einsum("ij...,j...->i...", m, obj_matrix(S)))

    def test_mul_Stokes_0D_ND(self, dims_array):
        M, m = random_pure(None)
        az = rand_angle(dims_array)
        S = Stokes().general_azimuth_ellipticity(azimuth=az)
        S2 = M * S
        assert_obj_shape(S2, dims_array)
        assert_close(obj_matrix(S2),
                     np.einsum("ij,j...->i...", m, obj_matrix(S)))
        M, m = random_pure(dims_array)
        S = Stokes().general_azimuth_ellipticity(azimuth=0.3)
        S2 = M * S
        assert_obj_shape(S2, dims_array)
        assert_close(obj_matrix(S2),
                     np.einsum("ij...,j->i...", m, obj_matrix(S)))

    def test_mul_Jones_vector(self, dims):
        M, m = random_pure(dims)
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        J = Jones_vector().general_azimuth_ellipticity(azimuth=az,
                                                       ellipticity=el)
        S2 = M * J
        assert S2.type == "Stokes"
        assert_obj_shape(S2, dims)
        S_in = Stokes().from_Jones(J)
        assert_close(obj_matrix(S2),
                     np.einsum("ij...,j...->i...", m, obj_matrix(S_in)))

    def test_mul_Mueller(self, dims):
        M1, m1 = random_pure(dims)
        M2, m2 = random_pure(dims)
        M3 = M1 * M2
        assert M3.type == "Mueller"
        assert_obj_shape(M3, dims)
        assert_close(obj_matrix(M3), np.einsum("ij...,jk...->ik...", m1, m2))

    def test_mul_Mueller_0D_ND(self, dims_array):
        M1, m1 = random_pure(None)
        M2, m2 = random_pure(dims_array)
        for M3, exp in ((M1 * M2, np.einsum("ij,jk...->ik...", m1, m2)),
                        (M2 * M1, np.einsum("ij...,jk->ik...", m2, m1))):
            assert_obj_shape(M3, dims_array)
            assert_close(obj_matrix(M3), exp)

    def test_mul_Mueller_depolarizer(self, dims):
        M1, m1 = random_depolarizer(dims)
        M2, m2 = random_pure(dims)
        M3 = M1 * M2
        assert_obj_shape(M3, dims)
        assert_close(obj_matrix(M3), np.einsum("ij...,jk...->ik...", m1, m2))

    def test_mul_Jones_matrix(self, dims):
        M1, m1 = random_pure(dims)
        Jm = random_jones(dims)
        M3 = M1 * Jm
        assert M3.type == "Mueller"
        assert_obj_shape(M3, dims)
        m2 = obj_matrix(Mueller().from_Jones(Jm))
        assert_close(obj_matrix(M3), np.einsum("ij...,jk...->ik...", m1, m2))

    def test_mul_mismatch(self, dims_array):
        M1, _ = random_pure(dims_array)
        M2, _ = random_pure(BAD_SHAPE)
        with pytest.raises(ValueError):
            M1 * M2
        S = Stokes().general_azimuth_ellipticity(azimuth=rand(BAD_SHAPE))
        with pytest.raises(ValueError):
            M1 * S

    def test_mul_Jones_global_phase(self):
        J1 = Jones_matrix().retarder_linear(R=1, azimuth=0.2,
                                            global_phase=0.5)
        J2 = Jones_matrix().diattenuator_linear(p1=1, p2=0.5, global_phase=0.3)
        M = Mueller().from_Jones(J1) * Mueller().from_Jones(J2)
        assert_angle_close(M.parameters.global_phase(),
                           (J1 * J2).parameters.global_phase(),
                           period=2 * np.pi)

    def test_eq(self, dims):
        M, _ = random_pure(dims)
        assert np.all(M == M.copy())
        assert not np.any(M == 2 * M)
        assert not (M == 3)
        assert not (M == Stokes().linear_light())

    def test_getitem_1D(self):
        M, m = random_pure((5, ))
        M2 = M[1:3]
        assert_obj_shape(M2, (2, ))
        assert_close(M2.M, m[:, :, 1:3])
        M3 = M[2]
        assert M3.size == 1
        assert_close(M3.M[:, :, 0], m[:, :, 2])

    def test_getitem_ND(self):
        M, m = random_pure((3, 4))
        M2 = M[1, :]
        assert M2.size == 4
        assert_close(M2.M, m[:, :, 1, :])
        M3 = M[1, 2]
        assert M3.size == 1
        assert_close(M3.M[:, :, 0], m[:, :, 1, 2])

    def test_getitem_bool(self):
        M, m = random_pure((3, 4))
        cond = rand((3, 4)) > 0.5
        M2 = M[cond]
        assert M2.size == np.sum(cond)
        assert_close(M2.M, m[:, :, cond])

    def test_setitem(self):
        M, m = random_pure((5, ))
        M0 = Mueller().diattenuator_linear(p1=1, p2=0.2, azimuth=0.3)
        M[2] = M0
        assert_close(M.M[:, :, 2], M0.M[:, :, 0])
        assert_close(M.M[:, :, 3], m[:, :, 3])

    def test_setitem_ND(self):
        M, m = random_pure((3, 4))
        M0 = Mueller().retarder_linear(ret=1, azimuth=0.3)
        M[1, 2] = M0
        assert_close(obj_matrix(M)[:, :, 1, 2], M0.M[:, :, 0])
        assert_close(obj_matrix(M)[:, :, 0, 0], m[:, :, 0, 0])

    def test_setitem_Jones(self):
        M, _ = random_pure((5, ))
        Jm = random_jones(None)
        M[1] = Jm
        assert_close(M.M[:, :, 1], Mueller().from_Jones(Jm).M[:, :, 0])

    def test_iter_len(self):
        M, m = random_pure((5, ))
        assert len(M) == 5
        elems = [e for e in M]
        assert len(elems) == 5
        for ind, e in enumerate(elems):
            assert_close(e.M[:, :, 0], m[:, :, ind])

    def test_repr(self, dims):
        M, _ = random_pure(dims)
        assert isinstance(repr(M), str)
        assert "empty" in repr(Mueller().from_matrix(np.zeros((4, 4))))


################################################################################
# Manipulation
################################################################################


class TestManipulation:

    def test_purify_pure(self, dims):
        M, _ = random_pure(dims)
        M.set_global_phase(0.3)
        m = obj_matrix(M).copy()
        M2 = M.purify(keep=True)
        assert_close(obj_matrix(M), m)
        assert_obj_shape(M2, dims)
        assert_close(obj_matrix(M2), m)
        assert_close(np.ravel(M2.parameters.global_phase()), 0.3 * np.ones(M2.size))

    def test_purify_mixture(self, dims):
        # Pure matrix mixed with a perfect depolarizer: the pure part is
        # proportional to the original pure matrix, and it is pure
        M, _ = random_pure(dims)
        M = M / M.parameters.mean_transmission()
        m = 0.7 * obj_matrix(M)
        m[0, 0, ...] += 0.3
        Mmix = Mueller().from_matrix(m)
        Mmix.name = "M"
        Mp = Mmix.purify()
        assert Mp.name == "Pure part of M"
        assert_obj_shape(Mp, dims)
        assert np.all(Mp.checks.is_pure())
        # The original M00 is kept: it is the original pure matrix
        assert_close(obj_matrix(Mp), obj_matrix(M))
        assert Mmix.purify(keep=True, change_name=False).name == "Pure part of M"

    @pytest.mark.parametrize("case", ["array", "number", "0D_object"])
    def test_rotate(self, dims, case):
        if case == "0D_object":
            M, m = random_pure(None)
            angle = rand_angle(dims)
        else:
            M, m = random_pure(dims)
            angle = rand_angle(dims) if case == "array" else 30 * degrees
        M.rotate(angle=angle)
        assert_obj_shape(M, dims)
        # R(-angle) M R(angle)
        c, s = np.cos(2 * angle), np.sin(2 * angle)
        z, o = 0 * c, 0 * c + 1
        R = np.array([[o, z, z, z], [z, c, s, z], [z, -s, c, z],
                      [z, z, z, o]])
        Rm = np.array([[o, z, z, z], [z, c, -s, z], [z, s, c, z],
                       [z, z, z, o]])
        exp = np.einsum("ij...,jk...,kl...->il...", Rm, m, R)
        assert_close(obj_matrix(M), exp)

    def test_rotate_linear_diattenuator(self, dims):
        az, angle = rand_angle(dims), rand_angle(dims)
        M = Mueller().diattenuator_linear(p1=1, p2=0.3, azimuth=az)
        M.rotate(angle)
        exp = Mueller().diattenuator_linear(p1=1, p2=0.3, azimuth=az + angle)
        assert_close(obj_matrix(M), obj_matrix(exp))

    def test_rotate_keep(self):
        M, m = random_pure((5, ))
        M2 = M.rotate(angle=10 * degrees, keep=True)
        assert_close(M.M, m)
        assert M2 is not M
        assert M.rotate(angle=10 * degrees) is M

    def test_rotate_global_phase(self):
        M = Mueller().filter_amplifier(D=0.5, global_phase=1.0)
        M.rotate(0.3)
        assert_close(M.parameters.global_phase(), 1.0)

    def test_rotate_global_phase_vs_Jones(self, dims):
        # The global phase after rotating is the same as in Jones formalism
        # (phase of J00 of the rotated Jones matrix)
        J = random_jones(dims, amplitude=0.5)
        angle = rand_angle(dims)
        M = Mueller().from_Jones(J)
        M.rotate(angle)
        J.rotate(angle)
        assert_obj_shape(M, dims)
        assert_close(np.exp(1j * M.parameters.global_phase()),
                     np.exp(1j * J.parameters.global_phase()))

    @pytest.mark.parametrize("method, kwargs", [
        ("retarder_linear", dict(R=0.7)),
        ("diattenuator_linear", dict(p1=1, p2=0.5)),
        ("quarter_waveplate", {}), ("half_waveplate", {}),
        ("diattenuator_retarder_linear", dict(p1=1, p2=0.5, R=0.7))])
    def test_creation_global_phase_vs_Jones(self, method, kwargs):
        # Creation methods with azimuth keep the global phase, as in Jones
        M = getattr(Mueller(), method)(azimuth=0.2, global_phase=0.6, **kwargs)
        J = getattr(Jones_matrix(), method)(azimuth=0.2, global_phase=0.6,
                                            **kwargs)
        assert_close(M.parameters.global_phase(), 0.6)
        assert_close(M.M, Mueller().from_Jones(J).M)
        assert_close(Mueller().from_Jones(J).parameters.global_phase(), 0.6)

    def test_rotate_mismatch(self, dims_array):
        M, _ = random_pure(dims_array)
        with pytest.raises(ValueError):
            M.rotate(angle=rand(BAD_SHAPE))

    def test_rotate_mirror(self, capsys):
        M = Mueller().mirror(ref=0.9)
        M2 = M.rotate(angle=0.4)
        assert "Warning" in capsys.readouterr().out
        assert_close(M2.M[:, :, 0], np.diag([0.9, 0.9, -0.9, -0.9]))

    def test_sum_all(self, dims):
        M, m = random_pure(dims)
        M2 = M.sum(keep=True)
        assert M2.size == 1
        assert_close(M2.M[:, :, 0],
                     np.sum(m.reshape(4, 4, -1), axis=2))

    def test_sum_axis(self):
        M, m = random_pure((2, 3, 2))
        M2 = M.sum(axis=1, keep=True)
        assert_obj_shape(M2, (2, 2))
        assert_close(obj_matrix(M2), np.sum(m, axis=3))
        M3 = M.sum(axis=(0, 2), keep=True)
        assert_obj_shape(M3, (3, ))
        assert_close(obj_matrix(M3), np.sum(m, axis=(2, 4)))

    def test_sum_wrong_axis(self):
        M, _ = random_pure((3, 4))
        with pytest.raises(ValueError):
            M.sum(axis=3)

    def test_prod_all(self, dims):
        M, m = random_pure(dims)
        M2 = M.prod(keep=True)
        assert M2.size == 1
        flat = m.reshape(4, 4, -1)
        exp = flat[:, :, 0]
        for ind in range(1, flat.shape[2]):
            exp = exp @ flat[:, :, ind]
        assert_close(M2.M[:, :, 0], exp)

    def test_prod_axis(self):
        M, m = random_pure((2, 3, 2))
        M2 = M.prod(axis=1, keep=True)
        assert_obj_shape(M2, (2, 2))
        exp = np.einsum("ij...,jk...,kl...->il...", m[:, :, :, 0],
                        m[:, :, :, 1], m[:, :, :, 2])
        assert_close(obj_matrix(M2), exp)

    def test_add_global_phase(self, dims):
        M, _ = random_pure(dims)
        gp0 = M.parameters.global_phase()
        phase = rand_angle(dims, 0, 360)
        M.add_global_phase(phase=phase)
        assert_obj_shape(M, dims)
        assert_close(M.parameters.global_phase(), gp0 + phase)

    def test_add_global_phase_mismatch(self, dims_array):
        M, _ = random_pure(dims_array)
        with pytest.raises(ValueError):
            M.add_global_phase(phase=rand(BAD_SHAPE))

    def test_set_global_phase(self, dims):
        M, _ = random_pure(dims)
        phase = rand_angle(dims, 0, 360)
        M.set_global_phase(phase=phase)
        assert_obj_shape(M, dims)
        assert_close(M.parameters.global_phase(), phase)

    def test_set_global_phase_none(self, dims):
        # An unknown phase (None) is stored as unknown, also with keep=True
        M, _ = random_pure(dims)
        phase = M.parameters.global_phase(out_number=False)
        M2 = M.set_global_phase(phase=None, keep=True)
        assert np.all(np.isnan(M2.parameters.global_phase()))
        assert_close(M.parameters.global_phase(out_number=False), phase)
        M.set_global_phase(phase=None)
        assert np.all(np.isnan(M.parameters.global_phase()))

    def test_set_global_phase_number(self, dims_array):
        M, _ = random_pure(dims_array)
        M.set_global_phase(phase=1)
        assert_close(M.parameters.global_phase(), as_array(1.0, dims_array))

    def test_remove_global_phase(self, dims):
        M, m = random_pure(dims)
        M.remove_global_phase()
        assert_close(M.parameters.global_phase(), as_array(0.0, dims))
        assert_close(obj_matrix(M), m)

    def test_remove_global_phase_keep(self, dims):
        M, m = random_pure(dims)
        M.set_global_phase(0.7)
        M2 = M.remove_global_phase(keep=True)
        assert_close(M.parameters.global_phase(), as_array(0.7, dims))
        assert_close(M2.parameters.global_phase(), as_array(0.0, dims))
        assert_obj_shape(M2, dims)

    def test_reciprocal(self, dims, request):
        M, m = random_pure(dims)
        M.reciprocal()
        assert_obj_shape(M, dims)
        # Q M^T Q, Q = diag(1, 1, -1, 1)
        Q = np.diag([1, 1, -1, 1])
        exp = np.einsum("ij,kj...,kl->il...", Q, m, Q)
        assert_close(obj_matrix(M), exp)

    def test_reciprocal_twice(self, dims):
        M, m = random_pure(dims)
        M = M.reciprocal(keep=True).reciprocal(keep=True)
        assert_close(obj_matrix(M), m)

    def test_transpose(self, dims):
        M, m = random_pure(dims)
        M2 = M.transpose(keep=True)
        assert_obj_shape(M2, dims)
        assert_close(obj_matrix(M2), np.swapaxes(m, 0, 1))
        assert_close(obj_matrix(M), m)

    def test_reciprocal_keep(self, dims):
        M, m = random_pure(dims)
        M2 = M.reciprocal(keep=True)
        assert_obj_shape(M2, dims)
        assert_close(obj_matrix(M), m)
        Q = np.diag([1, 1, -1, 1])
        assert_close(obj_matrix(M2), np.einsum("ij,kj...,kl->il...", Q, m, Q))

    def test_transpose_no_keep(self, dims, request):
        M, m = random_pure(dims)
        M.transpose()
        assert_obj_shape(M, dims)
        assert_close(obj_matrix(M), np.swapaxes(m, 0, 1))

    def test_inverse_keep(self, dims):
        M, m = random_pure(dims)
        M2 = M.inverse(keep=True)
        assert_obj_shape(M2, dims)
        assert_close(obj_matrix(M), m)
        # M^-1 M = I
        I = Mueller().vacuum(length=M.size, shape_like=M)
        assert_close(obj_matrix(M2 * M), obj_matrix(I), tol=1e-5)

    def test_inverse(self, dims, request):
        M, m = random_pure(dims)
        M.inverse()
        assert_obj_shape(M, dims)
        inv = np.moveaxis(np.linalg.inv(np.moveaxis(m.reshape(4, 4, -1), -1,
                                                    0)), 0, -1)
        assert_close(obj_matrix(M), inv.reshape(m.shape), tol=1e-5)

    def test_covariance_matrix(self, dims):
        M, m = random_pure(dims)
        H = M.covariance_matrix(keep=True)
        assert_obj_shape(H, dims)
        Hm = H.M
        # Hermitian, trace = M00, pure -> rank 1
        assert_close(Hm, np.conj(np.swapaxes(Hm, 0, 1)))
        assert_close(np.real(np.trace(Hm)), m[0, 0].flatten())
        vals = np.linalg.eigvalsh(np.moveaxis(Hm, -1, 0))
        assert_close(vals[:, :3], np.zeros((M.size, 3)), tol=1e-6)

    def test_covariance_matrix_no_keep(self, dims, request):
        M, m = random_pure(dims)
        M.covariance_matrix()
        assert_obj_shape(M, dims)

    def test_covariance_matrix_depolarizer(self):
        M = Mueller().depolarizer_perfect(M00=1)
        H = M.covariance_matrix(keep=True)
        assert_close(H.M[:, :, 0], np.eye(4) / 4)

    # Parent methods
    def test_copy(self):
        M, m = random_pure((5, ))
        M2 = M.copy()
        M2.M[0, 0, 0] = 10
        assert_close(M.M, m)
        assert len(M.copy(N=3)) == 3

    def test_stretch(self):
        M, m = random_pure(None)
        M.stretch(length=5)
        assert_obj_shape(M, (5, ))
        assert_close(M.M, np.multiply.outer(m, np.ones(5)))

    def test_reshape_flatten_shape_like(self):
        M, m = random_pure((12, ))
        M.reshape((3, 4))
        assert_obj_shape(M, (3, 4))
        M.flatten()
        assert_obj_shape(M, (12, ))
        M.shape_like(rand((4, 3)))
        assert_obj_shape(M, (4, 3))
        with pytest.raises(ValueError):
            M.shape_like(rand((5, )))

    def test_flip(self):
        M, m = random_pure((5, ))
        M.flip()
        assert_close(M.M, m[:, :, ::-1])

    def test_flip_axis(self):
        M, m = random_pure((3, 4))
        M.flip(axis=1)
        assert_close(obj_matrix(M), m[:, :, :, ::-1])

    def test_get_list(self):
        M, m = random_pure((3, ))
        lst = M.get_list()
        assert len(lst) == 3
        assert_close(lst[1], m[:, :, 1])
        M, m = random_pure(None)
        assert_close(M.get_list(), m)

    def test_concatenate(self):
        M1, m1 = random_pure((3, ))
        M2, m2 = random_pure((2, ))
        M1.concatenate([M2])
        assert_obj_shape(M1, (5, ))
        assert_close(M1.M, np.concatenate((m1, m2), axis=2))
        with pytest.raises(ValueError):
            M1.concatenate([Stokes().linear_light()])

    def test_clear(self):
        M, _ = random_pure((3, ))
        M.clear()
        assert M.name == "Mpure"


################################################################################
# Parameters
################################################################################


class TestParameters:

    def test_matrix(self, dims):
        M, m = random_pure(dims)
        mat = M.parameters.matrix()
        if dims is None:
            assert_close(mat, m.reshape(4, 4, 1))
        else:
            assert_close(mat, m)

    def test_matrix_shape(self):
        M, m = random_pure((12, ))
        assert M.parameters.matrix(shape=(3, 4)).shape == (4, 4, 3, 4)
        assert M.parameters.matrix(shape_like=rand((4, 3))).shape == (4, 4, 4,
                                                                      3)

    def test_components(self, dims):
        M, m = random_pure(dims)
        comps = M.parameters.components()
        assert len(comps) == 16
        for ind in range(16):
            assert_param_shape(comps[ind], dims)
            assert_close(comps[ind], m[ind // 4, ind % 4])

    def test_components_out_number_false(self):
        M, _ = random_pure(None)
        comps = M.parameters.components(out_number=False)
        assert np.shape(comps[0]) == (1, )

    def test_components_shape(self):
        M, _ = random_pure((12, ))
        comps = M.parameters.components(shape=(3, 4))
        assert np.shape(comps[0]) == (3, 4)
        comps = M.parameters.components(shape_like=rand((4, 3)))
        assert np.shape(comps[0]) == (4, 3)

    def test_components_verbose(self, capsys):
        M, _ = random_pure((3, ))
        M.parameters.components(verbose=True)
        assert len(capsys.readouterr().out) > 0

    def test_mean_transmission(self, dims):
        M, m = random_pure(dims)
        M00 = M.parameters.mean_transmission()
        assert_param_shape(M00, dims)
        assert_close(M00, m[0, 0])

    def test_mean_transmission_options(self, capsys):
        M, m = random_pure(None)
        assert np.shape(M.parameters.mean_transmission(out_number=False)) == (1,)
        M, m = random_pure((12, ))
        assert np.shape(M.parameters.mean_transmission(shape=(3, 4))) == (3, 4)
        M.parameters.mean_transmission(verbose=True)
        assert "mean transmission" in capsys.readouterr().out

    def test_diattenuation_vector(self, dims):
        M, m = random_pure(dims)
        Dv = M.parameters.diattenuation_vector()
        assert Dv.shape[0] == 3
        if is_nd(dims):
            assert Dv.shape == (3, ) + dims
        assert_close(shp(Dv, dims, (3, )), m[0, 1:] / m[0, 0])
        Dv2 = M.parameters.diattenuation_vector(normalize=False)
        assert_close(shp(Dv2, dims, (3, )), m[0, 1:])

    def test_diattenuation_vector_as_Stokes(self, dims):
        M, p = random_diattenuator(dims)
        S = M.parameters.diattenuation_vector(as_Stokes=True)
        assert S.type == "Stokes"
        assert_angle_close(S.parameters.azimuth(), p["azimuth"])
        assert_close(S.parameters.ellipticity_angle(), p["ellipticity"])

    def test_polarizance_vector(self, dims):
        M, m = random_pure(dims)
        Pv = M.parameters.polarizance_vector()
        if is_nd(dims):
            assert Pv.shape == (3, ) + dims
        assert_close(shp(Pv, dims, (3, )), m[1:, 0] / m[0, 0])
        Pv2 = M.parameters.polarizance_vector(normalize=False)
        assert_close(shp(Pv2, dims, (3, )), m[1:, 0])

    def test_small_matrix(self, dims):
        M, m = random_pure(dims)
        sm = M.parameters.small_matrix()
        sh = (3, 3) + (() if dims is None else dims)
        assert_close(np.reshape(sm, sh), m[1:, 1:] / m[0, 0])
        sm2 = M.parameters.small_matrix(normalize=False)
        assert_close(np.reshape(sm2, sh), m[1:, 1:])

    def test_blocks(self, dims):
        M, m = random_pure(dims)
        M00, Dv, Pv, sm = M.parameters.blocks()
        assert_param_shape(M00, dims)
        assert_close(M00, m[0, 0])
        assert_close(shp(Dv, dims, (3, )), m[0, 1:] / m[0, 0])
        assert_close(shp(Pv, dims, (3, )), m[1:, 0] / m[0, 0])
        sh = (3, 3) + (() if dims is None else dims)
        assert_close(np.reshape(sm, sh), m[1:, 1:] / m[0, 0])

    def test_blocks_round_trip(self, dims_array):
        M, m = random_pure(dims_array)
        M00, Dv, Pv, sm = M.parameters.blocks()
        M2 = Mueller().from_blocks(Dv=Dv, Pv=Pv, m=sm, M00=M00)
        assert_close(obj_matrix(M2), m)

    def test_blocks_verbose(self, capsys):
        M, _ = random_pure((3, ))
        M.parameters.blocks(verbose=True)
        assert "block components" in capsys.readouterr().out

    def test_global_phase(self, dims):
        gp = rand_angle(dims, 0, 360)
        M = Mueller().filter_amplifier(D=0.5, global_phase=gp)
        val = M.parameters.global_phase()
        assert_param_shape(val, dims)
        assert_close(val, gp)

    def test_global_phase_from_Jones(self, dims):
        Jm = random_jones(dims)
        M = Mueller().from_Jones(Jm)
        val = M.parameters.global_phase()
        assert_param_shape(val, dims)
        assert_angle_close(val, Jm.parameters.global_phase(),
                           period=2 * np.pi)

    def test_global_phase_None(self, dims_array):
        M, _ = random_pure(dims_array)
        M.global_phase = None
        gp = M.parameters.global_phase()
        assert_param_shape(gp, dims_array)
        assert np.all(np.isnan(gp))
        gp = M.parameters.global_phase(give_nan=False)
        assert_close(gp, np.zeros(dims_array))

    def test_inhomogeneity(self, dims, request):
        M = Mueller().diattenuator_linear(p1=rand(dims, 0.6, 1),
                                          p2=rand(dims, 0.1, 0.5),
                                          azimuth=rand_angle(dims))
        eta = M.parameters.inhomogeneity()
        assert_param_shape(eta, dims)
        assert_close(eta, as_array(0.0, dims), tol=1e-4)

    @pytest.mark.parametrize("kind", ["diattenuator", "retarder",
                                      "diattenuator_retarder"])
    def test_inhomogeneity_homogeneous_elliptical(self, kind):
        if kind == "diattenuator":
            M = Mueller().diattenuator_azimuth_ellipticity(
                Tmax=0.8, Tmin=0.2, azimuth=0.5, ellipticity=0.3)
        elif kind == "retarder":
            M = Mueller().retarder_azimuth_ellipticity(ret=1, azimuth=0.5,
                                                       ellipticity=0.3)
        else:
            M = Mueller().diattenuator_retarder_linear(p1=1, p2=0.4, ret=1,
                                                       azimuth=0.5)
        assert_close(M.parameters.inhomogeneity(), 0.0, tol=1e-4)

    def test_inhomogeneity_vs_Jones(self):
        # Random pure Mueller matrices: same as the Jones (Lu-Chipman) result
        rng = np.random.default_rng(6)
        c = rng.normal(size=(4, 300)) + 1j * rng.normal(size=(4, 300))
        J = Jones_matrix().from_components(list(c))
        M = Mueller().from_Jones(J)
        assert_close(M.parameters.inhomogeneity(), J.parameters.inhomogeneity())
        # t00 = 0 uses another basis
        c[0] = 0
        J = Jones_matrix().from_components(list(c))
        M = Mueller().from_Jones(J)
        assert_close(M.parameters.inhomogeneity(), J.parameters.inhomogeneity())

    @pytest.mark.parametrize("comp, eta", [([0, 1, 0, 0], 1), ([0, 1, 1, 0], 0),
                                           ([0, 1, 0, 1], np.sqrt(0.5)),
                                           ([1, 0, 0, 1], 0)])
    def test_inhomogeneity_special(self, comp, eta):
        M = Mueller().from_Jones(Jones_matrix().from_components(comp))
        assert_close(M.parameters.inhomogeneity(), eta)

    def test_inhomogeneity_non_pure(self):
        # Pure matrices mixed with a perfect depolarizer: the pure part (largest
        # eigenvalue of the covariance matrix) is the original pure matrix
        rng = np.random.default_rng(8)
        c = rng.normal(size=(4, 20)) + 1j * rng.normal(size=(4, 20))
        J = Jones_matrix().from_components(list(c))
        Mj = Mueller().from_Jones(J)
        Mj = Mj / Mj.parameters.mean_transmission()
        m = 0.7 * Mj.M
        m[0, 0, :] += 0.3
        M = Mueller().from_matrix(m)
        eta = J.parameters.inhomogeneity()
        # Default: NaN
        assert np.all(np.isnan(M.parameters.inhomogeneity()))
        cond = M.checks.is_homogeneous(non_pure="nan")
        assert np.all(np.isnan(cond))
        cond = M.checks.is_homogeneous()
        assert cond.dtype == bool and not np.any(cond)
        # Mixed pure and non pure matrices
        Mm = Mueller().from_matrix(np.concatenate((m, Mj.M), axis=-1))
        cond = Mm.checks.is_homogeneous(non_pure="nan")
        assert np.all(np.isnan(cond[:20]))
        assert_close(cond[20:], (eta <= 1e-6).astype(float))
        assert_close(Mm.checks.is_homogeneous(non_pure="false"),
                     np.concatenate((np.zeros(20, dtype=bool), eta <= 1e-6)))
        with pytest.raises(ValueError):
            M.checks.is_homogeneous(non_pure="wrong")
        # 0D
        assert Mueller().vacuum().checks.is_homogeneous() is True
        M0 = Mueller().depolarizer_perfect()
        assert np.isnan(M0.checks.is_homogeneous(non_pure="nan"))
        assert M0.checks.is_homogeneous() is False
        # Pure part, with and without warning
        with pytest.warns(UserWarning):
            assert_close(M.parameters.inhomogeneity(non_pure="pure_warning"), eta)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert_close(M.parameters.inhomogeneity(non_pure="pure"), eta)
            # Pure matrices do not raise the warning
            Mj.parameters.inhomogeneity(non_pure="pure_warning")
        assert_close(M.checks.is_homogeneous(non_pure="pure"), eta <= 1e-6)
        with pytest.raises(ValueError):
            M.parameters.inhomogeneity(non_pure="wrong")

    def test_inhomogeneity_inhomogeneous(self):
        # Product of two diattenuators with non-orthogonal axes
        M = Mueller().diattenuator_linear(p1=1, p2=0.2) * \
            Mueller().diattenuator_azimuth_ellipticity(
                p1=1, p2=0.2, azimuth=30 * degrees, ellipticity=10 * degrees)
        assert M.parameters.inhomogeneity() > 0.01

    def test_diattenuation(self, dims):
        M, p = random_diattenuator(dims)
        D = M.parameters.diattenuation()
        assert_param_shape(D, dims)
        assert_close(D, (p["Tmax"] - p["Tmin"]) / (p["Tmax"] + p["Tmin"]))

    def test_diattenuation_linear_circular(self, dims):
        M, p = random_diattenuator(dims)
        D = (p["Tmax"] - p["Tmin"]) / (p["Tmax"] + p["Tmin"])
        Dl = M.parameters.diattenuation_linear()
        Dc = M.parameters.diattenuation_circular()
        assert_param_shape(Dl, dims)
        assert_param_shape(Dc, dims)
        assert_close(Dl, D * np.cos(2 * p["ellipticity"]))
        assert_close(Dc, D * np.abs(np.sin(2 * p["ellipticity"])))

    def test_polarizance(self, dims):
        M, m = random_pure(dims)
        P = M.parameters.polarizance()
        assert_param_shape(P, dims)
        assert_close(P, np.linalg.norm(m[1:, 0], axis=0) / m[0, 0])

    def test_polarizance_linear_circular(self, dims):
        M, m = random_pure(dims)
        Pl = M.parameters.polarizance_linear()
        Pc = M.parameters.polarizance_circular()
        assert_param_shape(Pl, dims)
        assert_param_shape(Pc, dims)
        assert_close(Pl, np.linalg.norm(m[1:3, 0], axis=0) / m[0, 0])
        assert_close(Pc, np.abs(m[3, 0]) / m[0, 0])

    def test_diattenuation_options(self, capsys):
        M, _ = random_diattenuator(None)
        assert np.shape(M.parameters.diattenuation(out_number=False)) == (1, )
        M, _ = random_diattenuator((12, ))
        assert np.shape(M.parameters.diattenuation(shape=(3, 4))) == (3, 4)
        assert np.shape(M.parameters.polarizance(shape_like=rand(
            (4, 3)))) == (4, 3)
        M.parameters.diattenuation(verbose=True)
        assert "diattenuation" in capsys.readouterr().out

    def test_degree_polarizance(self, dims):
        M, _ = random_pure(dims)
        Dp = M.parameters.degree_polarizance()
        assert_param_shape(Dp, dims)
        D = M.parameters.diattenuation()
        P = M.parameters.polarizance()
        assert_close(Dp, np.sqrt((D**2 + P**2) / 2))

    def test_spheric_purity(self, dims):
        M, _ = random_pure(dims)
        Ps = M.parameters.spheric_purity()
        assert_param_shape(Ps, dims)
        sm = shp(M.parameters.small_matrix(), dims, (3, 3))
        assert_close(Ps, np.sqrt(np.sum(sm**2, axis=(0, 1)) / 3))

    def test_polarimetric_purity(self, dims):
        M, _ = random_pure(dims)
        PP = M.parameters.polarimetric_purity()
        assert_param_shape(PP, dims)
        assert_close(PP, as_array(1.0, dims))
        DI = M.parameters.depolarization_index()
        assert_param_shape(DI, dims)

    def test_depolarization_index_pure(self):
        M = Mueller().retarder_linear(ret=0.5, azimuth=0.3)
        assert_close(M.parameters.depolarization_index(), 0.0)

    def test_polarimetric_purity_depolarizer(self, dims):
        d = rand(dims, 0, 0.9)
        M = Mueller().depolarizer_diagonal(d=d)
        PP = M.parameters.polarimetric_purity()
        assert_param_shape(PP, dims)
        # Gil: PP^2 = (sum Mij^2 / M00^2 - 1) / 3
        assert_close(PP, d)
        assert_close(M.parameters.depolarization_index(), np.sqrt(1 - d**2))

    def test_polarimetric_purity_indices(self, dims):
        M, _ = random_pure(dims)
        P1, P2, P3 = M.parameters.polarimetric_purity_indices()
        for P in (P1, P2, P3):
            assert_param_shape(P, dims)
            assert_close(P, as_array(1.0, dims), tol=1e-5)
        M = Mueller().depolarizer_perfect(M00=rand(dims, 0.5, 1))
        P1, P2, P3 = M.parameters.polarimetric_purity_indices()
        for P in (P1, P2, P3):
            assert_close(P, as_array(0.0, dims), tol=1e-6)

    def test_polarimetric_purity_indices_depolarizer(self, dims):
        M, _ = random_depolarizer(dims)
        P1, P2, P3 = M.parameters.polarimetric_purity_indices()
        # Computation from the eigenvalues of the covariance matrix
        H = M.covariance_matrix(keep=True)
        lam = np.sort(np.linalg.eigvalsh(np.moveaxis(H.M, -1, 0)),
                      axis=1)[:, ::-1]
        tr = np.sum(lam, axis=1)
        exp = [(lam[:, 0] - lam[:, 1]) / tr,
               (lam[:, 0] + lam[:, 1] - 2 * lam[:, 2]) / tr,
               (lam[:, 0] + lam[:, 1] + lam[:, 2] - 3 * lam[:, 3]) / tr]
        for P, e in zip((P1, P2, P3), exp):
            assert_param_shape(P, dims)
            assert_close(np.reshape(P, -1), e, tol=1e-5)

    def test_transmissions(self, dims):
        M, p = random_diattenuator(dims)
        Tmax, Tmin = M.parameters.transmissions()
        assert_param_shape(Tmax, dims)
        assert_close(Tmax, p["Tmax"])
        assert_close(Tmin, p["Tmin"])
        p1, p2 = M.parameters.transmissions(kind="field")
        assert_close(p1, np.sqrt(p["Tmax"]))
        assert_close(p2, np.sqrt(p["Tmin"]))
        res = M.parameters.transmissions(kind="all")
        assert len(res) == 4

    def test_retardance(self, dims):
        M, p = random_retarder(dims)
        R = M.parameters.retardance()
        assert_param_shape(R, dims)
        assert_close(R, p["ret"])

    def test_retardance_options(self, capsys):
        M, p = random_retarder(None)
        assert np.shape(M.parameters.retardance(out_number=False)) == (1, )
        M, p = random_retarder((12, ))
        assert np.shape(M.parameters.retardance(shape=(3, 4))) == (3, 4)
        M.parameters.retardance(verbose=True)
        assert "retardance" in capsys.readouterr().out

    def test_retardance_vector(self, dims):
        M, p = random_retarder(dims)
        Rv = M.parameters.retardance_vector()
        assert Rv.shape[0] == 3
        S = Stokes().general_azimuth_ellipticity(azimuth=p["azimuth"],
                                                 ellipticity=p["ellipticity"])
        u = np.array(S.parameters.components()[1:])
        assert_close(shp(Rv, dims, (3, )), u)
        Rv = M.parameters.retardance_vector(kind="complete")
        assert_close(shp(Rv, dims, (3, )), u * p["ret"])
        Rv = M.parameters.retardance_vector(kind="straight")
        assert_close(shp(Rv, dims, (3, )), u * p["ret"] / np.pi)

    def test_retardance_vector_half_wave(self):
        M = Mueller().retarder_azimuth_ellipticity(ret=np.pi, azimuth=0.3,
                                                   ellipticity=0.2)
        Rv = M.parameters.retardance_vector()
        S = Stokes().general_azimuth_ellipticity(azimuth=0.3,
                                                 ellipticity=0.2)
        u = np.array(S.parameters.components())[1:]
        # Retardance vector is defined up to its sign for R = 180 deg
        assert np.allclose(Rv[:, 0], u, atol=1e-6) or \
            np.allclose(Rv[:, 0], -u, atol=1e-6)

    def test_retardance_vector_half_wave_ND(self, dims):
        az, el = rand_angle(dims), rand_angle(dims, -45, 45)
        M = Mueller().retarder_azimuth_ellipticity(ret=np.pi, azimuth=az,
                                                   ellipticity=el)
        Rv = np.reshape(M.parameters.retardance_vector(), (3, -1))
        S = Stokes().general_azimuth_ellipticity(azimuth=az, ellipticity=el)
        u = np.reshape(np.array(S.parameters.components())[1:], (3, -1))
        # Sign convention: first non-zero component positive
        first = np.argmax(np.abs(u) > 1e-6, axis=0)
        u = u * np.sign(u[first, np.arange(u.shape[1])])
        assert_close(Rv, u)
        if dims is not None:
            assert_param_shape(M.parameters.retardance_vector()[0], dims)

    @pytest.mark.parametrize("delta", [0, 1e-7, 1e-5, 1e-3])
    def test_retardance_vector_near_half_wave(self, delta):
        R = np.pi - delta
        M = Mueller().retarder_azimuth_ellipticity(ret=R, azimuth=0.3,
                                                   ellipticity=0.2)
        Rv = np.ravel(M.parameters.retardance_vector())
        u = np.array(Stokes().general_azimuth_ellipticity(
            azimuth=0.3, ellipticity=0.2).parameters.components())[1:]
        assert np.allclose(Rv, u, atol=1e-5) or np.allclose(Rv, -u, atol=1e-5)

    @pytest.mark.parametrize("Rv0", [[0, -1, 0], [0, 0, -1], [-0.6, 0, 0.8]])
    def test_retardance_vector_half_wave_sign(self, Rv0):
        M = Mueller().retarder_vector(Rv=np.array(Rv0, dtype=float),
                                      ret=np.pi, kind="norm")
        Rv = np.ravel(M.parameters.retardance_vector())
        assert_close(Rv, -np.array(Rv0, dtype=float))

    def test_vectors_0D_shape(self):
        # Convention: the 3 vectors are 3x1 arrays for 0D objects
        M = Mueller().diattenuator_retarder_linear(p1=1, p2=0.5, R=0.4,
                                                   azimuth=0.3)
        assert np.shape(M.parameters.diattenuation_vector()) == (3, 1)
        assert np.shape(M.parameters.polarizance_vector()) == (3, 1)
        assert np.shape(M.parameters.retardance_vector()) == (3, 1)

    def test_retardance_vector_zero(self):
        M = Mueller().vacuum()
        Rv = M.parameters.retardance_vector()
        assert_close(np.linalg.norm(Rv), 1.0)

    def test_eig(self, dims):
        M, m = random_pure(dims)
        vals, vects = M.parameters.eig()
        assert len(vals) == 4 and len(vects) == 4
        assert_param_shape(vals[0], dims)
        flat = m.reshape(4, 4, -1)
        for v, e in zip(vals, vects):
            v = np.reshape(v, -1)
            e = np.reshape(e, (4, -1))
            assert_close(np.einsum("ij...,j...->i...", flat, e), e * v,
                         tol=1e-5)

    def test_eig_as_matrix(self, dims):
        M, m = random_pure(dims)
        vals, vects = M.parameters.eig(values_as_matrix=True,
                                       vectors_as_matrix=True)
        sh = () if dims is None or len(dims) < 2 else dims
        flat = m.reshape(4, 4, -1)
        vals = vals.reshape(4, -1)
        vects = vects.reshape(4, 4, -1)
        assert_close(np.einsum("ij...,jk...->ik...", flat, vects),
                     vects * vals[np.newaxis], tol=1e-5)
        if is_nd(dims):
            assert np.shape(vals) == (4, M.size)

    def test_eigenvalues(self, dims):
        M, m = random_pure(dims)
        vals = M.parameters.eigenvalues()
        assert len(vals) == 4
        for v in vals:
            assert_param_shape(v, dims)
        exp = np.linalg.eigvals(np.moveaxis(m.reshape(4, 4, -1), -1, 0))
        got = np.array([np.reshape(v, -1) for v in vals]).T
        assert_close(np.sort_complex(got), np.sort_complex(exp), tol=1e-5)
        mat = M.parameters.eigenvalues(values_as_matrix=True)
        assert np.shape(mat)[0] == 4

    def test_eigenvectors(self, dims):
        M, m = random_pure(dims)
        vects = M.parameters.eigenvectors()
        assert len(vects) == 4
        vals = M.parameters.eigenvalues()
        flat = m.reshape(4, 4, -1)
        for v, e in zip(vals, vects):
            e = np.reshape(e, (4, -1))
            assert_close(np.einsum("ij...,j...->i...", flat, e),
                         e * np.reshape(v, -1), tol=1e-5)
        for e in vects:
            assert np.shape(e) == (4, ) + (() if dims is None else dims)

    def test_eigenvectors_verbose(self, capsys):
        M, _ = random_pure((3, ))
        vects = M.parameters.eigenvectors(verbose=True)
        assert len(vects) == 4
        assert "eigenvectors" in capsys.readouterr().out

    def test_eigenvectors_as_matrix(self, dims):
        M, m = random_pure(dims)
        vects = M.parameters.eigenvectors(vectors_as_matrix=True)
        vals = M.parameters.eigenvalues(values_as_matrix=True)
        assert np.shape(vects)[:2] == (4, 4)
        vects, vals = vects.reshape(4, 4, -1), vals.reshape(4, -1)
        assert_close(np.einsum("ij...,jk...->ik...", m.reshape(4, 4, -1),
                               vects), vects * vals[np.newaxis], tol=1e-5)

    def test_eigenstates(self, dims):
        M, p = random_retarder(dims)
        S1, S2 = M.parameters.eigenstates()
        assert S1.type == "Stokes"
        assert_obj_shape(S1, dims)
        # Eigenstates of a homogeneous retarder: +-retardance vector
        S = Stokes().general_azimuth_ellipticity(azimuth=p["azimuth"],
                                                 ellipticity=p["ellipticity"])
        u = np.array(S.parameters.components()[1:])
        s1 = np.array(S1.normalize(keep=True).parameters.components()[1:])
        s2 = np.array(S2.normalize(keep=True).parameters.components()[1:])
        assert_close(np.abs(np.sum(s1 * u, axis=0)), as_array(1.0, dims),
                     tol=1e-5)
        assert_close(np.sum(s1 * s2, axis=0), as_array(-1.0, dims), tol=1e-5)

    def test_det(self, dims):
        M, m = random_pure(dims)
        det = M.parameters.det()
        assert_param_shape(det, dims)
        exp = np.linalg.det(np.moveaxis(m.reshape(4, 4, -1), -1, 0))
        assert_close(np.reshape(det, -1), exp)

    def test_trace(self, dims):
        M, m = random_pure(dims)
        tr = M.parameters.trace()
        assert_param_shape(tr, dims)
        assert_close(tr, np.trace(m))

    def test_norm(self, dims):
        M, m = random_pure(dims)
        n = M.parameters.norm()
        assert_param_shape(n, dims)
        assert_close(n, np.sqrt(np.sum(m**2, axis=(0, 1))))

    def test_scalar_params_out_number_false(self):
        M, _ = random_pure(None)
        for fun in (M.parameters.det, M.parameters.trace, M.parameters.norm,
                    M.parameters.polarizance, M.parameters.spheric_purity):
            assert np.shape(fun(out_number=False)) == (1, )

    def test_scalar_params_shape(self):
        M, _ = random_pure((12, ))
        for fun in (M.parameters.det, M.parameters.trace, M.parameters.norm,
                    M.parameters.polarizance, M.parameters.spheric_purity,
                    M.parameters.mean_transmission,
                    M.parameters.polarimetric_purity):
            assert np.shape(fun(shape=(3, 4))) == (3, 4)
            assert np.shape(fun(shape_like=rand((4, 3)))) == (4, 3)

    def test_get_all(self, dims, request):
        M, _ = random_pure(dims)
        d = M.parameters.get_all()
        assert isinstance(d, dict)
        assert "Mean transmission" in d

    def test_verbose(self, capsys):
        M, _ = random_pure((3, ))
        M.parameters.det(verbose=True)
        M.parameters.trace(verbose=True)
        M.parameters.norm(verbose=True)
        out = capsys.readouterr().out
        assert "determinant" in out and "trace" in out and "norm" in out


################################################################################
# Checks
################################################################################


class TestChecks:

    def test_is_physical(self, dims):
        M, _ = random_diattenuator(dims)
        cond = M.checks.is_physical()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        M = Mueller().filter_amplifier(D=rand(dims, 1.5, 2))
        assert not np.any(M.checks.is_physical())

    def test_is_physical_pure(self):
        rng = np.random.default_rng(1)
        c = rng.uniform(-1, 1, 4) + 1j * rng.uniform(-1, 1, 4)
        M = Mueller().from_Jones(Jones_matrix().from_components(list(c)))
        # Passive pure element: M00 (1 + D) <= 1
        M = M / (2 * M.parameters.mean_transmission())
        assert M.checks.is_physical()

    def test_is_physical_retarder(self):
        M = Mueller().retarder_linear(ret=1, azimuth=0.3)
        assert M.checks.is_physical()

    def test_is_physical_vacuum(self):
        assert Mueller().vacuum().checks.is_physical()

    def test_is_physical_cond7_random_pure(self):
        # Pure passive elements and their incoherent sums fulfill condition 7
        rng = np.random.default_rng(3)
        N = 200
        J = rng.normal(size=(2, 2, N)) + 1j * rng.normal(size=(2, 2, N))
        for n in range(N):
            u, sv, vh = np.linalg.svd(J[:, :, n])
            J[:, :, n] = u @ np.diag(sv / sv.max() * rng.uniform(0.1, 1)) @ vh
        M = Mueller().from_Jones(Jones_matrix().from_matrix(J))
        _, partial = M.checks.is_physical(give_all=True)
        # partial[9] and partial[10] are conditions 7a and 7b
        assert np.all(partial[9]) and np.all(partial[10])
        M2 = Mueller().from_matrix((M.M[:, :, :N // 2] + M.M[:, :, N // 2:]) / 2)
        assert np.all(M2.checks.is_physical())

    def test_is_physical_cond7_unphysical(self):
        # D = 0.5 along S1, P = 0.9 along S2 and m = identity: the output of
        # (1, -1, 0, 0) is (0.5, -1, 0.9, 0), which is not physical
        M = Mueller().from_components([1, 0.5, 0, 0, 0, 1, 0, 0, 0.9, 0, 1, 0, 0, 0, 0, 1])
        _, partial = M.checks.is_physical(give_all=True)
        assert not partial[9]

    def test_is_physical_give_all(self):
        M, _ = random_diattenuator((3, ))
        cond, partial = M.checks.is_physical(give_all=True)
        assert len(partial) == 14
        M = Mueller().filter_amplifier(D=2)
        cond, partial = M.checks.is_physical(give_all=True, ignore_cond=[1])
        assert np.all(partial[2])

    def test_is_pure(self, dims):
        M, _ = random_pure(dims)
        for fun in (M.checks.is_pure, M.checks.is_non_depolarizing):
            cond = fun()
            assert_param_shape(cond, dims)
            assert np.all(cond)
        M = Mueller().depolarizer_diagonal(d=rand(dims, 0.1, 0.8))
        assert not np.any(M.checks.is_pure())

    def test_is_homogeneous(self, dims, request):
        M = Mueller().diattenuator_linear(p1=1, p2=rand(dims, 0.1, 0.5),
                                          azimuth=rand_angle(dims))
        cond = M.checks.is_homogeneous()
        assert_param_shape(cond, dims)
        assert np.all(cond)

    def test_is_homogeneous_false(self):
        M = Mueller().diattenuator_linear(p1=1, p2=0.2) * \
            Mueller().diattenuator_azimuth_ellipticity(
                p1=1, p2=0.2, azimuth=30 * degrees, ellipticity=10 * degrees)
        assert not M.checks.is_homogeneous()

    def test_is_retarder(self, dims, request):
        M, _ = random_retarder(dims)
        cond = M.checks.is_retarder()
        assert np.all(cond)
        assert_param_shape(cond, dims)

    def test_is_retarder_false(self, dims):
        M, _ = random_diattenuator(dims)
        cond, partial = M.checks.is_retarder(give_all=True)
        assert not np.any(cond)
        assert not np.any(partial[2])

    def test_is_retarder_singular(self, dims):
        # Singular matrices (perfect polarizers) must not raise LinAlgError
        M = Mueller().diattenuator_perfect(azimuth=rand_angle(dims))
        cond, partial = M.checks.is_retarder(give_all=True)
        assert_param_shape(cond, dims)
        assert not np.any(cond)
        assert not np.any(partial[4])

    def test_is_diattenuator(self, dims, request):
        M, _ = random_diattenuator(dims)
        cond = M.checks.is_diattenuator()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        M, _ = random_retarder(dims)
        assert not np.any(M.checks.is_diattenuator())

    def test_is_diattenuator_linear(self):
        M = Mueller().diattenuator_linear(p1=1, p2=0.3, azimuth=0.4)
        assert M.checks.is_diattenuator()

    def test_is_polarizer(self):
        M, _ = random_diattenuator(None)
        assert M.checks.is_polarizer()

    def test_is_polarizer_transpose(self, dims):
        # is_polarizer checks the transposed matrix
        M, _ = random_pure(dims)
        for X in (M, random_diattenuator(dims)[0]):
            c1, p1 = X.checks.is_polarizer(give_all=True)
            c2, p2 = X.transpose(keep=True).checks.is_diattenuator(give_all=True)
            assert np.array_equal(c1, c2)
            for a, b in zip(p1, p2):
                assert np.array_equal(a, b)

    def test_is_depolarizer(self, dims, request):
        M = Mueller().depolarizer_diagonal(d=rand(dims, 0.1, 0.8))
        cond = M.checks.is_depolarizer()
        assert np.all(cond)
        assert_param_shape(cond, dims)

    def test_is_depolarizer_false(self, dims):
        M, _ = random_diattenuator(dims)
        cond, partial = M.checks.is_depolarizer(give_all=True)
        assert not np.any(cond)
        assert not np.any(partial[1])

    def test_is_singular(self, dims):
        M = Mueller().diattenuator_perfect(azimuth=rand_angle(dims))
        cond = M.checks.is_singular()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        M, _ = random_retarder(dims)
        assert not np.any(M.checks.is_singular())

    def test_is_symmetric(self, dims, request):
        M, _ = random_diattenuator(dims)
        cond = M.checks.is_symmetric()
        assert_param_shape(cond, dims)
        assert np.all(cond)
        M, _ = random_retarder(dims)
        assert not np.any(M.checks.is_symmetric())

    def test_checks_0D_are_bool(self):
        M = Mueller().diattenuator_linear(p1=1, p2=0.5, azimuth=0.3)
        S = Stokes().linear_light(azimuth=0.3)
        for res in (M.checks.is_physical(), M.checks.is_non_depolarizing(),
                    M.checks.is_pure(), M.checks.is_homogeneous(),
                    M.checks.is_retarder(), M.checks.is_diattenuator(),
                    M.checks.is_depolarizer(), M.checks.is_singular(),
                    M.checks.is_symmetric(), M.checks.is_eigenstate(S)):
            assert type(res) is bool
        cond, partial = M.checks.is_retarder(give_all=True)
        assert all(type(c) is bool for c in [cond] + partial)

    def test_is_eigenstate(self, dims, request):
        M, p = random_retarder(dims)
        S = Stokes().general_azimuth_ellipticity(azimuth=p["azimuth"],
                                                 ellipticity=p["ellipticity"])
        cond = M.checks.is_eigenstate(S)
        assert_param_shape(cond, dims)
        assert np.all(cond)
        S = Stokes().general_azimuth_ellipticity(
            azimuth=p["azimuth"] + 20 * degrees, ellipticity=p["ellipticity"])
        assert not np.any(M.checks.is_eigenstate(S))

    def test_is_eigenstate_zero_component(self):
        M = Mueller().diattenuator_linear(p1=1, p2=0.3, azimuth=0)
        assert M.checks.is_eigenstate(Stokes().linear_light(azimuth=0))

    def test_is_eigenstate_Jones(self):
        M, p = random_retarder(None)
        J = Jones_vector().general_azimuth_ellipticity(
            azimuth=p["azimuth"], ellipticity=p["ellipticity"])
        assert M.checks.is_eigenstate(J)

    def test_is_eigenstate_ND(self, dims):
        # Eigenstates of linear diattenuators (some Stokes components are 0)
        az = rand_angle(dims)
        M = Mueller().diattenuator_linear(p1=1, p2=0.3, azimuth=az)
        S1 = Stokes().linear_light(azimuth=az)
        S2 = Stokes().linear_light(azimuth=az + 90 * degrees)
        S3 = Stokes().linear_light(azimuth=az + 45 * degrees)
        assert np.all(M.checks.is_eigenstate(S1))
        assert np.all(M.checks.is_eigenstate(S2))
        assert not np.any(M.checks.is_eigenstate(S3))
        assert_param_shape(M.checks.is_eigenstate(S1), dims)

    def test_is_eigenstate_single_state(self):
        # A single state tested against several matrices
        M = Mueller().diattenuator_linear(p1=1, p2=0.3, azimuth=[0, 0.5])
        cond = M.checks.is_eigenstate(Stokes().linear_light(azimuth=0))
        assert_close(cond, np.array([True, False]))
        with pytest.raises(ValueError):
            M.checks.is_eigenstate(1)

    def test_is_singular_negative_det(self):
        M = Mueller().depolarizer_diagonal(d=[0.5, 0.5, -0.5])
        assert M.parameters.det() < 0
        assert not M.checks.is_singular()
        assert Mueller().diattenuator_perfect().checks.is_singular()

    def test_get_all(self):
        M, _ = random_diattenuator(None)
        d = M.checks.get_all()
        assert isinstance(d, dict)
        assert "Physical" in d

    def test_verbose(self, capsys):
        M, _ = random_diattenuator((3, ))
        M.checks.is_symmetric(verbose=True)
        M.checks.is_singular(verbose=True)
        out = capsys.readouterr().out
        assert "symmetric" in out and "singular" in out


################################################################################
# Analysis
################################################################################


class TestAnalysis:

    def test_diattenuator(self, dims):
        M, p = random_diattenuator(dims)
        trans, ang = M.analysis.diattenuator()
        Tmax, Tmin, p1, p2 = trans
        alpha, delay, az, el = [shp(x, dims) for x in ang]
        for x in (Tmax, Tmin, p1, p2):
            assert_param_shape(x, dims)
        assert_close(Tmax, p["Tmax"])
        assert_close(Tmin, p["Tmin"])
        assert_close(p1, np.sqrt(p["Tmax"]))
        assert_close(p2, np.sqrt(p["Tmin"]))
        assert_angle_close(az, p["azimuth"])
        assert_close(el, p["ellipticity"])
        # Characteristic angles of the same state
        S1 = Stokes().general_charac_angles(alpha=alpha, delay=delay)
        S2 = Stokes().general_azimuth_ellipticity(azimuth=p["azimuth"],
                                                  ellipticity=p["ellipticity"])
        assert_close(S1.M, S2.M)

    @pytest.mark.parametrize("method", ["diattenuator", "polarizer",
                                        "retarder"])
    def test_angles_0D_are_numbers(self, method):
        M, _ = random_diattenuator(None)
        _, ang = getattr(M.analysis, method)()
        for a in ang:
            assert_param_shape(a, None)

    @pytest.mark.parametrize("method", ["diattenuator", "polarizer",
                                        "retarder"])
    def test_angles_shape(self, dims_array, method):
        M, _ = random_diattenuator(dims_array)
        _, ang = getattr(M.analysis, method)()
        for a in ang:
            assert_param_shape(a, dims_array)

    def test_diattenuator_kinds(self):
        M, p = random_diattenuator((4, ))
        trans, ang = M.analysis.diattenuator(transmissions="field",
                                             angles="azimuth")
        assert len(trans) == 2 and len(ang) == 2
        assert_close(trans[0], np.sqrt(p["Tmax"]))
        assert_angle_close(ang[0], p["azimuth"])
        trans, ang = M.analysis.diattenuator(transmissions="intensity",
                                             angles="charac")
        assert_close(trans[1], p["Tmin"])
        assert len(ang) == 2

    def test_diattenuator_charac_round_trip(self, dims):
        Tmax, Tmin = rand(dims, 0.6, 1), rand(dims, 0.05, 0.4)
        alpha, delay = rand_angle(dims, 5, 85), rand_angle(dims, 5, 355)
        M = Mueller().diattenuator_charac_angles(Tmax=Tmax, Tmin=Tmin,
                                                 alpha=alpha, delay=delay)
        _, ang = M.analysis.diattenuator(angles="charac")
        a, d = [shp(x, dims) for x in ang]
        assert_close(a, alpha)
        assert_angle_close(d, delay, period=2 * np.pi)

    def test_diattenuator_verbose(self, capsys):
        M, _ = random_diattenuator((3, ))
        M.analysis.diattenuator(verbose=True)
        assert "diattenuator" in capsys.readouterr().out

    def test_polarizer(self, dims):
        M, p = random_diattenuator(dims)
        trans, ang = M.analysis.polarizer()
        Tmax, Tmin, p1, p2 = trans
        _, _, az, el = [shp(x, dims) for x in ang]
        assert_param_shape(Tmax, dims)
        assert_close(Tmax, p["Tmax"])
        assert_close(Tmin, p["Tmin"])
        assert_angle_close(az, p["azimuth"])
        assert_close(el, p["ellipticity"])

    def test_retarder(self, dims):
        M, p = random_retarder(dims)
        R, ang = M.analysis.retarder()
        alpha, delay, az, el = [shp(x, dims) for x in ang]
        assert_param_shape(R, dims)
        assert_close(R, p["ret"])
        assert_angle_close(az, p["azimuth"])
        assert_close(el, p["ellipticity"])
        S1 = Stokes().general_charac_angles(alpha=alpha, delay=delay)
        S2 = Stokes().general_azimuth_ellipticity(azimuth=p["azimuth"],
                                                  ellipticity=p["ellipticity"])
        assert_close(S1.M, S2.M)

    def test_retarder_linear_round_trip(self, dims):
        ret, az = rand_angle(dims, 10, 170), rand_angle(dims, 5, 175)
        M = Mueller().retarder_linear(ret=ret, azimuth=az)
        R, ang = M.analysis.retarder(angles="azimuth")
        a, e = [shp(x, dims) for x in ang]
        assert_close(R, ret)
        assert_angle_close(a, az)
        assert_close(e, as_array(0.0, dims))

    def test_retarder_verbose(self, capsys):
        M, _ = random_retarder((3, ))
        M.analysis.retarder(verbose=True)
        assert "retarder" in capsys.readouterr().out

    def test_depolarizer(self, dims):
        d = [rand(dims, 0.1, 0.3), rand(dims, 0.4, 0.6), rand(dims, 0.7, 0.9)]
        M = Mueller().depolarizer_diagonal(d=d)
        trans_D, trans_P, ang_D, ang_P, depol, states = \
            M.analysis.depolarizer()
        assert len(depol) == 3 and len(states) == 3
        got = np.sort(np.array([np.reshape(x, -1) for x in depol]), axis=0)
        exp = np.array([np.reshape(as_array(x, dims), -1) for x in d])
        assert_close(np.real(got), exp)

    def test_depolarizer_index(self, dims):
        d = rand(dims, 0.1, 0.8)
        M = Mueller().depolarizer_diagonal(d=d)
        _, _, _, _, depol, states = M.analysis.depolarizer(
            depolarization="index")
        assert len(depol) == 1 and len(states) == 0
        assert_param_shape(depol[0], dims)
        assert_close(depol[0], M.parameters.depolarization_index())

    def test_depolarizer_verbose(self, capsys):
        M = Mueller().depolarizer_diagonal(d=[0.2, 0.5, 0.7])
        M.analysis.depolarizer(verbose=True)
        assert "depolarizer" in capsys.readouterr().out

    def test_filter_purify_number(self, dims):
        # Local generator: whether the bug shows depends on the order of the
        # eigenvalues returned by numpy, so the data must be fixed
        rng = np.random.default_rng(7)
        sh = () if dims is None else dims
        J = rng.uniform(-0.5, 0.5, (2, 2) + sh) + \
            1j * rng.uniform(-0.5, 0.5, (2, 2) + sh)
        m = obj_matrix(Mueller().from_Jones(Jones_matrix().from_matrix(J)))
        M = Mueller().from_matrix(m + rng.uniform(-1e-3, 1e-3, m.shape))
        M.analysis.filter_purify_number(Neig=3)
        assert_obj_shape(M, dims)
        assert np.all(M.checks.is_pure())
        assert_close(obj_matrix(M), m, tol=5e-3)

    def test_filter_purify_number_keep(self):
        M, m = random_pure((3, ))
        M2 = M.analysis.filter_purify_number(Neig=3, keep=True)
        assert M2 is not M
        assert_close(M.M, m)
        assert_obj_shape(M2, (3, ))

    @pytest.mark.parametrize("Neig", [1, 2, 3])
    def test_filter_purify_number_eigenvalues(self, dims, Neig):
        # Sum of 4 pure matrices with different weights: the Neig smallest
        # eigenvalues of the covariance matrix are removed
        M = random_pure(dims)[0] + 0.5 * random_pure(dims)[0] + \
            0.2 * random_pure(dims)[0] + 0.05 * random_pure(dims)[0]
        M.remove_global_phase()
        H = M.covariance_matrix(keep=True)
        val0 = np.sort(np.linalg.eigvalsh(np.moveaxis(H.M, -1, 0)), axis=1)
        M.set_global_phase(0.2)
        M.analysis.filter_purify_number(Neig=Neig)
        assert_obj_shape(M, dims)
        val = np.sort(np.linalg.eigvalsh(np.moveaxis(
            M.covariance_matrix(keep=True).M, -1, 0)), axis=1)
        assert_close(val[:, :Neig], np.zeros_like(val[:, :Neig]))
        assert_close(val[:, Neig:], val0[:, Neig:])
        assert_close(np.ravel(M.parameters.global_phase()), 0.2 * np.ones(M.size))

    def test_filter_purify_number_vs_purify(self, dims):
        M = random_depolarizer(dims)[0]
        M2 = M.analysis.filter_purify_number(Neig=3, keep=True)
        M3 = M.purify(keep=True)
        m2, m3 = obj_matrix(M2), obj_matrix(M3)
        # Same matrix up to the normalization (purify keeps M00)
        assert_close(m2 * m3[0, 0] / m2[0, 0], m3)

    def test_filter_purify_threshold(self, dims):
        M, m = random_pure(dims)
        noise = rand((4, 4) + (() if dims is None else dims), -1e-3, 1e-3)
        M2 = Mueller().from_matrix(m + noise)
        M2.analysis.filter_purify_threshold(threshold=0.01)
        assert_obj_shape(M2, dims)
        assert np.all(M2.checks.is_pure())
        assert_close(obj_matrix(M2), m, tol=5e-3)

    def test_filter_physical_conditions_retarder(self):
        M = Mueller().retarder_linear(ret=1, azimuth=0.3)
        m = M.M.copy()
        M.analysis.filter_physical_conditions()
        assert_close(M.M, m)

    def test_filter_physical_conditions_physical(self, dims):
        M, _ = random_diattenuator(dims)
        m = obj_matrix(M).copy()
        M.analysis.filter_physical_conditions()
        assert_obj_shape(M, dims)
        assert_close(obj_matrix(M), m)

    def test_filter_physical_conditions_amplifier(self, dims):
        M = Mueller().filter_amplifier(D=rand(dims, 1.5, 2))
        M2 = M.analysis.filter_physical_conditions(keep=True)
        assert_obj_shape(M2, dims)
        assert np.all(M2.parameters.mean_transmission() <= 1 + 1e-6)

    @pytest.mark.parametrize("sigma", [0.01, 0.1, 1])
    def test_filter_physical_conditions_noise(self, sigma):
        rng = np.random.default_rng(11)
        M0, _ = random_diattenuator((200, ))
        R, _ = random_retarder((200, ))
        M0 = (M0 * R) * 0.5
        m = M0.M + rng.normal(0, sigma, M0.M.shape)
        M = Mueller().from_matrix(m)
        M2 = M.analysis.filter_physical_conditions(keep=True)
        assert_close(M.M, m)
        assert np.all(M2.checks.is_physical(tol=1e-10))
        # A single pass is enough
        M3 = M2.analysis.filter_physical_conditions(keep=True)
        assert_close(M3.M, M2.M)

    def test_filter_physical_conditions_shape(self, dims):
        M, _ = random_diattenuator(dims)
        m = obj_matrix(M) * 1.5
        M = Mueller().from_matrix(m)
        M.analysis.filter_physical_conditions()
        assert_obj_shape(M, dims)
        assert np.all(M.checks.is_physical())

    def test_filter_physical_conditions_ignore_passivity(self):
        M = Mueller().filter_amplifier(D=np.array([1.5, 2, 3]))
        m = M.M.copy()
        M2 = M.analysis.filter_physical_conditions(keep=True, ignore_passivity=True)
        assert_close(M2.M, m)
        assert np.all(M.checks.is_physical(ignore_passivity=True))
        assert not np.any(M.checks.is_physical())
        # Compatibility: ignore_cond with conditions 2, 5 and 8
        M3 = M.analysis.filter_physical_conditions(keep=True, ignore_cond=[1, 4, 7])
        assert_close(M3.M, m)

    def test_filter_physical_conditions_complex(self):
        M, _ = random_diattenuator((5, ))
        m = M.M + 0.01j
        M2 = Mueller().from_matrix(m).analysis.filter_physical_conditions()
        assert np.all(np.isreal(M2.M))
        assert np.all(M2.checks.is_physical())

    def test_decompose_pure(self, dims, request):
        Md0, pd = random_diattenuator(dims)
        Mr0, pr = random_retarder(dims)
        M = Mr0 * Md0
        Mr, Md = M.analysis.decompose_pure(decomposition="RD")
        assert_obj_shape(Mr, dims)
        assert_obj_shape(Md, dims)
        assert_close(obj_matrix(Mr * Md), obj_matrix(M), tol=1e-5)
        assert_close(obj_matrix(Md), obj_matrix(Md0), tol=1e-5)
        assert_close(obj_matrix(Mr), obj_matrix(Mr0), tol=1e-5)

    def test_decompose_pure_DR(self, dims, request):
        Md0, _ = random_diattenuator(dims)
        Mr0, _ = random_retarder(dims)
        M = Md0 * Mr0
        Mr, Md = M.analysis.decompose_pure(decomposition="DR")
        assert_close(obj_matrix(Md * Mr), obj_matrix(M), tol=1e-5)
        assert_close(obj_matrix(Md), obj_matrix(Md0), tol=1e-5)
        assert_close(obj_matrix(Mr), obj_matrix(Mr0), tol=1e-5)

    def test_decompose_pure_give_all(self):
        Md0, pd = random_diattenuator(None)
        Mr0, pr = random_retarder(None)
        M = Mr0 * Md0
        Mr, Md, param = M.analysis.decompose_pure(decomposition="RD",
                                                  give_all=True)
        assert_close(param["Tmax"], pd["Tmax"], tol=1e-5)
        assert_close(param["R"], pr["ret"], tol=1e-5)
        assert param["Error"] < 1e-5

    def test_decompose_pure_error_out_number(self):
        M, _ = random_pure(None)
        _, _, param = M.analysis.decompose_pure(give_all=True)
        assert np.ndim(param["Error"]) == 0
        _, _, param = M.analysis.decompose_pure(give_all=True,
                                                out_number=False)
        assert np.shape(param["Error"]) == (1, )
        M, _ = random_pure((5, ))
        _, _, param = M.analysis.decompose_pure(give_all=True,
                                                out_number=False)
        assert np.shape(param["Error"]) == (5, )

    def test_decompose_pure_verbose(self, capsys):
        M, _ = random_pure((3, ))
        M.analysis.decompose_pure(verbose=True)
        assert "decomposition" in capsys.readouterr().out

    def test_decompose_polar(self, dims):
        Mdep = Mueller().depolarizer_diagonal(d=[rand(dims, 0.3, 0.9)
                                                 for _ in range(3)])
        Md0, _ = random_diattenuator(dims)
        Mr0, _ = random_retarder(dims)
        M = Mdep * Mr0 * Md0
        Mr, Md, Mp = M.analysis.decompose_polar()
        for X in (Mr, Md, Mp):
            assert_obj_shape(X, dims)
        assert_close(obj_matrix(Mp * Mr * Md), obj_matrix(M), tol=1e-5)
        assert_close(obj_matrix(Md), obj_matrix(Md0), tol=1e-5)

    @pytest.mark.parametrize("decomposition", ["PRD", "PDR", "RPD", "DRP",
                                               "RDP", "DPR"])
    def test_decompose_polar_orders(self, decomposition):
        Mdep = Mueller().depolarizer_diagonal(d=[0.4, 0.6, 0.8])
        Md0, _ = random_diattenuator((3, ))
        Mr0, _ = random_retarder((3, ))
        M = Mdep * Mr0 * Md0
        Mr, Md, Mp = M.analysis.decompose_polar(decomposition=decomposition)
        elems = {"P": Mp, "R": Mr, "D": Md}
        rec = elems[decomposition[0]] * elems[decomposition[1]] * \
            elems[decomposition[2]]
        assert_close(rec.M, M.M, tol=1e-5)
        assert np.all(Mr.parameters.polarimetric_purity() > 1 - 1e-5)

    def test_decompose_polar_isotropic_depolarizer(self, dims):
        # Degenerate eigenvalues of the depolarizer (m = d * I)
        Mdep = Mueller().depolarizer_diagonal(d=rand(dims, 0.3, 0.9))
        Md0, _ = random_diattenuator(dims)
        Mr0, _ = random_retarder(dims)
        for M in (Mdep * Mr0 * Md0, Md0 * Mr0 * Mdep):
            Mr, Md, Mp = M.analysis.decompose_polar()
            assert_close(obj_matrix(Mp * Mr * Md), obj_matrix(M), tol=1e-5)
            assert np.all(Mr.checks.is_retarder())

    def test_decompose_polar_sum_of_pure(self, dims):
        # General depolarizer with unknown global phase
        M, _ = random_depolarizer(dims)
        Mr, Md, Mp = M.analysis.decompose_polar()
        assert_close(obj_matrix(Mp * Mr * Md), obj_matrix(M), tol=1e-5)
        assert np.all(Mr.checks.is_retarder())

    def test_decompose_polar_wrong(self):
        M, _ = random_pure(None)
        with pytest.raises(ValueError):
            M.analysis.decompose_polar(decomposition="XYZ")

    def test_decompose_polar_give_all(self):
        Mdep = Mueller().depolarizer_diagonal(d=[0.4, 0.6, 0.8])
        Md0, pd = random_diattenuator(None)
        Mr0, pr = random_retarder(None)
        M = Mdep * Mr0 * Md0
        Mr, Md, Mp, param = M.analysis.decompose_polar(give_all=True)
        assert_close(param["Tmax"], pd["Tmax"], tol=1e-5)
        assert param["Error"] < 1e-5

    def test_decompose_polar_verbose(self, capsys):
        Mdep = Mueller().depolarizer_diagonal(d=[0.4, 0.6, 0.8])
        Md0, _ = random_diattenuator(None)
        M = Mdep * Md0
        M.analysis.decompose_polar(verbose=True)
        assert "Polar decomposition" in capsys.readouterr().out


################################################################################
# Drawing
################################################################################


class TestDrawing:

    @pytest.mark.parametrize("shape", [(5, ), (3, 4)])
    def test_draw(self, shape):
        M, _ = random_pure(shape)
        M.draw(verbose=False)

    def test_draw_parameter(self):
        M, _ = random_pure((5, ))
        M.parameters.mean_transmission(draw=True)
