# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests for the Py_pol base class (py_pol.py_pol).

The methods of Py_pol are inherited by Jones_vector, Jones_matrix, Stokes and
Mueller, so every test is run for the four classes.
"""

import numpy as np
import pytest

from py_pol.jones_matrix import Jones_matrix
from py_pol.jones_vector import Jones_vector
from py_pol.mueller import Mueller
from py_pol.stokes import Stokes

from conftest import (assert_close, assert_obj_shape, is_nd, obj_matrix,
                      rand, size_of, xfail_if)

CLASSES = {
    "Jones_vector": (Jones_vector, (2, )),
    "Jones_matrix": (Jones_matrix, (2, 2)),
    "Stokes": (Stokes, (4, )),
    "Mueller": (Mueller, (4, 4)),
}


@pytest.fixture(params=list(CLASSES.keys()))
def cls(request):
    """Tuple (class, element shape) of each py_pol main class."""
    return CLASSES[request.param]


def random_obj(cls, shape, name="obj"):
    """Random object of class cls[0] with the given shape (None -> 0D)."""
    Class, elem = cls
    full = elem if shape is None else elem + tuple(shape)
    M = rand(full)
    if Class in (Jones_vector, Jones_matrix):
        M = M + 1j * rand(full)
    return Class(name).from_matrix(M), M




def is_matrix(cls):
    """True for Jones_matrix and Mueller."""
    return len(cls[1]) == 2


################################################################################
# Properties
################################################################################


class TestProperties:

    def test_init(self, cls):
        Class, elem = cls
        obj = Class("name")
        assert obj.name == "name"
        assert obj.type == Class.__name__
        assert obj.size == 1
        assert obj.ndim == 0
        assert obj.M.shape == elem + (1, )

    def test_from_matrix_shape(self, cls, dims):
        obj, M = random_obj(cls, dims)
        assert_obj_shape(obj, dims)
        if dims is None:
            assert_close(obj.M[..., 0], M)
        else:
            assert_close(obj_matrix(obj), M)

    def test_M_setter_wrong(self, cls):
        Class, elem = cls
        obj = Class()
        with pytest.raises(ValueError):
            obj.M = np.zeros((3, 3, 3, 3))
        with pytest.raises(ValueError):
            obj.M = np.zeros((3, ) * len(elem) + (5, ))

    def test_M_setter_changes_size(self, cls):
        Class, elem = cls
        obj = Class()
        obj.M = np.zeros(elem + (7, ))
        assert obj.size == 7
        assert list(obj.shape) == [7]

    def test_name(self, cls):
        obj, _ = random_obj(cls, None)
        obj.name = 5
        assert obj.name == "5"

    def test_len(self, cls, dims):
        obj, _ = random_obj(cls, dims)
        assert len(obj) == size_of(dims)


################################################################################
# Manipulation
################################################################################


class TestManipulation:

    def test_copy(self, cls, dims):
        obj, _ = random_obj(cls, dims)
        obj2 = obj.copy()
        assert obj2 is not obj
        assert_obj_shape(obj2, dims)
        assert_close(obj2.M, obj.M)
        obj2.M[...] = 0
        assert not np.allclose(obj.M, 0)

    def test_copy_N(self, cls):
        obj, _ = random_obj(cls, (3, ))
        objs = obj.copy(N=4)
        assert len(objs) == 4
        for o in objs:
            assert_close(o.M, obj.M)

    def test_reshape(self, cls):
        obj, _ = random_obj(cls, (12, ))
        obj.reshape((3, 4))
        assert_obj_shape(obj, (3, 4))
        obj.reshape([2, 3, 2])
        assert_obj_shape(obj, (2, 3, 2))

    def test_reshape_wrong(self, cls):
        obj, _ = random_obj(cls, (12, ))
        with pytest.raises(ValueError):
            obj.reshape((5, ))

    def test_shape_like(self, cls):
        obj, _ = random_obj(cls, (12, ))
        other, _ = random_obj(cls, (3, 4))
        obj.shape_like(other)
        assert_obj_shape(obj, (3, 4))

    def test_shape_like_wrong(self, cls):
        obj, _ = random_obj(cls, (12, ))
        other, _ = random_obj(cls, (5, ))
        with pytest.raises(ValueError):
            obj.shape_like(other)

    def test_flatten(self, cls, dims_array):
        obj, _ = random_obj(cls, dims_array)
        obj2 = obj.flatten(keep=True)
        assert_obj_shape(obj2, (size_of(dims_array), ))
        assert_obj_shape(obj, dims_array)
        obj.flatten()
        assert_obj_shape(obj, (size_of(dims_array), ))

    def test_get_list(self, cls, dims):
        obj, _ = random_obj(cls, dims)
        elem = cls[1]
        lst = obj.get_list(out_number=False)
        assert isinstance(lst, list)
        assert len(lst) == size_of(dims)
        for ind, a in enumerate(lst):
            assert_close(np.reshape(a, elem), obj.M[..., ind])

    def test_get_list_shape_vectors(self, cls):
        obj, _ = random_obj(cls, (3, ))
        elem = cls[1]
        lst = obj.get_list(shape_vectors=True)
        expected = elem + (1, ) if len(elem) == 1 else elem
        assert lst[0].shape == expected
        lst = obj.get_list(shape_vectors=False)
        assert lst[0].shape == elem

    def test_get_list_0D(self, cls):
        obj, _ = random_obj(cls, None)
        a = obj.get_list(out_number=True)
        assert isinstance(a, np.ndarray)

    def test_from_list_arrays(self, cls, request):
        Class, elem = cls
        arrays = [rand(elem) for _ in range(5)]
        obj = Class().from_list(arrays)
        assert_obj_shape(obj, (5, ))
        for ind, a in enumerate(arrays):
            assert_close(obj.M[..., ind], a)

    def test_from_list_shape(self, cls, request):
        Class, elem = cls
        arrays = [rand(elem) for _ in range(6)]
        obj = Class().from_list(arrays, shape=(2, 3))
        assert_obj_shape(obj, (2, 3))

    def test_from_list_objects(self, cls, request):
        Class, _ = cls
        objs = [random_obj(cls, None)[0] for _ in range(3)]
        obj = Class().from_list(objs)
        assert_obj_shape(obj, (3, ))
        for ind, o in enumerate(objs):
            assert_close(obj.M[..., ind], o.M[..., 0])

    def test_from_list_does_not_modify_objects(self, cls):
        Class, elem = cls
        obj, _ = random_obj(cls, None)
        M = obj.M.copy()
        a = rand(elem)
        new = Class().from_list([obj, a, obj])
        assert_close(obj.M, M)
        assert_obj_shape(new, (3, ))
        assert_close(new.M[..., 1], a)
        assert_close(new.M[..., 2], M[..., 0])

    def test_from_list_wrong_type(self, cls):
        Class, _ = cls
        other = Jones_vector() if Class is not Jones_vector else Stokes()
        with pytest.raises(ValueError):
            Class().from_list([other])

    def test_get_list_from_list_roundtrip(self, cls, dims, request):
        obj, _ = random_obj(cls, dims)
        Class, _ = cls
        obj2 = Class().from_list(obj.get_list(out_number=False))
        assert_close(obj2.M, obj.M)

    def test_concatenate(self, cls, dims):
        obj1, _ = random_obj(cls, dims)
        obj2, _ = random_obj(cls, (3, ))
        obj3, _ = random_obj(cls, None)
        N = size_of(dims) + 3 + 1
        new = obj1.concatenate([obj2, obj3], keep=True)
        assert_obj_shape(new, (N, ))
        assert_close(new.M,
                     np.concatenate((obj1.M, obj2.M, obj3.M), axis=-1))
        assert obj1.size == size_of(dims)

    def test_concatenate_shape(self, cls):
        obj1, _ = random_obj(cls, (6, ))
        obj2, _ = random_obj(cls, (6, ))
        new = obj1.concatenate([obj2], shape=(3, 4))
        assert_obj_shape(new, (3, 4))

    def test_concatenate_wrong_type(self, cls):
        Class, _ = cls
        obj, _ = random_obj(cls, (3, ))
        other = Jones_vector() if Class is not Jones_vector else Stokes()
        with pytest.raises(ValueError):
            obj.concatenate([other])

    def test_flip_1D(self, cls, dims, request):
        # flip without axis uses from_list
        obj, _ = random_obj(cls, dims)
        M = obj.M.copy()
        obj2 = obj.flip(keep=True)
        assert_obj_shape(obj2, dims)
        assert_close(obj2.M, M[..., ::-1])
        assert_close(obj.M, M)

    def test_flip_1D_no_keep(self, cls, dims):
        # The shape is kept also when the object is modified in place
        obj, _ = random_obj(cls, dims)
        M = obj.M.copy()
        obj.flip()
        assert_obj_shape(obj, dims)
        assert_close(obj.M, M[..., ::-1])

    def test_flip_axis(self, cls, request):
        obj, M = random_obj(cls, (3, 4))
        nelem = len(cls[1])
        obj.flip(axis=1)
        assert_obj_shape(obj, (3, 4))
        assert_close(obj_matrix(obj), np.flip(M, axis=nelem + 1))

    def test_stretch(self, cls, request):
        obj, M = random_obj(cls, None)
        obj.stretch(length=6)
        assert_obj_shape(obj, (6, ))
        for ind in range(6):
            assert_close(obj.M[..., ind], M)

    def test_stretch_keep(self, cls, request):
        obj, _ = random_obj(cls, None)
        obj2 = obj.stretch(length=4, keep=True)
        assert obj.size == 1
        assert obj2.size == 4

    def test_components_is_tuple(self, cls):
        obj, _ = random_obj(cls, (3, ))
        assert isinstance(obj.parameters.components(), tuple)

    def test_stretch_not_0D(self, cls):
        obj, _ = random_obj(cls, (3, ))
        M = obj.M.copy()
        obj.stretch(length=6)
        assert_close(obj.M, M)

    def test_iter(self, cls, dims_array):
        obj, M = random_obj(cls, dims_array)
        elems = list(obj)
        assert len(elems) == dims_array[0]
        nelem = len(cls[1])
        for ind, e in enumerate(elems):
            expected = np.take(M, ind, axis=nelem)
            assert e.size == size_of(dims_array[1:])
            assert_close(e.M, expected.reshape(cls[1] + (-1, )))

    def test_clear(self, cls):
        obj, _ = random_obj(cls, (3, ), name="abc")
        obj.clear()
        assert obj.name == "abc"
        assert obj.size == 1
        assert_close(obj.M, np.zeros(obj.M.shape))

    def test_draw(self, cls):
        obj, _ = random_obj(cls, (5, ))
        obj.draw(verbose=False)


################################################################################
# change_name argument (not the module global change_names)
################################################################################


@pytest.mark.parametrize("make, method", [
    (lambda: Jones_vector("A").linear_light(azimuth=[0, 1]), "sum"),
    (lambda: Jones_matrix("A").retarder_linear(R=[0, 1]), "sum"),
    (lambda: Jones_matrix("A").retarder_linear(R=[0, 1]), "prod"),
    (lambda: Stokes("A").linear_light(azimuth=[0, 1]), "sum"),
    (lambda: Mueller("A").retarder_linear(R=[0, 1]), "sum"),
    (lambda: Mueller("A").retarder_linear(R=[0, 1]), "prod"),
])
def test_change_name_argument_sum_prod(make, method):
    obj = getattr(make(), method)(keep=True, change_name=False)
    assert obj.name == "A"
    obj = getattr(make(), method)(keep=True, change_name=True)
    assert obj.name != "A" and obj.name.endswith("A")


def test_change_name_argument_stokes():
    S = Stokes("A").linear_light(intensity=2)
    assert S.normalize(keep=True, change_name=False).name == "A"
    assert S.normalize(keep=True, change_name=True).name == "A normalized"
    assert S.set_depolarization(0.5, keep=True, change_name=False).name == "A"
    assert S.add_depolarization(0.5, keep=True, change_name=False).name == "A"
    assert S.add_depolarization(0.5, keep=True,
                                change_name=True).name == "A depolarized"
