# !/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Common helpers and fixtures for the py_pol test suite.

Conventions used by all test files:

* Every creation / manipulation / parameter method is tested with inputs of
  several dimensionalities. The ``dims`` fixture yields one of the shapes in
  ``SHAPES``: ``None`` (0D, plain numbers), ``(5,)`` (1D), ``(3, 4)`` (2D) and
  ``(2, 3, 2)`` (3D, a generic N-D case).
* When some arguments are arrays, the rest must be numbers or arrays of the
  same shape. Tests cover both situations ("full": all arrays, "mixed": one
  array and the rest numbers) and check that incompatible sizes raise
  ``ValueError``.
* Expected values are computed independently with numpy formulas, never with
  py_pol itself, except in round-trip tests (create from parameters, then
  measure the same parameters).
* Tests that fail because of a known bug in py_pol are marked with
  ``@pytest.mark.xfail(strict=True, reason="BUG: ...")``. When the bug is
  fixed, the test will XPASS and pytest will report it as a failure, as a
  reminder to remove the marker.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from py_pol import degrees

# Tolerance for numerical comparisons
TOL = 1e-6

# Shapes used to test the dimensionality of the methods
SHAPES = {
    "0D": None,
    "1D": (5, ),
    "2D": (3, 4),
    "3D": (2, 3, 2),
}

# Bad shape: number of elements incompatible with every shape above
BAD_SHAPE = (7, )

RNG = np.random.default_rng(20261214)


@pytest.fixture(params=list(SHAPES.keys()))
def dims(request):
    """Shape of the arguments: None (0D), (5,), (3, 4) or (2, 3, 2)."""
    return SHAPES[request.param]


@pytest.fixture(params=[k for k in SHAPES.keys() if k != "0D"])
def dims_array(request):
    """Same as dims, but excluding the 0D case."""
    return SHAPES[request.param]


@pytest.fixture(autouse=True)
def close_figures():
    """Close all matplotlib figures after each test."""
    yield
    import matplotlib.pyplot as plt
    plt.close("all")


def xfail_if(request, condition, reason):
    """Mark the running test as a strict expected failure if condition holds.

    Used for bugs that only appear for some dimensionalities (e.g. only for
    N-D inputs), so the remaining cases keep being tested normally.
    """
    if condition:
        request.applymarker(pytest.mark.xfail(strict=True, reason=reason))


def is_nd(shape):
    """True if the shape has 2 or more dimensions."""
    return shape is not None and len(shape) > 1


################################################################################
# Random values
################################################################################


def rand(shape, low=0.0, high=1.0):
    """Random float (shape None) or array of the given shape in [low, high)."""
    if shape is None:
        return float(RNG.uniform(low, high))
    return RNG.uniform(low, high, size=shape)


def rand_angle(shape, low=0.0, high=180.0):
    """Random angle in radians, between low and high degrees."""
    return rand(shape, low * degrees, high * degrees)


def as_array(x, shape):
    """Broadcast a number or array to the given shape (None -> 0D)."""
    if shape is None:
        return np.asarray(x)
    return np.broadcast_to(np.asarray(x), shape)


def size_of(shape):
    """Number of elements of a shape (None -> 1)."""
    return 1 if shape is None else int(np.prod(shape))


################################################################################
# Assertions
################################################################################


def assert_close(proposal, solution, tol=TOL):
    """Element-wise comparison of two arrays (or numbers) of the same shape."""
    proposal = np.asarray(proposal)
    solution = np.asarray(solution)
    assert proposal.shape == solution.shape, \
        "Shape {} != expected {}".format(proposal.shape, solution.shape)
    np.testing.assert_allclose(proposal, solution, atol=tol, rtol=0)


def assert_angle_close(proposal, solution, period=np.pi, tol=TOL):
    """Compare angles modulo period."""
    proposal = np.asarray(proposal, dtype=float)
    solution = np.asarray(solution, dtype=float)
    assert proposal.shape == solution.shape, \
        "Shape {} != expected {}".format(proposal.shape, solution.shape)
    diff = np.mod(proposal - solution + period / 2, period) - period / 2
    np.testing.assert_allclose(diff, 0, atol=tol)


def assert_param_shape(value, shape):
    """Check the shape of a parameter returned with default out_number=True.

    0D objects must return a number; N-D objects an array of that shape.
    """
    if shape is None:
        assert np.ndim(value) == 0, \
            "Expected a number, got shape {}".format(np.shape(value))
    else:
        assert np.shape(value) == tuple(shape), \
            "Shape {} != expected {}".format(np.shape(value), shape)


def assert_obj_shape(obj, shape):
    """Check size, ndim and shape of a py_pol object."""
    if shape is None:
        assert obj.size == 1, "size {} != 1".format(obj.size)
        assert obj.ndim == 0, "ndim {} != 0".format(obj.ndim)
    else:
        assert obj.size == size_of(shape), \
            "size {} != {}".format(obj.size, size_of(shape))
        assert tuple(obj.shape) == tuple(shape), \
            "shape {} != {}".format(obj.shape, shape)
        assert obj.ndim == len(shape), \
            "ndim {} != {}".format(obj.ndim, len(shape))


def obj_matrix(obj):
    """Return obj.M reshaped as (*element_shape, *obj.shape) or element_shape for 0D."""
    elem = list(obj.M.shape[:-1])
    if obj.size == 1:
        return obj.M.reshape(elem)
    return obj.M.reshape(elem + list(obj.shape))
