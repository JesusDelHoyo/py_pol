========================
Python polarization
========================


.. image:: https://img.shields.io/pypi/dm/py_pol
        :target: https://pypi.org/project/py_pol/

.. image:: https://img.shields.io/pypi/v/py_pol.svg
        :target: https://pypi.org/project/py-pol/


.. image:: https://readthedocs.org/projects/py-pol/badge/?version=latest
        :target: https://py-pol.readthedocs.io/en/master/
        :alt: Documentation Status



* Free software: MIT license
* Documentation: https://py-pol.readthedocs.io/en/master/
* Source code moved to GitHub: https://github.com/JesusDelHoyo/py_pol

.. image:: https://raw.githubusercontent.com/JesusDelHoyo/py_pol/main/images/logo.png
   :width: 75
   :align: right



Features
--------
py_pol is a Python library for Jones and Stokes-Mueller polarization optics. It has 4 main modules:

* jones_vector - Light polarization states in Jones formalism (2x1 vectors).
* jones_matrix - Optical elements polarization properties in Jones formalism (2x2 matrices).
* stokes - Light polarization states in Mueller-Stokes formalism (4x1 vectors).
* mueller - Optical elements polarization properties in Mueller-Stokes formalism (4x4 matrices).

Each one has its own class, with multiple methods for generation, operation, parameter extraction and checks. A single object can store any number of vectors or matrices, so calculations over many states or elements are done at once. The drawings module represents polarization states as polarization ellipses or on the Poincaré sphere.

Installation
------------

.. code-block:: console

    pip install py-pol

See the `installation guide <https://py-pol.readthedocs.io/en/master/installation.html>`_ for other options.

Quick start
-----------

All the examples below can be copied and run as they are. The outputs shown were obtained with py_pol 2.0.1.

Jones formalism
===============

Create a Jones vector (light) and two Jones matrices (optical elements), and make the light go through them. Optical elements act from right to left, as in the matrix product:

.. code-block:: python

    from py_pol.jones_vector import Jones_vector
    from py_pol.jones_matrix import Jones_matrix
    from py_pol.utils import degrees

    j0 = Jones_vector("j0")
    j0.linear_light(azimuth=45*degrees)

    J0 = Jones_matrix("J0")
    J0.diattenuator_linear(p1=0.75, p2=0.25, azimuth=45*degrees)

    J1 = Jones_matrix("J1")
    J1.quarter_waveplate(azimuth=0*degrees)

    j1 = J1 * J0 * j0
    print(j1)

.. code-block:: text

    J1 * J0 @ 45.00 deg * j0 =
    [+0.530 + +0.000j ]
    [+0.000 + -0.530j ]

Each object has a ``parameters`` attribute with methods to extract its properties. With ``verbose=True`` the result is also printed:

.. code-block:: python

    I = j1.parameters.intensity(verbose=True)
    az, el = j1.parameters.azimuth_ellipticity(verbose=True)

.. code-block:: text

    The intensity of J1 * J0 @ 45.00 deg * j0 is (a.u.):
    0.5625

    The azimuth and ellipticity angles of J1 * J0 @ 45.00 deg * j0 are (deg.):
      Azimuth (deg.)
    135.0
      Ellipticity angle (deg.)
    -45.0

The same works for Jones matrices:

.. code-block:: python

    print(J0)
    D = J0.parameters.diattenuation(verbose=True)
    R = J1.parameters.retardance(verbose=True)

.. code-block:: text

    J0 @ 45.00 deg =
    [+0.500 +0.250 ]
    [+0.250 +0.500 ]

    The diattenuation of J0 @ 45.00 deg is:
    0.8

    The retardance of J1 is (deg.):
    90.0

Stokes-Mueller formalism
========================

Stokes vectors and Mueller matrices are used in the same way:

.. code-block:: python

    from py_pol.stokes import Stokes
    from py_pol.mueller import Mueller
    from py_pol.utils import degrees

    s0 = Stokes("s0")
    s0.linear_light(azimuth=45*degrees)

    M1 = Mueller("M1")
    M1.diattenuator_linear(p1=1, p2=0, azimuth=0*degrees)

    s1 = M1 * s0
    print(s1)
    I = s1.parameters.intensity(verbose=True)
    P = s1.parameters.degree_polarization(verbose=True)

.. code-block:: text

    M1 * s0 =
    [+0.500 ]
    [+0.500 ]
    [+0.000 ]
    [+0.000 ]

    The intensity of M1 * s0 is (a.u.):
    0.5

    The degree of polarization of M1 * s0 is:
    1.0

Extracting information from a Mueller matrix:

.. code-block:: python

    M2 = Mueller("M2")
    M2.diattenuator_retarder_linear(p1=1, p2=0.5, R=90*degrees, azimuth=0)
    print(M2)
    R = M2.parameters.retardance(verbose=True)
    D = M2.parameters.diattenuation(verbose=True)

.. code-block:: text

    M2 =
    [+0.625 +0.375 +0.000 +0.000 ]
    [+0.375 +0.625 +0.000 +0.000 ]
    [+0.000 +0.000 +0.000 +0.500 ]
    [+0.000 +0.000 -0.500 +0.000 ]

    The retardance of M2 is (deg):
    90.0

    The diattenuation of M2 is:
    0.6

``M2.parameters.get_all()`` calculates all the parameters at once and returns them in a dictionary.

The ``checks`` attribute classifies the object:

.. code-block:: python

    M3 = Mueller("M3")
    M3.diattenuator_linear(p1=1, p2=0.2, azimuth=0*degrees)
    print(M3.checks.is_physical(), M3.checks.is_homogeneous(), M3.checks.is_retarder())

.. code-block:: text

    True True False

Many objects at once
====================

All the creation methods accept arrays, so a single py_pol object can store many vectors or matrices. Operations and parameters are then calculated for all of them at once:

.. code-block:: python

    import numpy as np

    j = Jones_vector("j")
    j.linear_light(azimuth=np.linspace(0, 135*degrees, 4))
    print(j)
    az = j.parameters.azimuth(verbose=True)

.. code-block:: text

    j =
    [+1.000 ]   [+0.707 ]   [+0.000 ]   [-0.707 ]
    [+0.000 ]   [+0.707 ]   [+1.000 ]   [+0.707 ]

    The azimuth of j is (deg.):
    [  0.  45.  90. 135.]
    The mean value is 67.5 +- 50.31152949374527

The `tutorials <https://py-pol.readthedocs.io/en/master/tutorials.html>`_ explain every class in detail, and the `examples <https://py-pol.readthedocs.io/en/master/examples.html>`_ show complete calculations.

Drawings
--------

py_pol can also draw polarization states.

Polarization ellipse of Jones vectors:

.. image:: https://raw.githubusercontent.com/JesusDelHoyo/py_pol/main/images/ellipse_Jones_1.png
   :width: 600

.. image:: https://raw.githubusercontent.com/JesusDelHoyo/py_pol/main/images/ellipse_Jones_3.png
   :width: 600

Polarization ellipse of Stokes vectors, with a random distribution that represents the unpolarized part of the light:

.. image:: https://raw.githubusercontent.com/JesusDelHoyo/py_pol/main/images/ellipse_Stokes_1.png
   :width: 600

.. image:: https://raw.githubusercontent.com/JesusDelHoyo/py_pol/main/images/ellipse_Stokes_2.png
   :width: 600

Stokes vectors on the Poincaré sphere:

.. image:: https://raw.githubusercontent.com/JesusDelHoyo/py_pol/main/images/poincare2.png
   :width: 600

.. image:: https://raw.githubusercontent.com/JesusDelHoyo/py_pol/main/images/poincare3.png
   :width: 600

.. image:: https://raw.githubusercontent.com/JesusDelHoyo/py_pol/main/images/poincare4.png
   :width: 600


Conventions
-----------
In this module we assume the light is propagated along the z direction. Then, the electric field is defined as:

.. math::

 \overrightarrow{E}(x,y,z)=\left[\begin{array}{c}
 E_{x}(x,y)\\
 E_{y}(x,y)\\
 0
 \end{array}\right]e^{i(kz-\omega t)},

where :math:`E_x` and :math:`E_y` are the two components of the Jones vector. Also, we define the x component as the origin of global phase, so it is 0 when :math:`E_x` is real and positive. In the extraordinary case when :math:`E_x = 0`, the global phase is extracted from the y component. Then, the most general unitary Jones vector can be described as:

.. math::

 E=E_{0}e^{i\Phi}\left[\begin{array}{c}
 \cos(\alpha)\\
 \sin(\alpha)e^{i\delta}
 \end{array}\right]

where :math:`E_0` is the electric field amplitude, :math:`\Phi` is the global phase, and :math:`\alpha` and :math:`\delta` are the characteristic angles of the light state.

This phase convention also affects the description of retarders. For example, a linear retarder with an azimuth of 0º for its fast eigenstate will have the following Jones matrix:

.. math::

 J_{R}=\left[\begin{array}{cc}
 1 & 0\\
 0 & e^{-i\Delta}
 \end{array}\right],

where :math:`\Delta` is the retarder retardance.


Authors
-------
.. image:: https://raw.githubusercontent.com/JesusDelHoyo/py_pol/main/images/logoUCM.png
   :width: 125
   :align: right

* Jesus del Hoyo <jhoyo@ucm.es>
* Luis Miguel Sanchez Brea <optbrea@ucm.es>

    **Universidad Complutense de Madrid**,
    Faculty of Physical Sciences,
    Department of Optics
    Plaza de las ciencias 1,
    ES-28040 Madrid (Spain)

Citing
------
If you use py_pol in your work, please cite:

* J. del Hoyo, L. M. Sanchez-Brea, A. Soria-Garcia, "Open source library for polarimetric calculations 'py_pol'", Proc. SPIE 11875, Computational Optics 2021, 1187506 (2021). https://doi.org/10.1117/12.2597163
* J. del Hoyo, L.M. Sanchez Brea, "py-pol, Python module for polarization optics", https://pypi.org/project/py-pol/ (2019)

References
----------

* D. Goldstein "Polarized light" 2nd edition, Marcel Dekker (1993).

* J. J. Gil, R. Ossikovski "Polarized light and the Mueller Matrix approach", CRC Press (2016).

* C. Brosseau "Fundamentals of Polarized Light" Wiley (1998).

* R. Martinez-Herrero, P. M. Mejias, G. Piquero "Characterization of partially polarized light fields" Springer series in Optical sciences (2009).

* J. M. Bennett "Handbook of Optics 1" Chapter 5 'Polarization'.

* R. A. Chipman "Handbook of Optics 2" Chapter 2 'Polarimetry'.

* S. Y. Lu and RA Chipman, "Homogeneous and inhomogeneous Jones matrices",  J. Opt. Soc. Am. A 11(2) 766 (1994).




Acknowledgments
---------------
This software was initially developed for the project Retos-Colaboración 2016 "Ecograb" (RTC-2016-5277-5) and "Teluro-AEI" (RTC2019-007113-3) of Ministerio de Economía y Competitividad (Spain) and the European funds for regional development (EU), led by Luis Miguel Sanchez-Brea.


Credits
-------
This package was created with Cookiecutter_ and the `audreyr/cookiecutter-pypackage`_ project template.

.. _Cookiecutter: https://github.com/audreyr/cookiecutter
.. _`audreyr/cookiecutter-pypackage`: https://github.com/audreyr/cookiecutter-pypackage
