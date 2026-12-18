=======
History
=======

2.0.2
-----------------------
Updates to modern standards:

* Compatibility with numpy 2.x and matplotlib 3.10+.

Bugfixes:

* Fixed is_retarder with singular Mueller matrices.
* Fixed extract_charac_angles, extract_azimuth_elipt and order_eig.
* Fixed azimuth of states with alpha close to 45 deg.
* Integer arrays are stored as float in Stokes and Mueller objects.
* Fixed the polar decomposition of Mueller matrices with degenerate depolarizers or unknown global phase.
* Printing of py_pol objects no longer adds a backspace character at the end of each matrix.
* Fixed the Malus law equation for imperfect polarizers in the examples.

Documentation:

* Improved README (installation and quick start) and documentation structure.
* Math in docstrings rendered correctly; docstrings fixed and completed.
* Improved Malus law and Zeno effect examples.
* New Papers examples section: characterization of retarders and polarizers.

2.0.1
-----------------------
New test suite:

* Complete pytest test suite for Jones_vector, Jones_matrix, Stokes, Mueller, Py_pol and utils, covering 0D to 3D objects (tests/conftest.py, tests/test_*.py), replacing the old test files.

API changes:

* Jones_vector.normalize: the kind argument has been removed.
* Jones_vector.Fibonacci_spiral: the degree_pol argument has been removed.
* Stokes.from_matrix: the degree_pol and degree_depol arguments have been removed (global_phase is now the second argument).
* Stokes.set_depolarization and add_depolarization: keep is now False by default.
* parameters.components() always returns a tuple.
* simplify removed from the method lists of Stokes and Jones_vector (it was never implemented).
* Stokes.parameters.density is deprecated (DeprecationWarning); use Stokes.analysis.density.
* Mueller.checks.is_homogeneous: new non_pure argument (default 'false').

New features:

* Stokes.reciprocal and Stokes.orthogonal.
* Mueller.purify: pure Mueller matrix of the Cloude decomposition.
* Mueller.analysis.filter_physical_conditions redesigned (Cloude filtering of the covariance matrix and passivity, single pass) with the new ignore_passivity argument (also in Mueller.checks.is_physical).
* Mueller.parameters.inhomogeneity: new non_pure argument ('nan', 'pure_warning', 'pure').
* Mueller.from_blocks: new multiply_by_M00 argument.
* Mueller.from_normalized: M00=None gives the maximum M00 compatible with passivity.
* 2D representations of parameters: cyclic angles (azimuth: 180 deg; delay and phases: 360 deg) use a cyclic color map (twilight) and non cyclic angles (alpha, ellipticity angle, retardance) the viridis color map; new angle_type argument of utils.PrintParam.

Bugfixes:

* Jones_vector: global phase with arrays, force_limits with 0D objects, Fibonacci_spiral shape, orthogonal, normalize, irradiance, components(give_Ez=True), is_circular, is_left_handed and is_right_handed.
* Jones_matrix: checks returning arrays for 0D objects, mean_transmission, inhomogeneity, from_Mueller (phase of J11 and N-D shape), transpose/hermitian/reciprocal N-D shape, general_eigenstates, eig/eigenvalues/eigenvectors, analysis.retarder, analysis.polarizer, is_eigenstate, global phase of diattenuator_retarder_linear (phase of J00 after rotating), retardance of inhomogeneous matrices (denominator of the Lu & Chipman formula), complex warning in diattenuation.
* Py_pol: from_list (concatenation axis and modification of the list objects), flip, stretch.
* Stokes: set/add_depolarization, global phase methods, irradiance, rotate_to_azimuth, filter_physical_conditions, handedness checks, __eq__, __add__, norm, is_physical, perfect_solids, rotate_Poincare and rotate_Poincare_orig, sign of S3 in from_distribution, analysis.density and analysis.existence.
* Mueller: is_physical (condition 7), inhomogeneity (two errata of Gil & Ossikovski eq. 3.96), N-D shape in covariance_matrix/inverse/reciprocal/transpose/mirror/decompose_pure and several creation methods, diattenuator_retarder methods (calling object not modified, R > 180 deg in charac_angles), diattenuator_retarder_general, remove_global_phase, from_normalized, filter_purify_number and filter_purify_threshold, checks returning numpy bools for 0D objects, is_eigenstate, is_polarizer, is_singular, eigenvectors, rotate (global phase), analysis angles with out_number, depolarization_index, from_blocks in 0D, depolarizer_states, diattenuator_perfect, diattenuator_vector, general_eigenstates with two eigenstates, retardance_vector for R = 180 deg.
* Drawings: draw_poincare failed for 0D objects (Stokes.parameters.azimuth ignored out_number=False) and with subplots of N-D objects (numpy ints passed to plotly). All the documentation notebooks run without errors.
* utils: integer inputs in azimuth_elipt_2_charac_angles and charac_angles_2_azimuth_elipt, put_in_limits with 0D objects, prepare_variables_blocks.
* The change_name argument is now used (instead of the module option) in sum, prod, normalize, set_depolarization and add_depolarization; documentation of change_name fixed in several methods.

2.0.0
-----------------------
Bugfixes:

* Bugfix concatenate: the change_name argument now renames the object.
* Bugfix of version number and license (MIT) in several files.
* Fix of copy-paste errors in the documentation of methods common to all classes.
* Fix of installation instructions.

Updates to modern standards (Python, packaging, Read the Docs):

* Removed upper limit of the Python version (Python 3 only).
* Added Read the Docs configuration file.
* Updated packaging and development configuration files.
* Removed obsolete files and documentation notes.

1.3.1
-----------------------
* Bugfix diattenuator_retarder_general.
* Bugfix draw_Poincare.
* Bugfix Mueller diattenuator_retarder.
* Fibonacci_spiral y perfect_solids methods added to Stokes and Jones_vector classes

1.3.0
-----------------------
* Adition of ret as variable name for retardance in all retarder creation methods.
* Adition of general, diattenuator_general and retarder_general methods which accept both characteristic angles and azimuth_ellipticity methods.
* Addition of biaxial_material for creating retarders from their ordinary and extraordinary refractive indices.
* Addition of Liquid crystal advanced example using different biaxial layer models.
* Citation file.
* Bug fix of multiplication of elements by arrays.
* Fix in the definition of righ-handed and left-handed in the polarization ellipse representation.
* Other bugfixes.

1.2.0
-----------------------
* Addition of general creation methods that encompases both azimuth_ellipticity and charac_angles methods (which are maintained for retrocompatibility).
* Added ret as parameters of retarders for homogeneity in naming (R is maintained for retrocompatibility).
* New circular diattenuators and retarders methods.
* Limits for alpha, delay, azimuth, ellipticity and retardance values are optional through the force_limits variable in creation methods, which is False by default.
* New liquid crystal advanced exmple.
* Bugfixes.

1.1.4
-----------------------
* bugfix Jones_matrix.parameters.transmission
* Remove the global phase of a diattenuattor before checking if it is a diattenuator
* bugfix Jones_matrix.analysis.decompose_pure
* Include amplitude_phase drawing
* Change the representation origin to 'lower'

1.1.3
-----------------------
* bugfix zeroslike
* bugfix not taking shape = False as flatten the object.

1.1.2
-----------------------
* bugfix Jones_vector.parameters.global_phase

1.1.1
-----------------------
* from_list can also be used with lists of Py_pol objects, lists and tuples. Also, all elemeents may have more than one elemnt.
* minor bugfixes


1.1.0 (2022-3-31)
-------------------
* Added base class Py_pol
* Objects are now iterable
* 3D drawings changed to Plotly
* New density and existence methods


1.0.4 (2022-02-07)
------------------
* Bug fix related to variable limits

1.0.4 (2021-07-19)
------------------
* Bug fixes


1.0.3 (2021-01-22)
------------------
* Bug fixes


1.0.2 (2020-07-04)
--------------------
* Implemented workaround of axis_equal issue.


1.0.0 (2020-06-04)
-------------------
py_pol multidimensional. Alpha state

This is a big overhaul with many changes. All of them are based on the possibility of storing several vector/matrices in the same object. This reduces significantly the time required to perform the same operation to multiple vectors/matrices, using numpy methods instead of for loops. We have calculated that the reduction is around one order of magnitude.

New methods have been introduced. First, methods available for Mueller / Stoes modules have been created also for Jones (when possible). Also, some bugs and errors in the calculations have been solved.

Finally, some method and argument names have been changed to be consistent between different classes. Also, the default value of arguments with the same name have also been unified.

The biggest TO DO we have are tests. Right now, we only have tests for the Jones_vector class. However, we thought that it would be useful to release this version so the community can use it.

NOTE: Due to the change of argument and method names, this version is not compatible with the previous ones.


0.2.2 (2019-09-04)
------------------
* Bug fixes.


0.2.1 (2019-09-04)
------------------
* Bug fixes.
* Solve incidents.
* Start to homogenize structures for both Jones and Stokes.


0.2.0 (2019-05-25)
------------------
pre-alpha state

* Upgrade to Python 3
* Stable version including tests


0.1.5 (2019-02-25)
------------------
* Jones_vector, Jones_matrix, Stokes works.
* Jones_vector: simplify function to represent better Jones vectors.
* tests drawing: Made tests for drawing

* Mueller is in progress.
* Functions = 9/10
* Documentation = 8/10
* Tutorial = 8/10.
* Examples = 8/10.
* Tests = 8/10
* Drawing = 10/10. Finished. Polarization ellipse for Jones and Stokes (partially random). Stokes on Poincaré sphere.


0.1.4 (2019-02-03)
------------------
* bug fixes


0.1.3 (2019-01-22)
------------------
* Fixed axis_equal issue.
* Jones_vector, Jones_matrix, Stokes works.
* Mueller is in progress.
* Functions = 9/10
* Documentation = 8/10
* Tutorial = 7/10.
* Examples = 6/10.
* Drawing = 0/10.


0.1.1 (2018-12-22)
------------------
* First release on PyPI in alpha state.


0.0.0 (2018-11-22)
------------------
First implementation of py_pol.
