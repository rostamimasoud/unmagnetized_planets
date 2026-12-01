unmagnetized_planets
================================

Python code for the reduced theory of degenerate induced magnetospheres of
unmagnetized planets: the induction switch, the ambipolar balance, the
ionospheric Pedersen conductance of Mars from a Chapman-layer model, the
partition of ion escape between the upstream cloud and the cross-flow plume
(test-particle model), the planet-frame cone angle and Alfven Mach number of
close-in planets, and the stand-off distance of a weakened terrestrial dipole.

The scripts print every number quoted in the accompanying paper and produce
all of its figures.


Requirements
------------
Python 3.10 or later, numpy and matplotlib (see requirements.txt):

    pip install -r requirements.txt


Usage
-----
Run from the repository root:

    python scripts/calc_numbers.py      # all numbers quoted in the text
    python scripts/run_all.py           # all figures

Figures are written as vector PDF and high-resolution PNG to figures/
(set the environment variable DIMAG_FIGDIR to write them elsewhere).
The complete run takes a few minutes on a laptop.

    Script                               Figure
    scripts/fig1_schematic.py            Fig. 1   nominal and degenerate interaction
    scripts/fig2_induction_switch.py     Fig. 2   regimes, dayside field, obstacle ratio, Hall scale
    scripts/fig3_escape_channels.py      Fig. 3   energies, Gamma, partition, column density across
                                                  the crossover angle
    scripts/fig4_test_particles.py       Fig. 4   excluded field and three-view O+ column densities
    scripts/fig5_exoplanets.py           Fig. 5   planet-frame cone angle, corotation band, M_A,
                                                  known planets of Sun-like stars
    scripts/fig6_weak_dipole.py          Fig. 6   weakened terrestrial dipole
    scripts/extfig1_conductance.py       Extended Data Fig. 1   Pedersen conductance of Mars
    scripts/extfig2_ambipolar_profile.py Extended Data Fig. 2   ambipolar balance with altitude
    scripts/extfig3_cone_statistics.py   Extended Data Fig. 3   cone-angle statistics
    scripts/extfig4_pickup_plume.py      Extended Data Fig. 4   pickup cycloids, plume extent
    scripts/extfig5_mars_venus.py        Extended Data Fig. 5   the two criteria at Mars and Venus


Package layout
--------------
    dimag/constants.py     physical constants, planetary data, reference parameter sets
    dimag/physics.py       closed-form relations of the reduced theory
    dimag/ionosphere.py    Chapman-layer ionosphere and Pedersen conductance of Mars
    dimag/testparticle.py  Boris integrator for ions in uniform and excluded fields with gravity,
                           steady-state column densities, channel partition
    dimag/statistics.py    Fisher model of IMF direction fluctuations
    dimag/plotting.py      figure style (sizes, fonts, grey-scale-safe colours)


Data
----
No spacecraft data are read. The upstream parameters of the Mars event of
2 July 2018 are taken from Zhang et al. (2024), Nature 634, 45-47,
doi:10.1038/s41586-024-07959-z, and are set in dimag/constants.py.
data/exoplanets_pscomppars.csv lists the orbital distance, planetary radius,
stellar mass, effective temperature and rotation period of the confirmed
planets in the Planetary Systems Composite Parameters table of the NASA
Exoplanet Archive (doi:10.26133/NEA13), accessed on 24 November 2026; it is
used only for Fig. 5d.


License
-------
MIT License, see LICENSE.
