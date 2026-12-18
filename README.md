# unmagnetized_planets

Reproduction code for the paper "Solar-wind alignment drives magnetic-shield loss and enhanced ion escape of unmagnetized planets" by Dandan Fan, Masoud Rostami, Bijan Fallah, Yu Li and Li-Yun Fu.

The repository implements the reduced theory of degenerate induced magnetospheres. It prints every number quoted in the paper and produces all of its figures.

## Requirements

Python 3.10 or later, with numpy and matplotlib:

    pip install -r requirements.txt

## Usage

Run from the repository root:

    python scripts/calc_numbers.py
    python scripts/run_all.py

`calc_numbers.py` prints the values quoted in the text. `run_all.py` runs the individual figure scripts and writes each figure as a vector PDF and a high-resolution PNG into `figures/` (set `DIMAG_FIGDIR` to write them elsewhere). A complete run takes a few minutes on a laptop.

The model lives in `dimag/`: physical constants and reference parameters (`constants.py`), the closed-form relations of the theory (`physics.py`), the Chapman-layer ionosphere and Pedersen conductance of Mars (`ionosphere.py`), the test-particle integrator and column densities (`testparticle.py`), the Fisher model of field-direction fluctuations (`statistics.py`), and the shared plot style (`plotting.py`). The scripts in `scripts/` produce the six main figures (`fig1_schematic.py` through `fig6_weak_dipole.py`) and the five supplementary figures (`extfig1_conductance.py` through `extfig5_mars_venus.py`).

## Data

No spacecraft data are read. The upstream parameters of the Mars event of 2 July 2018 follow Zhang et al. (2024), Nature 634, 45-47, doi:10.1038/s41586-024-07959-z, and are set in `dimag/constants.py`. `data/exoplanets_pscomppars.csv` holds the confirmed planets in the Planetary Systems Composite Parameters table of the NASA Exoplanet Archive (doi:10.26133/NEA13), accessed on 24 November 2026, and is used only for Fig. 5d.

## License

MIT, see LICENSE.
