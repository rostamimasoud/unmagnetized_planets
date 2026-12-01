"""Produce all figures of the paper."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = ["fig1_schematic.py", "fig2_induction_switch.py", "fig3_escape_channels.py", "fig4_test_particles.py",
           "fig5_exoplanets.py", "fig6_weak_dipole.py", "extfig1_conductance.py", "extfig2_ambipolar_profile.py",
           "extfig3_cone_statistics.py", "extfig4_pickup_plume.py",
           "extfig5_mars_venus.py"]

for s in SCRIPTS:
    print("running", s, flush=True)
    subprocess.run([sys.executable, os.path.join(HERE, s)], check=True)
