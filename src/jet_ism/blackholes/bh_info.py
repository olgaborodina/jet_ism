import numpy as np    # scientific computing package
import pandas as pd
import scipy as scp

from .accretion import *
from .. import units_from_output_dir, SOLARMASS

def blackholes(output_directory, factor=0.1):
    """
    Read the black hole information from the blackholes.txt file in the output directory.
    Units are read from any snap_*.hdf5 Header in the directory so the time
    conversion is correct for both idealized boxes and TNG-style cutouts.

    Input: output_directory (directory where snapshots are stored)
    Output: black_hole_info (pandas dataframe with the black hole information, time in Myr, and jetpower column in erg/s)
    """
    u = units_from_output_dir(output_directory)
    black_hole_info = pd.read_csv(output_directory+'blackholes.txt', delimiter=r'\s+', names=['time', 'num', 'mass', 'mdot', 'mdot_msun_y', 'mass_tot_real', 'mdot_edd'])
    black_hole_info['time'] *= u.time_in_myr
    black_hole_info['jetpower'] = jetpower_from_accretion(black_hole_info['mdot_msun_y'] / u.mass * SOLARMASS / cgs2solarperyear_accretion(1, units=u), factor=factor)
    return black_hole_info

def blackhole_details(output_directory, number):
    """
    Read the black hole details from the blackhole_details.txt file in the output directory
    Input: output_directory (directory where snapshots are stored)
    Output: black_hole_details (pandas dataframe with the black hole details)
    """
    detailes_directory = output_directory + "/blackhole_details/"
    black_hole_details = pd.read_csv(detailes_directory+f'blackhole_details_{number}.txt', delimiter=r'\s+', names=['id', 'time', 'mass', 'mdot', 'mdot_msun_y', 'mass_tot_real', 'epsilon'])
    return black_hole_details