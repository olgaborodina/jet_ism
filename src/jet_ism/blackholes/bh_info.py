import numpy as np    # scientific computing package
import pandas as pd
import scipy as scp

from .accretion import *
from .. import units_from_output_dir, SOLARMASS

def blackholes(output_directory, factor=0.1):
    """
    Read the black hole information from the blackholes.txt file in the output directory.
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


def blackhole_adios_wind(output_directory, factor=0.1):
    """
    Read the black hole details from the blackhole_adios_wind.txt file in the output directory
    Input: output_directory (directory where snapshots are stored)
    Output: blackhole_adios_wind (pandas dataframe with the ADIOS wind bursts info, Time, DelayTime, and WeightedDelayTime in Myr)
    """
    u = units_from_output_dir(output_directory)
    black_hole_adios_wind = pd.read_csv(output_directory+f'blackhole_adios_wind.txt', delimiter=r'\s+', 
            comment='#', names=['Time', 'BH_ID', 'E_inj',
           'E_threshold', 'BH_Mass', 'BH_Mdot',
           'BH_Hsml', 'BH_Density', 'BH_PosX', 'BH_PosY', 'BH_PosZ',
           'WindDirX', 'WindDirY', 'WindDirZ', 'N_cells', 'M_kicked',
           'E_deposited', 'Momentum_deposited',
            'DelayTime',  'WeightedDelayTime'])
    black_hole_adios_wind['Time'] *= u.time_in_myr
    black_hole_adios_wind['DelayTime'] *= u.time_in_myr
    black_hole_adios_wind['WeightedDelayTime'] *= u.time_in_myr
    return black_hole_adios_wind

