import numpy as np    # scientific computing package
import pandas as pd
import scipy as scp
import h5py    # hdf5 format
from pathlib import Path
from .. import (PROTONMASS, BOLTZMANN, mu, GAMMA,
                 get_time_from_snap, get_output_directory,
                 units_from_header, units_from_output_dir)


def get_sfr(output_directory, center=None, box_size=None, i_file=0):
    """
    Calculate evolution of star formation rate from the snapshot files.

    Optionally restrict the sum to gas cells inside a cube of side
    ``box_size`` (sim units) centered on ``center`` (length-3, sim units).
    If either is None, all gas cells are summed.

    Input: directory (string) that stores the output files,
           center (array-like of 3 floats, sim units), optional
           box_size (float, sim units), optional
           i_file (int) takes the first snapshot to process
    Output: numpy array with columns: time in Myr, total star formation rate in gas cells in simulation units
    """
    use_mask = (center is not None) and (box_size is not None)
    if use_mask:
        center = np.asarray(center, dtype=float)
        half = box_size / 2.0

    i_file = i_file - 1 
    stars = []
    while True:
        i_file += 1
        filename = "snap_%03d.hdf5" % (i_file)
        try:
            snap_data = h5py.File(output_directory + filename, "r+")
        except:
            try:
                i_file += 1
                filename = "snap_%03d.hdf5" % (i_file)
                snap_data = h5py.File(output_directory + filename, "r+")
            except:
                break

        time = get_time_from_snap(snap_data) * units_from_header(snap_data).time_in_myr
        sfr = snap_data['PartType0/StarFormationRate'][:]
        if use_mask:
            pos = snap_data['PartType0/Coordinates'][:] - center
            mask_gas = np.all(np.abs(pos) < half, axis=1)
            sfr = sfr[mask_gas]
        stars.append([time, sum(sfr)])
    stars = np.array(stars).T
    return stars

def sfr_output(output_directory):
    """
    Read the sfr.txt file that is output by the simulation.

    The 'time' column in sfr.txt is in simulation units; it is converted to
    Myr using ``units_from_output_dir(output_directory)`` (Header.attrs of
    any snap_*.hdf5 in the directory — no particle arrays loaded).

    Output: pandas dataframe with columns: time in Myr, total star formation rate in gas cells in simulation units, total star formation rate in Msun/yr, total mass of star particles in Msun, cumulative mass of star particles in Msun
    """
    sfr = pd.read_csv(output_directory + 'sfr.txt', sep='\s+', names=['time', 'total_sm', 'totsfrrate', 'rate_in_msunperyear', 'total_sum_mass_stars', 'cum_mass_stars'])
    sfr['time'] = sfr['time'] * units_from_output_dir(output_directory).time_in_myr
    return sfr