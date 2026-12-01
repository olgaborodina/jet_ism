import numpy as np    # scientific computing package
import pandas as pd
import scipy as scp
import h5py    # hdf5 format
from pathlib import Path
from .. import (PROTONMASS, BOLTZMANN, mu, GAMMA,
                 get_time_from_snap, get_output_directory,
                 units_from_header, units_from_output_dir)
from .. import frames

def _bh_center(snap_data):
    """Position of the most-massive PartType5 in this snapshot, sim units."""
    p5 = snap_data['PartType5']
    bh_pos = p5['Coordinates'][:]
    bh_m = p5['Masses'][:]
    return bh_pos[int(np.argmax(bh_m))].astype(float)


def get_sfr(output_directory, center=None, box_size=None, i_file=0):
    """
    Calculate evolution of star formation rate from the snapshot files.

    Optionally restrict the sum to gas cells inside a cube of side
    ``box_size`` (sim units) centered on ``center``. The center can be:

      - None (default): no mask, all gas cells summed.
      - array-like of 3 floats (sim units): fixed center, same for every snapshot.
      - 'bh': per-snapshot center = position of the most-massive PartType5
        (BH location can change in time).
      - callable f(snap_data) -> (3,) array: per-snapshot center; called fresh
        for each snapshot with the open h5py file as argument.

    Input: directory (string) that stores the output files,
           center (None, array-like, 'bh', or callable), optional
           box_size (float, sim units), optional
           i_file (int) takes the first snapshot to process
    Output: numpy array with columns: time in Myr, total star formation rate in gas cells in simulation units
    """
    use_mask = (center is not None) and (box_size is not None)
    if use_mask:
        if isinstance(center, str):
            if center != 'bh':
                raise ValueError(f"unknown center string {center!r}; expected 'bh'")
            center_fn = _bh_center
        elif callable(center):
            center_fn = center
        else:
            fixed = np.asarray(center, dtype=float)
            center_fn = lambda _snap: fixed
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
            c = np.asarray(center_fn(snap_data), dtype=float)
            pos = snap_data['PartType0/Coordinates'][:] - c
            mask_gas = np.all(np.abs(pos) < half, axis=1)
            sfr = sfr[mask_gas]
        stars.append([time, sum(sfr)])
        snap_data.close()
    stars = np.array(stars).T
    return stars


def get_sfr_shell(output_directory, center=None, r_inner=0, r_outer=None, i_file=0):
    """
    Calculate evolution of star formation rate from the snapshot files.

    Optionally restrict the sum to gas cells inside a shell with inner and outer radii
    centered on ``center``. The center can be:

      - None (default): no mask, all gas cells summed.
      - array-like of 3 floats (sim units): fixed center, same for every snapshot.
      - 'bh': per-snapshot center = position of the most-massive PartType5
        (BH location can change in time).
      - callable f(snap_data) -> (3,) array: per-snapshot center; called fresh
        for each snapshot with the open h5py file as argument.

    Input: directory (string) that stores the output files,
           center (None, array-like, 'bh', or callable), optional
           r_inner (float, sim units), optional, default is 0
           r_outer (float, sim units), optional, default is None
           i_file (int) takes the first snapshot to process
    Output: numpy array with columns: time in Myr, total star formation rate in gas cells in simulation units
    """
    use_mask = (center is not None) and ((r_outer is not None))
    print(use_mask)
    if use_mask:
        if isinstance(center, str):
            if center != 'bh':
                raise ValueError(f"unknown center string {center!r}; expected 'bh'")
            center_fn = _bh_center
        elif callable(center):
            center_fn = center
        else:
            fixed = np.asarray(center, dtype=float)
            center_fn = lambda _snap: fixed

    i_file = i_file - 1
    stars = []
    while True:
        i_file += 1
        filename = "snap_%03d.hdf5" % (i_file)
        try:
            snap_data = h5py.File(output_directory + filename, "r")
        except:
            try:
                i_file += 1
                filename = "snap_%03d.hdf5" % (i_file)
                snap_data = h5py.File(output_directory + filename, "r")
            except:
                break

        time = get_time_from_snap(snap_data) * units_from_header(snap_data).time_in_myr
        sfr = snap_data['PartType0/StarFormationRate'][:]
        if use_mask:
            c = np.asarray(center_fn(snap_data), dtype=float)
            pos = snap_data['PartType0/Coordinates'][:] - c
            dist = np.sum(pos ** 2, axis=1)
            mask_gas = ((dist > r_inner ** 2) & (dist < r_outer ** 2))
            sfr = sfr[mask_gas]
        stars.append([time, sum(sfr)])
        snap_data.close()        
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
    sfr = pd.read_csv(output_directory + 'sfr.txt', sep=r'\s+', names=['time', 'total_sm', 'totsfrrate', 'rate_in_msunperyear', 'total_sum_mass_stars', 'cum_mass_stars'])
    sfr['time'] = sfr['time'] * units_from_output_dir(output_directory).time_in_myr
    return sfr

def sfr_surface_profile(data, r_min=0.0, r_max=20.0, h_max=2.0, nbins=40):
    coords, vels, info = frames.get_disk_frame(data, r_max_kpc=5, type='stars')
    u = units_from_header(data)
    
    R = np.hypot(coords[:, 0], coords[:, 1])
    absz = np.abs(coords[:, 2])
    sfr = data['PartType0/StarFormationRate'][:]              # Msun/yr
    
    mask = (absz < h_max) & (sfr > 0)
    edges = np.linspace(r_min, r_max, nbins + 1)
    S, _ = np.histogram(R[mask], bins=edges, weights=sfr[mask])
    area = np.pi * (edges[1:]**2 - edges[:-1]**2)             
    centers = 0.5 * (edges[1:] + edges[:-1])
    return centers, S / area                                  # Msun / yr / unit length^2