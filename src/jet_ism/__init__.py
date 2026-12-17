""" load libraries """
import sys    # needed for exit codes\
import numpy as np    # scientific computing package
import pandas as pd
import scipy as scp
import h5py    # hdf5 format
from pathlib import Path
from PIL import Image
from natsort import natsorted
from collections import namedtuple
import glob

__all__ = [
    'outflows', 'maps', 'gas', 'stars', 'blackholes', 'propagation', 'styles',
    'get_time_from_snap', 'get_time_title', 'get_center', 'get_center_vec', 'get_output_directory',
    'megayear', 'h', 'unit_velocity', 'unit_length', 'unit_mass', 'unit_energy',
    'unit_density', 'unit_time', 'unit_time_in_megayr', 'mu',
    'PROTONMASS', 'BOLTZMANN', 'GRAVITY', 'LIGHTSPEED', 'SOLARMASS', 'KEV_IN_ERG', 'sigma_T', 'sigma_B', 'rho_to_numdensity', 'GAMMA',
    'TEMP_HOT_MIN', 'TEMP_WARM_MIN', 'MYR_IN_SEC',
    'SnapshotUnits', 'units_from_header', 'units_from_output_dir', 'is_cutout',
    'JET_TRACER_FIELDS', 'jet_tracer_field', 'read_jet_tracer',
    'make_gif',
    'get_disk_frame',
]

# Global constants
global megayear, h, unit_velocity, unit_length, unit_mass, unit_energy
global unit_density, unit_time, unit_time_in_megayr, mu
global PROTONMASS, BOLTZMANN, GRAVITY, LIGHTSPEED, SOLARMASS, rho_to_numdensity, GAMMA, sigma_T
global get_time_from_snap, get_time_title

# Physical constants and unit conversions
megayear = 3.15576e13
h = 1#float(0.67)
unit_velocity = np.float64(100000)
unit_length = np.float64(3.08568e+18 / h)
unit_mass = np.float64(1.989e+33 / h)
unit_energy = unit_mass * unit_velocity * unit_velocity
unit_density = unit_mass / unit_length / unit_length / unit_length 
unit_time = unit_length / unit_velocity
unit_time_in_megayr = unit_time / megayear

mu = np.float64(0.6165) # mean molecular weight 
ZSUN = np.float64(0.0127) # solar metallicity, Asplund+09 photospheric;
                          # Grevesse+98 (0.02) shifts every Z/ZSUN by -0.20 dex

PROTONMASS = np.float64(1.67262178e-24)
BOLTZMANN = np.float64(1.38065e-16)
GRAVITY = np.float64(6.6738e-8) # G in cgs
LIGHTSPEED = np.float64(3e10)  #cm/s
SOLARMASS = np.float64(1.989e33)          # g, same value AREPO uses for SOLAR_MASS
KEV_IN_ERG = np.float64(1.602176634e-9)   # 1 keV in erg
MYR_IN_SEC = 31557600000000
sigma_T = 6.6524e-25                      # cm^2, Thomson scattering cross-section for the electron
sigma_B =  5.6704e-5                      # erg cm^-2 s^-1 K^-4 constant in the Stefan-Boltzmann law  
rho_to_numdensity = 1. * unit_density / (mu * PROTONMASS) # to cm^-3

GAMMA = 5 / 3

# Gas phase temperature boundaries [K]
TEMP_HOT_MIN  = 10 ** 4.4   # hot:  T > TEMP_HOT_MIN
TEMP_WARM_MIN = 10 ** 3.7   # warm: TEMP_WARM_MIN < T <= TEMP_HOT_MIN; cold: T <= TEMP_WARM_MIN

SnapshotUnits = namedtuple('SnapshotUnits',
    ['velocity', 'length', 'mass', 'density', 'energy',
     'time', 'time_in_myr', 'rho_to_numdensity', 'h'])


def is_cutout(snap_data):
    """True if snap_data is a TNG-style cutout (carries SubfindID_This_Snapshot in Header)."""
    return 'SubfindID_This_Snapshot' in snap_data['Header'].attrs


# PartType0 fields carrying a 0..1 mass fraction of AGN-launched gas, by Arepo build:
#   Jet_Tracer              custom-jet Arepo (RW_JET), 1 column
#   JetPassiveScalar        arepo2 RW_JET_PASSIVE_SCALAR, 2 columns
#   AdiosWindPassiveScalar  arepo2 BH_ADIOS_WIND_PASSIVE_SCALAR: gas kicked by the
#                           TNG kinetic (radio-mode) wind, 2 columns
# The two-column scalars store the same fraction twice: column 0 is the one the
# *_DECAY options let decay, column 1 never decays.
JET_TRACER_FIELDS = ('Jet_Tracer', 'JetPassiveScalar', 'AdiosWindPassiveScalar')


def jet_tracer_field(gas):
    """
    Name of the jet / AGN-wind tracer field in a PartType0 group.

    gas: the PartType0 h5py group (anything supporting `in`).

    Looks for the names in JET_TRACER_FIELDS. Raises if there is none, or if
    there are several: no run carries more than one tracer.
    """
    found = [k for k in JET_TRACER_FIELDS if k in gas]
    if not found:
        raise RuntimeError(
            "Snapshot has no jet tracer field (looked for PartType0/"
            + ", ".join(JET_TRACER_FIELDS) + "). Jet maps need a run that "
            "advects one; TNG cutouts and standard Arepo snapshots don't."
        )
    if len(found) > 1:
        raise RuntimeError(
            f"Snapshot has more than one tracer field {found}; expected exactly one."
        )
    return found[0]


def read_jet_tracer(gas, mask=None, column=-1):
    """
    Read the jet / AGN-wind tracer of a PartType0 group as a 1D float array.

    gas: the PartType0 h5py group.
    mask: optional boolean or index selection applied to the cells.
    column: column of a multi-column tracer, default -1 (the non-decaying one
        for JetPassiveScalar / AdiosWindPassiveScalar).
    """
    tracer = gas[jet_tracer_field(gas)][:]
    if mask is not None:
        tracer = tracer[mask]
    if tracer.ndim > 1:
        tracer = tracer[:, column]
    return tracer


def units_from_output_dir(output_directory):
    """
    Return SnapshotUnits read from any snap_*.hdf5 Header in ``output_directory``.
    Only Header.attrs is read (cheap — no particle arrays). Useful when you need
    unit conversions for files that aren't snapshots themselves (sfr.txt,
    blackholes.txt, ...). Returns None if no snapshot is present.
    """
    snaps = sorted(glob.glob(str(Path(output_directory) / 'snap_*.hdf5')))
    if not snaps:
        return None
    with h5py.File(snaps[0], 'r') as f:
        return units_from_header(f)


def units_from_header(snap_data):
    """
    Read unit constants from the snapshot Header. Falls back to module-level
    defaults (idealized 2 kpc convention) when an attr is absent. Use this in
    place of importing the module-level unit_* globals so physics functions
    work for both idealized boxes and cosmological cutouts.
    """
    H = snap_data['Header'].attrs
    uvel = float(H.get('UnitVelocity_in_cm_per_s', unit_velocity))
    ulen = float(H.get('UnitLength_in_cm',         unit_length))
    umas = float(H.get('UnitMass_in_g',            unit_mass))
    hh   = float(H.get('HubbleParam',              h))
    udens = umas / ulen ** 3
    uene  = umas * uvel ** 2
    utime = ulen / uvel
    return SnapshotUnits(
        velocity=uvel, length=ulen, mass=umas,
        density=udens, energy=uene,
        time=utime, time_in_myr=utime / megayear,
        rho_to_numdensity=udens / (mu * PROTONMASS),
        h=hh,
    )


def get_center(snap_data):
    """
    Default center: box center for idealized runs, mass-weighted gas centroid for cutouts.
    Cutouts have BoxSize set to the parent simulation box (not the cutout extent),
    so BoxSize/2 is meaningless there.
    """
    if is_cutout(snap_data):
        pos = snap_data['PartType0/Coordinates'][:]
        mass = snap_data['PartType0/Masses'][:]
        return (mass[:, None] * pos).sum(0) / mass.sum()
    return snap_data['Header'].attrs['BoxSize'] / 2

def get_center_vec(snap_data):
    c = get_center(snap_data)
    if np.ndim(c) == 0:
        return np.array([c, c, c])
    return np.asarray(c)

def get_time_from_snap(snap_data):
    """
    Find what time the snapshot has in its header.
    Input: snap_data (snapshot)
    Output: time in sim units (non-cosmological) or scale factor (cosmological)
    """
    return float(snap_data["Header"].attrs["Time"])


def get_time_title(snap_data, t0=0):
    """
    Return a formatted title string for the snapshot epoch.
    For non-cosmological snapshots (Redshift==0): 't=X.XX Myr'
    For cosmological snapshots (Redshift!=0): 'z=X.XXXX'
    """
    redshift = float(snap_data["Header"].attrs["Redshift"])
    if abs(redshift) < 1e-6:
        ulen = float(snap_data["Header"].attrs.get("UnitLength_in_cm", unit_length))
        uvel = float(snap_data["Header"].attrs.get("UnitVelocity_in_cm_per_s", unit_velocity))
        t = float(snap_data["Header"].attrs["Time"]) * (ulen / uvel) / megayear - t0
        return r'$t=$%.2f Myr' % t
    else:
        return r'$z=$%.4f' % redshift


def get_output_directory(case, density, mach, jetpower, time, storage='holystore01'):
    """
    Find what time the snapshot has in its header.
    Input: snap_data (snapshot)
    Output: time in sim units
    
    """
    output_directory = f'/n/{storage}/LABS/hernquist_lab/Users/borodina/{case}/turb_jet_d{density}_m{mach}/jet{jetpower}_{time}/output/'
    if jetpower=='turb':
        output_directory = f'/n/{storage}/LABS/hernquist_lab/Users/borodina/{case}/turb_jet_d{density}_m{mach}/{jetpower}_{time}/output/'
    return output_directory

def _crop_img(im):
    """
    Crop the image to remove the black bars
    Input: im (image)
    Output: cropped image
    """
    width, height = im.size
    left = 9
    top =  3
    right = width - 3
    bottom = height - 9
    im = im.crop((left, top, right, bottom))
    return im

def _make_gif(ifilename, ofilename, timestep=4, crop=True):
    """
    Build a GIF from frames matching ``ifilename`` and write it to ``ofilename``.

    Internal core used by ``make_gif`` and the package-internal ``*_gif`` helpers
    that build the input/output paths themselves.

    Input: ifilename (string, glob pattern for input frames, e.g. 'figures/*.png')
           ofilename (string, output gif path)
           timestep (int, per-frame duration scaling — passed to PIL as
                     ``len(imgs) * timestep``)
           crop (bool, apply the default border crop to each frame)
    Output: ofilename (str)
    """
    imgs = natsorted(glob.glob(ifilename))
    if not imgs:
        raise FileNotFoundError(f'no frames matched: {ifilename}')

    frames = []
    for i in imgs:
        frame = Image.open(i)
        if crop:
            frame = _crop_img(frame)
        frames.append(frame)

    frames[0].save(ofilename, format='GIF',
                   append_images=frames[1:],
                   save_all=True,
                   duration=len(imgs) * timestep, loop=0)
    return ofilename


def make_gif(figures_directory, prefix=None, timestep=4, crop=True, ext='png'):
    """
    Loop through PNG files matching a prefix and build a GIF.

    Two calling styles:
      make_gif('/path/dir', 'temp_map10_5')   -> reads /path/dir/temp_map10_5*.png,
                                                 writes /path/dir/temp_map10_5.gif
      make_gif('/path/dir/temp_map10_5*.png') -> reads that glob, writes the same
                                                 path with .gif extension

    Parameters
    ----------
    figures_directory : str
        Directory containing the PNG frames, OR a full glob pattern if prefix is None.
    prefix : str, optional
        Filename prefix; combined as f'{figures_directory}/{prefix}*.{ext}'.
        If None, figures_directory is treated as a glob pattern.
    timestep : int
        Per-frame duration scaling factor (passed to PIL as len(imgs) * timestep).
    crop : bool
        If True, apply the default border crop to each frame.
    ext : str
        Extension for the input frames (default 'png').

    Returns
    -------
    str
        Path to the written gif.
    """
    if prefix is None:
        ifilename = figures_directory
        stem = ifilename.rsplit('.', 1)[0].rstrip('*')
        ofilename = stem.rstrip('_-') + '.gif'
    else:
        ifilename = f'{figures_directory.rstrip("/")}/{prefix}*.{ext}'
        ofilename = f'{figures_directory.rstrip("/")}/{prefix}.gif'

    return _make_gif(ifilename, ofilename, timestep=timestep, crop=crop)

def weighted_std(values, weights=None):
    """
    Return the weighted standard deviation.
    Input: values (numpy array of floats)
           weights (numpy array of floats, same shape as values, default is None)
    Output: weighted standard deviation
    """
    average = np.average(values, weights=weights)
    # Fast and numerically precise:
    variance = np.average((values - average) ** 2, weights=weights)
    return np.sqrt(variance)

from .frames import get_disk_frame
