from PIL import Image
from natsort import natsorted
import glob

import sys    # needed for exit codes\
import numpy as np    # scientific computing package
import pandas as pd
import scipy as scp
import h5py    # hdf5 format
from pathlib import Path


import matplotlib.pyplot as plt    ## plot stuff
from matplotlib import animation
import matplotlib as mpl

from matplotlib.colors import ListedColormap,colorConverter
from matplotlib.collections import LineCollection
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

from .. import (unit_velocity, unit_time_in_megayr, PROTONMASS, BOLTZMANN, mu, GAMMA, get_time_from_snap, rho_to_numdensity, megayear, units_from_header,
                read_jet_tracer)
from .base import *
from ..gas.general import *


def get_channel_gas_rhotemp(file, center, lbox, slab_width=None,
                    imsize=2000, smlfac=1.0, orientation='xy',
                    coords_override=None):
    """
    Get channels of the gas density and mass weighted temperature
    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length)
           slab_width (float, projection depth, default is lbox)
           imsize (int, image size, default is 2000)
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           coords_override ((N,3) array, optional): pre-rotated PartType0 coords used
               for the slab/projection cut instead of the raw Coordinates field.
               Pass disk-aligned coords for face-on/edge-on views.
    Output: channels (2, imsize, imsize), channels[0]: column density, channels[1]: mass weighted temperature
    """
    if slab_width is None:
        slab_width = lbox


    part = h5py.File(file,'r')
    mask, gaspos= cut(part['PartType0'], center, lbox, slab_width, orientation,
                       coords_override=coords_override)
    print ("num gas:", len(gaspos))
    
    gasm = part['PartType0/Masses'][:][mask]
    gast = get_temp(part, GAMMA)[mask]
    gasvol = gasm / part['PartType0/Density'][:][mask]
    gassl = smlfac * (gasvol ** (1 / 3))
        
    p_resolution = lbox/imsize
    psml = gassl/p_resolution
    psml[psml < 1] = 1
    
    #---------------------------------------    
    gasdev = pos2device(gaspos, lbox, slab_width, imsize, orientation) 
    channels = paint_multires(gasdev, psml, [gasm, gasm*gast], (imsize, imsize), nproc=8)
    channels[1] /= channels[0]
    
    return channels

# weight='line-emission' in get_channel_metallicity: optical emission lines come
# from photoionized gas near 1e4 K, so only cells in this window carry weight
LINE_EMISSION_TMIN = 5e3
LINE_EMISSION_TMAX = 3e4
# SMUGGLE's photoionization clamp sets a cell's InternalEnergy to exactly the
# value for PhotoionizationGasTemp with Arepo's neutral primordial mean weight
# 4 / (1 + 3 X), X = 0.76 (begrun.c). Clamped cells match it to ~1e-6; a looser
# match picks up unclamped ~1.4e4 K neighbours and forces them ionized.
HII_CLAMP_RTOL = 1e-5
HYDROGEN_MASSFRAC_PRIMORDIAL = 0.76
# atomic weights, for O/H by number from the GFM_Metals mass fractions
ATOMIC_WEIGHT_H = 1.008
ATOMIC_WEIGHT_O = 15.999


def get_channel_metallicity(file, center, lbox, slab_width=None,
                            imsize=2000, smlfac=1.0, orientation='xy',
                            weight='mass', coords_override=None):
    """
    Get channels of the gas column density and the weighted metallicity.

    Same painting pattern as get_channel_gas_rhotemp: the weight and the
    weight*Z columns are painted and then divided. With the default
    weight='mass' channels[1] is the column mass-weighted metallicity, i.e.
    what a sightline through the slab averages to.

    weight='line-emission' approximates what emission-line metallicities
    measure, and switches the quantity from Z to oxygen abundance O/H. Each cell
    counts by its emission measure V n_e n_p, and only cells with
    LINE_EMISSION_TMIN < T < LINE_EMISSION_TMAX emit:
        n_H = X rho / m_p, X = GFM_Metals[:, 0]
        n_e = ElectronAbundance * n_H
        n_p = (1 - NeutralHydrogenAbundance) * n_H
        w   = V n_e n_p, proportional to m rho X^2 ElectronAbundance (1 - NeutralHydrogenAbundance)
    SMUGGLE's HII regions are the cells clamped at the run's
    PhotoionizationGasTemp, which the snapshot stores as mostly neutral. They are
    found by their InternalEnergy, which the clamp sets to one exact value
    (see HII_CLAMP_RTOL), and treated as fully ionized hydrogen
    (ElectronAbundance >= 1, NeutralHydrogenAbundance = 0). Runs without
    PhotoionizationGasTemp (TNG) use the stored ionization state as is. No
    temperature dependence of the line emissivity is applied.

    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length)
           slab_width (float, projection depth, default is lbox)
           imsize (int, image size, default is 2000)
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           weight (string, 'mass', 'volume', 'density_square' or 'line-emission',
               default 'mass')
           coords_override ((N,3) array, optional): pre-rotated PartType0 coords used
               for the slab/projection cut instead of the raw Coordinates field.
               Pass disk-aligned coords for face-on/edge-on views.
    Output: channels (2, imsize, imsize), channels[0]: column density (mass per
            pixel, as elsewhere), channels[1]: weighted metallicity in ZSUN, or
            for weight='line-emission' the weighted O/H by number times 1e12, so
            that log10(channels[1]) = 12 + log(O/H).
            Pixels with no weight get 0.
    """
    if slab_width is None:
        slab_width = lbox

    part = h5py.File(file, 'r')
    mask, gaspos = cut(part['PartType0'], center, lbox, slab_width, orientation,
                       coords_override=coords_override)
    print("num gas:", len(gaspos))

    gasm = part['PartType0/Masses'][:][mask]
    gasdens = part['PartType0/Density'][:][mask]
    gasvol = gasm / gasdens
    gasZ = part['PartType0/GFM_Metallicity'][:][mask] / ZSUN
    gassl = smlfac * (gasvol ** (1 / 3))

    p_resolution = lbox / imsize
    psml = gassl / p_resolution
    psml[psml < 1] = 1

    if weight == 'mass':
        w = gasm
    elif weight == 'volume':
        w = gasvol
    elif weight == 'density_square':
        w = gasvol * gasdens * gasdens
    elif weight == 'line-emission':
        metals = part['PartType0/GFM_Metals'][:][mask]
        X = metals[:, 0].astype('f8')
        # the quantity becomes O/H by number, x1e12 so log10 gives 12 + log(O/H)
        gasZ = 1e12 * (metals[:, 4] / ATOMIC_WEIGHT_O) / (X / ATOMIC_WEIGHT_H)
        gast = get_temp(part, GAMMA)[mask]
        ne = part['PartType0/ElectronAbundance'][:][mask].astype('f8')
        x_p = 1 - part['PartType0/NeutralHydrogenAbundance'][:][mask].astype('f8')
        params = part.get('Parameters')
        T_photo = params.attrs.get('PhotoionizationGasTemp') if params is not None else None
        if T_photo is not None:
            mu_neutral = 4 / (1 + 3 * HYDROGEN_MASSFRAC_PRIMORDIAL)
            u_photo = (BOLTZMANN * T_photo / ((GAMMA - 1) * mu_neutral * PROTONMASS)
                       / units_from_header(part).velocity ** 2)
            utherm = part['PartType0/InternalEnergy'][:][mask].astype('f8')
            hii = np.abs(utherm / u_photo - 1) < HII_CLAMP_RTOL
            ne = np.where(hii, np.maximum(ne, 1.0), ne)
            x_p = np.where(hii, 1.0, x_p)
            print("HII-region cells (clamped at %g K): %d" % (T_photo, hii.sum()))
        else:
            print("no PhotoionizationGasTemp in this snapshot: using the stored ionization state")
        emits = (gast > LINE_EMISSION_TMIN) & (gast < LINE_EMISSION_TMAX)
        w = np.where(emits, gasm * gasdens * X ** 2 * ne * x_p, 0.0)
    else:
        raise NotImplementedError(f"weight {weight!r} not supported")

    #---------------------------------------
    gasdev = pos2device(gaspos, lbox, slab_width, imsize, orientation)
    painted = paint_multires(gasdev, psml, [gasm, w, w * gasZ], (imsize, imsize), nproc=8)
    channels = np.zeros((2, imsize, imsize), dtype=painted.dtype)
    channels[0] = painted[0]
    good = painted[1] > 0
    channels[1][good] = painted[2][good] / painted[1][good]

    return channels


# colorbar label for get_channel_jet_tracer(weight='normalized')
NORMALIZED_TRACER_LABEL = r'$\log\,\Sigma_X/M_X$ [kpc$^{-2}$]'


def get_channel_jet_tracer(file, center, lbox, slab_width=None, jetcolumn=-1,
                           imsize=2000, smlfac=1.0, orientation='xy', weight='tracer',
                           coords_override=None):
    """
    Get channels of the jet tracer
    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length)
           slab_width (float, projection depth, default is lbox)
           jetcolumn (int, if jet tracer is a vector, which column to use, default is -1, the last column)
           imsize (int, image size, default is 2000)
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           weight (string, default 'tracer'), what channels[1] holds:
               'tracer': sum of X over the column, per pixel (extensive, imsize-dependent)
               'mass': mass-weighted mean tracer fraction sum(m X)/sum(m), in [0, 1]
               'normalized': sum(m X) / (M_X * A_pix) in kpc^-2, M_X = total tracer
                   mass of the whole snapshot; makes jet and radio-mode runs comparable
           coords_override ((N,3) array, optional): pre-rotated PartType0 coords used
               for the slab/projection cut instead of the raw Coordinates field.
               Pass disk-aligned coords for face-on/edge-on views.
    The tracer is whichever of jet_ism.JET_TRACER_FIELDS (Jet_Tracer,
    JetPassiveScalar, AdiosWindPassiveScalar) the snapshot has.
    Output: channels (2, imsize, imsize), channels[0]: column density, channels[1]: weighted jet tracer
    """
    if slab_width is None:
        slab_width = lbox

    f = h5py.File(file, 'r')
    part = f['PartType0']
    tracer = read_jet_tracer(part, column=jetcolumn)  # whole snapshot; fails early if there is none
    mask, gaspos= cut(part, center, lbox, slab_width, orientation,
                      coords_override=coords_override)

    gasm = part['Masses'][:][mask]
    gasvol = gasm / part['Density'][:][mask]
    gassl = smlfac * (gasvol ** (1/3))

    gasjet = tracer[mask]
    gasjet[gasjet < 1e-20] = 1e-20 # avoid log(0)
        
    p_resolution = lbox / imsize
    psml = gassl / p_resolution
    psml[psml < 1] = 1
    
    #---------------------------------------
    gasdev = pos2device(gaspos,lbox,slab_width,imsize,orientation) 
    if weight=='mass':
        channels = paint_multires(gasdev, psml, [gasm, gasm * gasjet], (imsize, imsize), nproc=8)    
        channels[1] /= channels[0]
    elif weight=='tracer':
        channels = paint_multires(gasdev, psml, [gasm, gasjet], (imsize, imsize), nproc=8)
    elif weight=='normalized':
        # whole-snapshot tracer mass; float64, negative advection noise clipped
        mass_tracer = np.sum(part['Masses'][:].astype(np.float64)
                             * np.clip(tracer, 0, None).astype(np.float64))
        if not mass_tracer > 0:
            raise ValueError("No tracer mass in this snapshot; weight='normalized' needs some.")
        channels = paint_multires(gasdev, psml, [gasm, gasm * gasjet], (imsize, imsize), nproc=8)
        pix_kpc = lbox * units_from_header(f).length / KPC_IN_CM / imsize
        channels[1] /= mass_tracer * pix_kpc ** 2
    else:
        raise NotImplementedError(f"weight {weight!r} not supported")
    return channels

def get_channel_shock(file, center, lbox, slab_width=None, shockcolumn=-1,
                           imsize=2000, smlfac=1.0, orientation='xy', coords_override=None):
    """
    Get channels of the mach number in shock regions
    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length) 
           slab_width (float, projection depth, default is lbox)
           shockcolumn (int, if shock tracer is a vector, which column to use, default is -1, the last column)
           imsize (int, image size, default is 2000)  
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           coords_override ((N,3) array, optional): pre-rotated PartType0 coords used
               for the slab/projection cut instead of the raw Coordinates field.
               Pass disk-aligned coords for face-on/edge-on views.
    Output: channels (1, imsize, imsize), channels[0]: mach number
    """
    if slab_width is None:
        slab_width = lbox
    
    part = h5py.File(file,'r')['PartType0']
    mask, gaspos= cut(part, center, lbox, slab_width, orientation,
                      coords_override=coords_override)
    
    gasm = part['Masses'][:][mask]
    gasvol = gasm / part['Density'][:][mask]
    gassl = smlfac * (gasvol ** (1/3))
    
    gasshock = part['Machnumber'][:][mask]
    if len(gasshock.shape) > 1:
        gasshock = gasshock[:,shockcolumn] 
    gasshock[gasshock < 1e-20] = 1e-20 # avoid log(0)
    
    p_resolution = lbox / imsize
    psml = gassl / p_resolution
    psml[psml < 1] = 1
    
    #---------------------------------------
    gasdev = pos2device(gaspos,lbox, slab_width, imsize,orientation) 
    channels = paint_multires(gasdev, psml, [gasshock], (imsize, imsize), nproc=8)
    return channels

def get_channel_soundspeed(file,center, lbox, slab_width=None, sscolumn=-1,
                           imsize=2000, smlfac=1.0, orientation='xy', coords_override=None):
    """
    Get channels of the sound speed
    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length) 
           slab_width (float, projection depth, default is lbox)
           sscolumn (int, if sound speed is a vector, which column to use, default is -1, the last column)
           imsize (int, image size, default is 2000)  
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           coords_override ((N,3) array, optional): pre-rotated PartType0 coords used
               for the slab/projection cut instead of the raw Coordinates field.
               Pass disk-aligned coords for face-on/edge-on views.
    Output: channels (1, imsize, imsize), channels[0]: sound speed
    """
    if slab_width is None:
        slab_width = lbox
    
    part = h5py.File(file,'r')
    mask,gaspos= cut(part['PartType0'],center,lbox,slab_width,orientation,
                     coords_override=coords_override)
    
    gasm = part['PartType0/Masses'][:][mask]
    gasvol = gasm / part['PartType0/Density'][:][mask]
    gassl = smlfac * (gasvol ** (1/3))
    
    gassoundspeed= get_soundspeed(part, GAMMA)[mask]
    if len(gassoundspeed.shape) > 1:
        gassoundspeed = gassoundspeed[:, sscolumn]  
    gassoundspeed[gassoundspeed < 1e-5] = 1e-5 # avoid log(0)
    
    p_resolution = lbox / imsize
    psml = gassl / p_resolution
    psml[psml < 1] = 1
    
    #---------------------------------------
    gasdev = pos2device(gaspos,lbox, slab_width, imsize, orientation)
    channels = paint_multires(gasdev, psml, [gassoundspeed], (imsize, imsize), nproc=8)
    return channels


def get_channel_pressure(file, center, lbox, slab_width=None,
                         imsize=2000, smlfac=1.0, orientation='xy', coords_override=None):
    """
    Get channels of the gas density and mass weighted thermal pressure (cgs, dyn/cm^2)
    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length)
           slab_width (float, projection depth, default is lbox)
           imsize (int, image size, default is 2000)
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           coords_override ((N,3) array, optional): pre-rotated PartType0 coords used
               for the slab/projection cut instead of the raw Coordinates field.
               Pass disk-aligned coords for face-on/edge-on views.
    Output: channels (2, imsize, imsize), channels[0]: column mass, channels[1]: mass weighted thermal pressure
    """
    if slab_width is None:
        slab_width = lbox

    part = h5py.File(file, 'r')
    mask, gaspos = cut(part['PartType0'], center, lbox, slab_width, orientation,
                       coords_override=coords_override)

    gasm = part['PartType0/Masses'][:][mask]
    gasvol = gasm / part['PartType0/Density'][:][mask]
    gassl = smlfac * (gasvol ** (1 / 3))

    gaspressure = calculate_thermal_pressure(part)[mask]

    p_resolution = lbox / imsize
    psml = gassl / p_resolution
    psml[psml < 1] = 1

    gasdev = pos2device(gaspos, lbox, slab_width, imsize, orientation)
    channels = paint_multires(gasdev, psml, [gasm, gasm * gaspressure], (imsize, imsize), nproc=8)
    channels[1] /= channels[0]

    return channels



def get_channel_ram_pressure(file, center, lbox, slab_width=None,
                         imsize=2000, smlfac=1.0, orientation='xy', coords_override=None):
    """
    Get channels of the gas density and mass weighted thermal pressure (cgs, dyn/cm^2)
    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length)
           slab_width (float, projection depth, default is lbox)
           imsize (int, image size, default is 2000)
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           coords_override ((N,3) array, optional): pre-rotated PartType0 coords used
               for the slab/projection cut instead of the raw Coordinates field.
               Pass disk-aligned coords for face-on/edge-on views.
    Output: channels (2, imsize, imsize), channels[0]: column mass, channels[1]: mass weighted thermal pressure
    """
    if slab_width is None:
        slab_width = lbox

    part = h5py.File(file, 'r')
    mask, gaspos = cut(part['PartType0'], center, lbox, slab_width, orientation,
                       coords_override=coords_override)

    gasm = part['PartType0/Masses'][:][mask]
    gasvol = gasm / part['PartType0/Density'][:][mask]
    gassl = smlfac * (gasvol ** (1 / 3))

    gaspressure = calculate_ram_pressure(part)[mask]

    p_resolution = lbox / imsize
    psml = gassl / p_resolution
    psml[psml < 1] = 1

    gasdev = pos2device(gaspos, lbox, slab_width, imsize, orientation)
    channels = paint_multires(gasdev, psml, [gasm, gasm * gaspressure], (imsize, imsize), nproc=8)
    channels[1] /= channels[0]

    return channels

def get_channel_sigma_velocity(file, center, lbox, slab_width=None,
                               imsize=2000, smlfac=1.0, orientation='xy',
                               weight='density_square'):
    """
    Get channels of the line-of-sight velocity dispersion (km/s), computed
    pixel-wise via second-moment painting:
        <v>   = Sum(w v) / Sum(w)
        sigma = sqrt(Sum(w v^2)/Sum(w) - <v>^2)
    The line-of-sight component is the axis perpendicular to the orientation:
        'xy' -> vz, 'xz' -> vy, 'yz' -> vx.

    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length)
           slab_width (float, projection depth, default is lbox)
           imsize (int, image size, default is 2000)
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           weight (string, 'mass' or 'density_square', default 'density_square')
    Output: channels (2, imsize, imsize), channels[0]: column weight, channels[1]: sigma_v in km/s
    """
    if slab_width is None:
        slab_width = lbox

    snap = h5py.File(file, 'r')
    part = snap['PartType0']
    mask, gaspos = cut(part, center, lbox, slab_width, orientation)

    gasm = part['Masses'][:][mask]
    gasdens = part['Density'][:][mask]
    gasvol = gasm / gasdens
    gassl = smlfac * (gasvol ** (1 / 3))

    vx, vy, vz = part['Velocities'][:].T
    if orientation == 'xy':
        v_los = vz[mask]
    elif orientation == 'xz':
        v_los = vy[mask]
    elif orientation == 'yz':
        v_los = vx[mask]
    else:
        raise ValueError(f"orientation must be 'xy','xz','yz', got {orientation!r}")

    v_los = v_los * units_from_header(snap).velocity / 1e5

    if weight == 'mass':
        w = gasm
    elif weight == 'density_square':
        w = gasdens * gasdens
    else:
        raise NotImplementedError(f"weight {weight!r} not supported")

    p_resolution = lbox / imsize
    psml = gassl / p_resolution
    psml[psml < 1] = 1

    gasdev = pos2device(gaspos, lbox, slab_width, imsize, orientation)
    chan = paint_multires(gasdev, psml,
                         [w, w * v_los, w * v_los * v_los],
                         (imsize, imsize), nproc=8)

    sumw = chan[0]
    nz = sumw > 0
    mean_v = np.zeros_like(sumw)
    mean_v2 = np.zeros_like(sumw)
    mean_v[nz] = chan[1][nz] / sumw[nz]
    mean_v2[nz] = chan[2][nz] / sumw[nz]
    sigma2 = mean_v2 - mean_v * mean_v
    sigma2[sigma2 < 0] = 0  # numerical noise
    sigma = np.sqrt(sigma2)

    channels = np.zeros((2, imsize, imsize), dtype=chan.dtype)
    channels[0] = sumw
    channels[1] = sigma
    return channels


def _coarse_v_los_moments(file, center, lbox, slab_width=None,
                          coarse_size=None, orientation='xy',
                          weight='density_square', temp_max=None):
    """
    Internal helper: per-bin weighted (sum_w, mean_v_los, sigma_v_los) for a
    coarse-grid binning of slab gas. Output arrays are already transposed to
    the imshow convention (row=y, col=x with origin='lower'); empty bins
    (sum_w==0) have mean_v=sigma=0.

    For orientation='yz' the rows are additionally flipped so that these maps
    share the row direction of the SPH-painted channels; see the note at the
    end of this function.
    """
    if slab_width is None:
        slab_width = lbox
    if coarse_size is None or coarse_size <= 0:
        raise ValueError("coarse_size (>0, in box units) is required")

    n_bins = max(1, int(round(lbox / coarse_size)))

    snap = h5py.File(file, 'r')
    part = snap['PartType0']
    mask, gaspos = cut(part, center, lbox, slab_width, orientation)

    gasm = part['Masses'][:][mask]
    gasdens = part['Density'][:][mask]

    vx, vy, vz = part['Velocities'][:].T
    if orientation == 'xy':
        v_los = vz[mask]
        d1, d2 = 0, 1
    elif orientation == 'xz':
        v_los = vy[mask]
        d1, d2 = 0, 2
    elif orientation == 'yz':
        v_los = vx[mask]
        d1, d2 = 1, 2
    else:
        raise ValueError(f"orientation must be 'xy','xz','yz', got {orientation!r}")

    v_los = v_los * units_from_header(snap).velocity / 1e5

    if temp_max is not None:
        tmask = get_temp(snap)[mask] < temp_max
        gasm = gasm[tmask]
        gasdens = gasdens[tmask]
        v_los = v_los[tmask]
        gaspos = gaspos[tmask]

    if weight == 'mass':
        w = gasm
    elif weight == 'density_square':
        w = gasdens * gasdens
    else:
        raise NotImplementedError(f"weight {weight!r} not supported")

    x = gaspos[:, d1]
    y = gaspos[:, d2]
    edges = np.linspace(-0.5 * lbox, 0.5 * lbox, n_bins + 1)

    sum_w,   _, _ = np.histogram2d(x, y, bins=[edges, edges], weights=w)
    sum_wv,  _, _ = np.histogram2d(x, y, bins=[edges, edges], weights=w * v_los)
    sum_wv2, _, _ = np.histogram2d(x, y, bins=[edges, edges], weights=w * v_los * v_los)

    nz = sum_w > 0
    mean_v  = np.zeros_like(sum_w)
    mean_v2 = np.zeros_like(sum_w)
    mean_v[nz]  = sum_wv[nz]  / sum_w[nz]
    mean_v2[nz] = sum_wv2[nz] / sum_w[nz]
    sigma2 = mean_v2 - mean_v * mean_v
    sigma2[sigma2 < 0] = 0
    sigma = np.sqrt(sigma2)

    sum_w, mean_v, sigma = sum_w.T, mean_v.T, sigma.T

    # Match the row direction of the SPH-painted channels. Those go through
    # pos2device, whose paint axis 0 is the camera "side" vector; for 'yz'
    # camera.lookat((slab_width,0,0),(0,0,0),(0,1,0)) gives
    #     side = dir x up = (-1,0,0) x (0,1,0) = (0,0,-1) = -z,
    # so painted 'yz' maps run rows along -z (z downward), whereas the
    # histogram binning above runs them along +z. Without this flip any
    # painted overlay on a coarse 'yz' map (jet contour, rhotemp background)
    # comes out mirrored vertically. 'xy' and 'xz' already agree.
    if orientation == 'yz':
        sum_w = sum_w[::-1, :]
        mean_v = mean_v[::-1, :]
        sigma = sigma[::-1, :]

    return n_bins, sum_w, mean_v, sigma


def get_channel_sigma_velocity_coarse(file, center, lbox, slab_width=None,
                                      coarse_size=None, orientation='xy',
                                      weight='density_square', temp_max=None):
    """
    Coarse-grained line-of-sight velocity dispersion (km/s).

    Particles in the slab are binned into n_bins x n_bins cells in the projected
    plane, where n_bins = max(1, round(lbox / coarse_size)). Per bin, a weighted
    standard deviation of the line-of-sight velocity is computed:
        <v>   = Sum(w v) / Sum(w)
        sigma = sqrt(Sum(w v^2)/Sum(w) - <v>^2)
    Unlike get_channel_sigma_velocity (SPH-painted second moment), this measures
    actual particle-to-particle dispersion within each cell, which is what you
    want when a single kernel covers a single pixel and the painted dispersion
    collapses to the v_los field.

    Input: file (filename), center (3-vec), lbox (box length, same units as
           Coordinates), slab_width (LOS depth, default lbox), coarse_size
           (cell edge in box units, REQUIRED), orientation ('xy'|'xz'|'yz'),
           weight ('mass' or 'density_square'),
           temp_max (optional, K): if set, restrict to cells with T < temp_max
           (e.g. TEMP_HOT_MIN = 10**4.4 K for warm+cold gas only).
    Output: channels (2, n_bins, n_bins): channels[0] = sum of weights per bin,
            channels[1] = sigma_v in km/s.
    """
    n_bins, sum_w, _, sigma = _coarse_v_los_moments(
        file, center, lbox, slab_width=slab_width, coarse_size=coarse_size,
        orientation=orientation, weight=weight, temp_max=temp_max)
    channels = np.zeros((2, n_bins, n_bins), dtype=sum_w.dtype)
    channels[0] = sum_w
    channels[1] = sigma
    return channels


def get_channel_v_los_coarse(file, center, lbox, slab_width=None,
                             coarse_size=None, orientation='xy',
                             weight='density_square', temp_max=None):
    """
    Coarse-grained weighted line-of-sight mean velocity (km/s).

    Same binning, weighting, and optional temperature mask as
    get_channel_sigma_velocity_coarse, but returns the first moment
    <v_los> = Sum(w v) / Sum(w) (signed) instead of the dispersion.
    Sign convention follows v_los = +z (for orientation='xy'), +y ('xz'),
    or +x ('yz') in simulation velocity units, in km/s.

    Output: channels (2, n_bins, n_bins): channels[0] = sum of weights per bin,
            channels[1] = mean_v_los in km/s (0 in empty bins).
    """
    n_bins, sum_w, mean_v, _ = _coarse_v_los_moments(
        file, center, lbox, slab_width=slab_width, coarse_size=coarse_size,
        orientation=orientation, weight=weight, temp_max=temp_max)
    channels = np.zeros((2, n_bins, n_bins), dtype=sum_w.dtype)
    channels[0] = sum_w
    channels[1] = mean_v
    return channels


def get_channel_sfr(file, center, lbox, slab_width=None, sfrcolumn=-1,
                    imsize=2000, smlfac=1.0, orientation='xy', weight='sfr',
                    coords_override=None):
    """
    Get channels of the star formation rate (SFR)
    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length) 
           slab_width (float, projection depth, default is lbox)
           jetcolumn (int, if jet tracer is a vector, which column to use, default is -1, the last column)
           imsize (int, image size, default is 2000)  
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           weight (string, 'mass' or 'sfr', default is 'sfr', whether to return mass weighted jet tracer or just jet tracer)
           coords_override ((N,3) array, optional): pre-rotated PartType0 coords used
               for the slab/projection cut instead of the raw Coordinates field.
               Pass disk-aligned coords for face-on/edge-on views.
    Output: channels (2, imsize, imsize), channels[0]: column density, channels[1]: weighted sfr
    """
    if slab_width is None:
        slab_width = lbox
    
    part = h5py.File(file,'r')['PartType0']
    mask, gaspos= cut(part, center, lbox, slab_width, orientation,
                      coords_override=coords_override)
    
    gasm = part['Masses'][:][mask]
    gasvol = gasm / part['Density'][:][mask]
    gassl = smlfac * (gasvol ** (1/3))
    
    gassfr = part['StarFormationRate'][:][mask]
    if len(gassfr.shape) > 1:
        gassfr = gassfr[:, sfrcolumn]    
    gassfr[gassfr < 1e-20] = 1e-20  # avoid log(0)
        
    p_resolution = lbox / imsize
    psml = gassl / p_resolution
    psml[psml < 1] = 1
    
    #---------------------------------------
    gasdev = pos2device(gaspos,lbox,slab_width,imsize,orientation) 
    if weight=='mass':
        channels = paint_multires(gasdev, psml, [gasm, gasm * gassfr], (imsize, imsize), nproc=8)    
        channels[1] /= channels[0]
    elif weight=='sfr':
        channels = paint_multires(gasdev, psml, [gasm, gassfr], (imsize, imsize), nproc=8)
    else:
        raise NotImplementedError
    return channels



def get_channel_random(file, mask_random, center, lbox, slab_width=None,
                           imsize=2000, smlfac=1.0, orientation='xy', weight='mass',
                           coords_override=None):
    """
    Get channels of a random mask
    Input: file (filename, including directory)
           mask_random (boolean array, same length as number of gas particles, True for particles to include)
           center (3-vector, center of the box)
           lbox (float, box length) 
           slab_width (float, projection depth, default is lbox)
           jetcolumn (int, if jet tracer is a vector, which column to use, default is -1, the last column)
           imsize (int, image size, default is 2000)  
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           weight (string, 'mass' or 'sfr', default is 'sfr', whether to return mass weighted jet tracer or just jet tracer)
           coords_override ((N,3) array, optional): pre-rotated PartType0 coords used
               for the slab/projection cut instead of the raw Coordinates field.
               Pass disk-aligned coords for face-on/edge-on views.
    Output: channels (2, imsize, imsize), channels[0]: column density, channels[1]: weighted sfr
    """
    if slab_width is None:
        slab_width = lbox
    
    part = h5py.File(file,'r')['PartType0']
    mask, gaspos= cut(part, center, lbox, slab_width, orientation,
                      coords_override=coords_override)
    
    gasm = part['Masses'][:][mask]
    gasvol = gasm / part['Density'][:][mask]
    gassl = smlfac * (gasvol ** (1/3))
    
    gas_random = np.ones_like(part['Masses'][:])
    gas_random[mask_random] = 1e-20

    gas_random_cut = gas_random[mask]
        
    p_resolution = lbox / imsize
    psml = gassl / p_resolution
    psml[psml < 1] = 1
    
    #---------------------------------------
    gasdev = pos2device(gaspos,lbox,slab_width,imsize,orientation) 
    if weight=='mass':
        channels = paint_multires(gasdev, psml, [gasm, gasm * gas_random_cut], (imsize, imsize), nproc=8)    
        channels[1] /= channels[0]
    elif weight==None:
        channels = paint_multires(gasdev, psml, [gasm, gas_random_cut], (imsize, imsize), nproc=8)     
    else:
        raise NotImplementedError
    return channels



def get_channel_stars(file, center, lbox, slab_width=None,
                           imsize=2000, smlfac=1.0, orientation='xy', weight='mass', age_cut=False):
    """
    Get channels of stars
    Input: file (filename, including directory, snapshot has to include star particles)
           center (3-vector, center of the box)
           lbox (float, box length) 
           slab_width (float, projection depth, default is lbox)
           jetcolumn (int, if jet tracer is a vector, which column to use, default is -1, the last column)
           imsize (int, image size, default is 2000)  
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           weight (string, 'mass' or 'sfr', default is 'sfr', whether to return mass weighted jet tracer or just jet tracer)
           age_cut (boolean, whether to only include stars formed within the last 1 Myr)
    Output: coordinates (2, N), mass(N), where N is the number of star particles in the slab
    """
    if slab_width is None:
        slab_width = lbox
    
    part = h5py.File(file,'r')
    mask, gaspos= cut(part['PartType4'], center, lbox, slab_width, orientation)

    if age_cut == True:
        current_time = part['Header'].attrs['Time']
        sf_time = part['PartType4/GFM_StellarFormationTime'][:]
        add_mask = current_time - sf_time < 1
        mask_new = mask & add_mask
        mask = mask_new
    
    mass = part['PartType4/Masses'][:][mask]

    x, y, z = part['PartType4/Coordinates'][mask].T
    if orientation == 'xy':
        coords = [x, y]
    if orientation == 'yz':
        coords = [y, z]
    if orientation == 'xz':
        coords = [y, z]

    return coords, mass


def get_channel_coolingtime(file, center, lbox, slab_width=None, cooltimecolumn=-1,
                    imsize=2000, smlfac=1.0, orientation='xy', weight='none', postprocessing=False,
                    coords_override=None):
    """
    Get channels of the star formation rate (SFR)
    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length) 
           slab_width (float, projection depth, default is lbox)
           jetcolumn (int, if jet tracer is a vector, which column to use, default is -1, the last column)
           imsize (int, image size, default is 2000)  
           smlfac (float, smoothing length factor, default is 1.0)
           orientation (string, projection of 'xy','yz','xz', default is 'xy')
           weight (string, 'mass' or 'sfr', default is 'sfr', whether to return mass weighted jet tracer or just jet tracer)
           coords_override ((N,3) array, optional): pre-rotated PartType0 coords used
               for the slab/projection cut instead of the raw Coordinates field.
               Pass disk-aligned coords for face-on/edge-on views.
    Output: channels (2, imsize, imsize), channels[0]: column density, channels[1]: weighted sfr
    """
    if slab_width is None:
        slab_width = lbox
    
    part = h5py.File(file,'r')
    mask, gaspos= cut(part['PartType0'], center, lbox, slab_width, orientation,
                      coords_override=coords_override)
    
    gasm = part['PartType0/Masses'][:][mask]
    gasvol = gasm / part['PartType0/Density'][:][mask]
    gassl = smlfac * (gasvol ** (1/3))

    if postprocessing == False:
        cool_rate = part['PartType0/CoolingRate'][:][mask] * unit_time_in_megayr
        cool_rate[cool_rate == 0] = 1e-20
        gascooltime = part['PartType0/InternalEnergy'][:][mask] / cool_rate
    elif postprocessing == True:
        gascooltime = calculate_gas_tcool(get_temp(part, GAMMA)[mask],  
                    part['PartType0/Density'][mask], 
                    np.zeros_like(part['PartType0/Density'][mask]), Z_a=0, cap=True)
    
    if len(gascooltime.shape) > 1:
        gascooltime = gascooltime[:, cooltimecolumn]    
    gascooltime[gascooltime< 1e-20] = 1e-20  # avoid log(0)
        
    p_resolution = lbox / imsize
    psml = gassl / p_resolution
    psml[psml < 1] = 1
    
    #---------------------------------------
    gasdev = pos2device(gaspos,lbox,slab_width,imsize,orientation) 
    if weight=='mass':
        channels = paint_multires(gasdev, psml, [gasm, gasm * gascooltime], (imsize, imsize), nproc=8)    
        channels[1] /= channels[0]
    elif weight=='none':
        channels = paint_multires(gasdev, psml, [gasm, gascooltime], (imsize, imsize), nproc=8)
    else:
        raise NotImplementedError
    return channels