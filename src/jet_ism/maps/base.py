from PIL import Image
from natsort import natsorted
import glob

import sys    # needed for exit codes\
import numpy as np    # scientific computing package
import pandas as pd
import scipy as scp
import h5py    # hdf5 format
from pathlib import Path
from .. import (unit_velocity, unit_time_in_megayr, PROTONMASS, BOLTZMANN, mu, GAMMA, ZSUN, get_time_from_snap, rho_to_numdensity, weighted_std)

import matplotlib.pyplot as plt    ## plot stuff
from matplotlib import animation
import matplotlib as mpl

from matplotlib.colors import ListedColormap,colorConverter
from matplotlib.collections import LineCollection
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
import matplotlib.font_manager as fm

from gaepsi2 import painter
from gaepsi2 import color
from gaepsi2 import camera
from .colormaps import ECLIPSE, EMBER, sub_colormap

""" customize color maps """

class MplColorHelper:
    """
    Helper class to use matplotlib colormaps in PyQt4.
    """
    def __init__(self, cmap_name, start_val, stop_val):
        self.cmap_name = cmap_name
        self.cmap = plt.get_cmap(cmap_name)
        self.norm = mpl.colors.Normalize(vmin=start_val, vmax=stop_val)
        self.scalarMap = mpl.cm.ScalarMappable(norm=self.norm, cmap=self.cmap)

    def get_rgb(self, val):
        return self.scalarMap.to_rgba(val)
    
def make_colormap(cmap_name):
    """
    Make a colormap for yt from a matplotlib colormap.
    """
    y = np.linspace(0,1,100)
    COL = MplColorHelper(cmap_name, 0, 1)
    x = COL.get_rgb(y)
    return color.Colormap(x[:,0:3])


jetmap = make_colormap('plasma')
shockmap = make_colormap('autumn')
# ember, not rainbow: see the note in colormaps.py. The random-mask maps kept
# rainbow so their appearance is unchanged.
sfrmap = sub_colormap(EMBER)
randommap = make_colormap('rainbow')
velmap = make_colormap('coolwarm')
# CMasher's eclipse, vendored in colormaps.py. The two-channel maps use the
# colormap for the field and the pixel brightness for the column density, so the
# near-black bottom of the ramp gets darkened a second time in diffuse gas and
# disappears; METALMAP_START drops that part. 0.0 = the full ramp.
METALMAP_START = 0.25
metalmap = sub_colormap(ECLIPSE, start=METALMAP_START)


FloatType = np.float64
IntType = np.int32

""" image transformations """

def overlap(img1, img2, thr=0):
    """
    overlap img2 onto img1, img2 is transparent in the region of black
    """
    assert (img1.shape == img2.shape)
    
    c2 = np.sum(img2[:,:,0:3],axis=-1)
    img1_ = img1.copy()
    img2_ = img2.copy()
    img1_[c2>thr] = np.array([0,0,0,0])
    img2_[c2<=thr] = np.array([0,0,0,0])
    
    return (img1_ + img2_)

def blend_channel(colorRGBA1, colorRGBA2):
    """
    blend RGB channels by weight of alpha
    """
    assert (colorRGBA1.shape == colorRGBA2.shape)
    
    result = np.zeros_like(colorRGBA1)  
    result[:,:,3] = 255 - ((255 - colorRGBA1[:,:,3]) * (255 - colorRGBA2[:,:,3]) / 255) # alpha
#     print ("alpha:",np.average(result[:,:,3]))
    
    w1 = (255 - colorRGBA2[:,:,3])/255
    w2 = (colorRGBA2[:,:,3])/255
    result[:,:,0] = np.multiply(colorRGBA1[:,:,0],w1)  + np.multiply(colorRGBA2[:,:,0],w2)
    result[:,:,1] = np.multiply(colorRGBA1[:,:,1],w1)  + np.multiply(colorRGBA2[:,:,1],w2)
    result[:,:,2] = np.multiply(colorRGBA1[:,:,2],w1)  + np.multiply(colorRGBA2[:,:,2],w2)
    
    return result

def overlay(img1,img2,x):
    """
    x is the weight of the img2 pixel, will squash x by sigmoid, as the alpha of img2
    """
    c = np.uint(255*(1/(1+np.exp(-1*x)) ** 0.5))
    img1_ = img1.copy()
    img2_ = img2.copy()

    img2_[:,:,3] = 0
    img2_[:,:,3] += np.uint8(c)

    img3 = blend_channel(img1_,img2_)
    
    return img3

def cut(part, center, lbox, slab_width, orientation, coords_override=None):
    """
    take the entire snapshot and cut a slab from specified projection

    Parameters
    ----------
    part: h5py.File(file,'r')['PartType0']
    center: numpy array, center of the chunk
    lbox: box length
    slab_width: projection depth
    orientation: projection of 'xy','yz','xz'
    coords_override: (N,3) array of coordinates to use instead of part['Coordinates'],
        e.g. disk-aligned coords pre-rotated by the caller. Must have one row per
        cell in `part`. Default None (use raw Coordinates).

    Returns
    -------
    mask and relative position to the center
    """
    if coords_override is None:
        ppos = np.float32(part['Coordinates'][:]) # non-periodic, fresh read: safe to shift in place
    else:
        # copy: np.float32() on an already-float32 array returns a view, and the
        # caller reuses coords_override across several cut() calls
        ppos = np.array(coords_override, dtype=np.float32)
    ppos -= center
    
    if orientation == 'xy':
        d1, d2, d3 = 0, 1, 2
    if orientation == 'yz':
        d1, d2, d3 = 1, 2, 0
    if orientation == 'xz':
        d1, d2, d3 = 0, 2, 1
    
    mask = np.abs(ppos[:,d1]) < 0.5 * lbox
    mask &= np.abs(ppos[:,d2]) < 0.5 * lbox
    mask &= np.abs(ppos[:,d3]) < 0.5 * slab_width

    return mask, ppos[mask]

MAXSML = 59.0  # gaepsi2 abandons its SPH kernel at sml >= 60 px


def paint_multires(pos, sml, data, shape, mask=None, nproc=8, maxsml=MAXSML):
    """
    Drop-in replacement for gaepsi2.painter.paint that keeps the SPH kernel
    for cells of any size.

    gaepsi2 only evaluates its cubic-spline kernel while sml < 60 pixels. Above
    that it silently falls back to a flat top-hat: the cell's weight spread
    uniformly over a (2*sml+1)^2 pixel square. In wide-field or thick-slab maps
    the coarse low-density cells cross that limit and show up as hard-edged
    squares tiled over the smooth ISM.

    Here those cells are instead painted with the same smooth kernel on a
    grid coarsened by 2**k, chosen per cell so sml/2**k stays under the limit,
    and the result is resampled back. Per-channel sums are preserved, so
    column densities and mass-weighted quantities are unchanged.

    Parameters match painter.paint, except `nproc` replaces its `np`.
    """
    imsize = shape[0]
    out = np.zeros((len(data),) + tuple(shape), dtype='f8')

    level = np.zeros(len(sml), dtype=int)
    big = sml > maxsml
    level[big] = np.ceil(np.log2(sml[big] / maxsml)).astype(int)

    for k in range(level.max() + 1):
        sel = level == k
        if mask is not None:
            sel &= mask
        if not sel.any():
            continue
        f = 2 ** k
        csize = int(np.ceil(imsize / f))

        cpos = np.array(pos[sel], dtype='f4')
        cpos[:, :2] /= f
        csml = np.array(sml[sel] / f, dtype='f4')
        csml[csml < 1] = 1

        chan = painter.paint(cpos, csml, [np.asarray(d)[sel] for d in data],
                             (csize, csize), np=nproc)
        if f > 1:
            # replicate each coarse pixel over f x f fine pixels, conserving the sum
            chan = np.repeat(np.repeat(chan, f, axis=1), f, axis=2)
            chan = chan[:, :imsize, :imsize] / (f * f)
        out += chan

    return out


def pos2device(ppos, lbox, slab_width, imsize, orientation):
    """
    transfer cartesian position to device coordinates
    
    Parameters
    ----------
    ppos: (N,3), particle position centered at [0, 0, 0]
    lbox: box length
    slab_width: projection depth
    orientation: projection of 'xy','yz','xz'
    imsize: Npixel of the image
    
    Returns
    particle position in device coordinates
    """    
    lgt = 0.5 * lbox
    mpers = camera.ortho(-slab_width, slab_width, (-lgt, lgt, -lgt, lgt))  # (near,far,(left,right,top,bottom)),return 4*4 projectionmatrix
    
    if orientation == 'xy':
        mmv = camera.lookat((0, 0, -slab_width), (0, 0, 0), (1, 0, 0)) # (position of camera, focal point, up direction)
    if orientation == 'yz':
        mmv = camera.lookat((slab_width, 0, 0), (0, 0, 0),(0, 1, 0)) # (position of camera, focal point, up direction)
    if orientation == 'xz':
        mmv = camera.lookat((0, slab_width, 0), (0, 0, 0), (1, 0, 0)) # (position of camera, focal point, up direction)
        
    pos2d = camera.apply(camera.matrix(mpers, mmv), ppos) # apply a camera matrix to data coordinates, return position in clip coordinate
    posdev = camera.todevice(pos2d, extent=(imsize, imsize)) # Convert clipping coordinate to device coordinate

    return posdev


PC_IN_CM = 3.085678e18
KPC_IN_CM = 3.085678e21
MSUN_IN_G = 1.989e33


def surface_density_factor(unit_length_cm, unit_mass_g, lbox, imsize):
    """
    Factor converting a painted mass channel to a surface density in Msun/pc^2.

    The channel builders (`get_channel_gas_rhotemp` and friends) paint particle
    *mass* onto the grid, so channels[0] is mass per pixel in code mass units --
    it sums to the mass in the slab and therefore scales as 1/imsize^2. Dividing
    by the physical pixel area removes that dependence and gives a real column
    density that can be compared between panels, between figures painted at
    different imsize, and against published values.

        sigma_Msun_pc2 = channels[0] * surface_density_factor(...)

    `lbox` is in code length units, matching the channel builders. No Hubble or
    scale-factor correction is applied: lengths stay on the same footing as the
    scalebar, which is exact for the non-cosmological runs (h = 1, a = 1). For a
    snapshot with h != 1 the result is per comoving (pc/h)^2, so callers should
    say so or correct both lengths and masses themselves.
    """
    pix_pc = (lbox * unit_length_cm / PC_IN_CM) / imsize
    return (unit_mass_g / MSUN_IN_G) / pix_pc ** 2


def sfr_surface_density_factor(unit_length_cm, lbox, imsize):
    """
    Factor converting a painted SFR channel to a surface density in
    Msun/yr/kpc^2 -- the Kennicutt-Schmidt quantity.

    get_channel_sfr with weight='sfr' paints each cell's StarFormationRate
    (already Msun/yr in AREPO output) without dividing, so channels[1] is SFR
    *per pixel*: it sums to the SFR in the slab and so depends on imsize.
    Dividing by the physical pixel area gives a real surface density that can be
    compared between panels and against published K-S relations.

        sigma_sfr = channels[1] * sfr_surface_density_factor(...)

    Caveat: the peak of the resulting map is resolution limited, because the
    painter clamps the smoothing length at one pixel. In the SMUGGLE runs the
    star-forming cells are ~7 pc across, so at any practical imsize they land in
    a single pixel and the brightest pixels keep climbing as imsize grows (a
    factor ~30 in peak between imsize 125 and 2000 over a 30 kpc box). The bulk
    of the map is stable -- the 99th percentile moves by under a factor 2 over
    that same range -- so read the colours, not the maximum.

    `lbox` is in code length units, matching the channel builders. As in
    surface_density_factor, no Hubble or scale-factor correction is applied.
    """
    pix_kpc = (lbox * unit_length_cm / KPC_IN_CM) / imsize
    return 1.0 / pix_kpc ** 2


# How a 3-vector maps onto a painted map's displayed axes: (index, sign) for the
# horizontal and vertical data axes, plus the depth axis. Measured directly from
# pos2device rather than assumed -- note 'yz' runs its vertical axis along -z
# (gaepsi2's camera side vector), so anything drawn over a 'yz' map must flip its
# z component or it will be mirrored against the image.
PROJ_AXES = {
    'xy': ((0, 1.0), (1, 1.0), 2),
    'yz': ((1, 1.0), (2, -1.0), 0),
    'xz': ((0, 1.0), (2, 1.0), 1),
}


def project_vector(vec, orientation):
    """
    Project a 3-vector onto the (x, y) data axes of a map painted with this
    orientation. Returns (dx, dy) in the same units as vec.
    """
    (ih, sh), (iv, sv), _ = PROJ_AXES[orientation]
    return sh * float(vec[ih]), sv * float(vec[iv])


SHOWBAR_OPTIONS = ('bottom', 'right', 'none', 'blank')


def _check_showbar(showbar):
    """showbar must be one of: 'bottom', 'right', 'none', 'blank'."""
    if showbar not in SHOWBAR_OPTIONS:
        raise ValueError(
            f"showbar must be one of {SHOWBAR_OPTIONS}, got {showbar!r}"
        )
    return showbar


def _nice_scalebar_size(lbox):
    """Return a nice round number ~10% of lbox for use as scalebar size."""
    target = lbox / 10
    exp = np.floor(np.log10(target))
    frac = target / 10 ** exp
    for nice in [1, 2, 5, 10]:
        if frac <= nice:
            return nice * 10 ** exp
    return 10 * 10 ** exp


def add_scalebar(ax, lbox, size=None, label=None, color='white', loc='lower center',
                 fontsize=12):
    """
    Add an AnchoredSizeBar to ax. Auto-picks a nice size ~10% of lbox if size is None.
    label defaults to the numeric value of size (no unit suffix).
    """
    size = size if size is not None else _nice_scalebar_size(lbox)
    label = label if label is not None else f'{size:g}'
    bar = AnchoredSizeBar(ax.transData, size, label, loc,
                          pad=0.2, color=color, frameon=False,
                          size_vertical=size / 100,
                          fontproperties=fm.FontProperties(size=fontsize), sep=3)
    ax.add_artist(bar)
    return bar
