import gadget
from gadget.simulation import Simulation
import h5py
from jet_ism import *
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib import colors as mpl_colors
from collections import namedtuple

from gaepsi2 import color
from .base import _check_showbar, _nice_scalebar_size, add_scalebar, cut, jetmap, shockmap, velmap, overlay
from ..gas.general import get_temp, calculate_thermal_pressure
from scipy.spatial import cKDTree, Voronoi



def plot_density(ax, fn, fac=1.0, t0=0.0, velocity=True, inj_region=True, vmin=1e-4, vmax=1e3):
    """
    Plot density distribution in a slice with velocity vectors
    Input: ax (matplotlib axis where you want to plot), 
           fn (filename), 
           fac (factor for a box size; default is 1), 
           t0 (absolute time of the first snapshot to calculate relative time of the current snapshot)
    Output: none
    
    """
    sn = Simulation(fn)

    part = h5py.File(fn, 'r')
    numdensity = part['PartType0/Density'][:] * rho_to_numdensity
    fontprop = fm.FontProperties(size=12)

    box = np.array([fac * sn.header.BoxSize,fac * sn.header.BoxSize] )
    center = np.array( [0.5 * sn.header.BoxSize, 0.5 * sn.header.BoxSize, 0.5 * sn.header.BoxSize] )

    sn.plot_Aslice(numdensity, log=True,  axes=ax, box=box, center=center, vmin=vmin, vmax=vmax, 
        cblabel=r'density [cm$^{-3}$]', cmap='coolwarm_r')
    
    ax.set_title(get_time_title(part, t0))

    #---------
    xx = np.linspace(center[0]-0.5*box[0], center[0]+0.5*box[0], 25)
    yy = np.linspace(center[1]-0.5*box[1], center[1]+0.5*box[1], 25)

    meshgridx, meshgridy = np.meshgrid(xx, yy)

    if inj_region == True:
        circle1 = plt.Circle((1000, 1000), 90, color='whitesmoke', fill=False, linewidth=2)
        circle2 = plt.Circle((1000, 1000), 30, color='whitesmoke', fill=False, linewidth=2, ls='--')
        
        ax.add_patch(circle1)
        ax.add_patch(circle2)
    
    if velocity ==True:
        slicex = sn.get_Aslice(sn.part0.Velocities[:,0], res=25, box = box, center = center)
        slicey = sn.get_Aslice(sn.part0.Velocities[:,1], res=25, box = box, center = center)
        ax.quiver(meshgridx, meshgridy, slicex["grid"].T, slicey["grid"].T, zorder=1, color='w', scale_units='xy', scale=10)


        scalebar = AnchoredSizeBar(ax.transData,
                   200, '200 pc', 'lower center', 
                   pad=0.2,
                   color='white',
                   frameon=False,
                   size_vertical=1.5,
                   fontproperties=fontprop,
                   sep=3)
    ax.add_artist(scalebar)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.show()
    plt.close()


class slice_snapshot:
    """
    Slice snapshot class. Produces nearest-neighbor slice maps via
    inspector_gadget's get_Aslice (calcGrid.calcASlice C extension), rendered
    through jet_ism's gaepsi2 colormap stack so they compose with overlap_*
    projection maps from onepanel.
    Input: fn (filename, including directory)
    Example: snap = slice_snapshot(output_directory + 'snap_020.hdf5')
    """
    def __init__(self, fn):
        part = h5py.File(fn, 'r')
        self.fn = fn
        try:
            self.UnitLength = part['Header'].attrs['UnitLength_in_cm']
            self.UnitVelocity = part['Header'].attrs['UnitVelocity_in_cm_per_s']
            self.UnitMass = part['Header'].attrs['UnitMass_in_g']
        except KeyError:
            self.UnitLength = unit_length
            self.UnitVelocity = unit_velocity
            self.UnitMass = unit_mass

        self.UnitTime = self.UnitLength / self.UnitVelocity
        self.UnitDensity = self.UnitMass / (self.UnitLength ** 3)
        self.rho_to_numdensity = 1. * self.UnitDensity / (mu * PROTONMASS)
        self.redshift = float(part['Header'].attrs['Redshift'])
        if abs(self.redshift) < 1e-6:
            self.time = float(part['Header'].attrs['Time']) * self.UnitTime / megayear
        else:
            self.time = 0.0

        BoxSize = part['Header'].attrs['BoxSize']
        self.BoxSize = BoxSize
        self.center = get_center_vec(part)

    def _time_title(self, t0=0):
        if abs(self.redshift) < 1e-6:
            return r'$t=$%.2f Myr' % (self.time - t0)
        else:
            return r'$z=$%.4f' % self.redshift

    def _slice_field(self, field_values, lbox, imsize=2000, orientation='xy',
                     center=None, z_offset=0.0):
        """
        Compute a 2D nearest-neighbor slice of a per-PartType0 field via
        inspector_gadget Simulation.get_Aslice. Returns a (imsize, imsize) ndarray.

        Orientation note: get_Aslice returns grid indexed [i_axis0, i_axis1]
        (first axis listed -> rows). The gaepsi overlap_* maps render with
        the first slice axis on the *image horizontal* (so for 'xy' the
        simulation X runs left-right). We transpose here so the slice maps
        match that orientation.
        """
        sn = Simulation(self.fn)
        if center is None:
            slice_center = self.center.copy()
        else:
            slice_center = np.asarray(center, dtype=float).copy()
        axis_map = {'xy': [0, 1], 'xz': [0, 2], 'yz': [1, 2]}
        axes = axis_map[orientation]
        perp = 3 - axes[0] - axes[1]
        slice_center[perp] += z_offset
        box = np.array([lbox, lbox])
        result = sn.get_Aslice(field_values, res=imsize, box=box,
                               center=slice_center, axis=axes)
        return result['grid'].T

    def slice_temp(self, lbox, z_offset=0, imsize=2000, orientation='xy',
                   showbar='bottom', show=True, savefig_file=None, t0=0,
                   tmin=2.5, tmax=7.0, vmin=-5, vmax=0, center=None,
                   scalebar_size=None, scalebar_label=None):
        """
        plot temperature slice (true nearest-neighbor) on density+temp CoolWarm map

        Parameters
        ----------
        lbox: box length
        z_offset: offset along the perpendicular axis from center, default 0
        imsize: Npixel of the image
        orientation: projection of 'xy','yz','xz'
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show: whether to show the plot, boolean, default True
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        tmin, tmax: color range for the temperature in log10 K, default (2.5, 7.0)
        vmin, vmax: color range for the numdensity in log10 cm^-3, default (-5, 0)
        center: center of the box, default None (box center)
        """
        _check_showbar(showbar)
        if center is None:
            center = self.center
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        part = h5py.File(self.fn, 'r')
        gast = get_temp(part, GAMMA)
        gasn = part['PartType0/Density'][:] * self.rho_to_numdensity

        temp_grid = self._slice_field(gast, lbox, imsize=imsize, orientation=orientation,
                                      center=center, z_offset=z_offset)
        n_grid = self._slice_field(gasn, lbox, imsize=imsize, orientation=orientation,
                                   center=center, z_offset=z_offset)

        img1 = color.CoolWarm(color.NL(temp_grid, range=(tmin, tmax)),
                              color.NL(n_grid, range=(vmin, vmax)))

        density_array = 10 ** np.linspace(vmin, vmax, 100)
        temperature_array = 10 ** np.linspace(tmin, tmax, 100)
        Density_cmap, Temperature_cmap = np.meshgrid(density_array, temperature_array, indexing='ij')
        cmap_density_temperature = color.CoolWarm(color.NL(Temperature_cmap, range=(tmin, tmax)),
                                                  color.NL(Density_cmap, range=(vmin, vmax)))

        if showbar == 'bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            axes[0].imshow(img1, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cmap_density_temperature, extent=[tmin, tmax, vmin, vmax], aspect=0.32, origin='lower')
            axes[1].set_xlabel(r'log $T$ [K]', labelpad=2)
            axes[1].set_ylabel(r'log $n$ [cm$^{-3}$]', labelpad=2)
        elif showbar == 'right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img1, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cmap_density_temperature, axes=(1, 0, 2)),
                           extent=[vmin, vmax, tmin, tmax], aspect=4.1, origin='lower')
            axes[1].set_ylabel('log T [K]', labelpad=4)
            axes[1].set_xlabel(r'log n [cm$^{-3}$]', labelpad=2)
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
        elif showbar == 'none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img1, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img1, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_xticks([]); ax.set_yticks([])

        if savefig_file is not None:
            plt.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show:
            plt.show()
        else:
            plt.close()
        return f

    def slice_jet(self, lbox, z_offset=0, imsize=2000, orientation='xy',
                  showbar='bottom', show=True, savefig_file=None, t0=0,
                  range=(-5, 0), vmin=None, vmax=None, center=None,
                  scalebar_size=None, scalebar_label=None):
        """
        plot Jet_Tracer in a slice plane on a density background (analog of overlap_jet).

        Parameters
        ----------
        lbox: box length
        z_offset: offset along the perpendicular axis from center, default 0
        imsize: Npixel of the image
        orientation: projection of 'xy','yz','xz'
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show: whether to show the plot, boolean, default True
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        range: log10 color range for the jet tracer, default (-5, 0)
        vmin, vmax: log10 color range for the density in cm^-3, default None
                    (1 and 99 percentiles of the slice)
        center: center of the box, default None (box center)
        """
        _check_showbar(showbar)
        if center is None:
            center = self.center
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        part = h5py.File(self.fn, 'r')
        if 'Jet_Tracer' not in part['PartType0']:
            raise RuntimeError(
                "Snapshot has no PartType0/Jet_Tracer field. slice_jet "
                "requires the custom-jet Arepo run; TNG cutouts and standard "
                "Arepo snapshots don't have it."
            )
        gasjet = part['PartType0/Jet_Tracer'][:]
        if gasjet.ndim > 1:
            gasjet = gasjet[:, -1]
        gasn = part['PartType0/Density'][:] * self.rho_to_numdensity

        jet_grid = self._slice_field(gasjet, lbox, imsize=imsize, orientation=orientation,
                                     center=center, z_offset=z_offset)
        n_grid = self._slice_field(gasn, lbox, imsize=imsize, orientation=orientation,
                                   center=center, z_offset=z_offset)

        jmin, jmax = range
        t_low, t_up = 2.0, 7.0
        cn0 = np.ones((imsize, imsize)) * 1e-6
        cn1 = np.ones((imsize, imsize)) * 1e4

        x = n_grid[n_grid > 0]
        vmin0, vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
        if vmin is None:
            vmin = vmin0
        if vmax is None:
            vmax = vmax0

        img1 = color.CoolWarm(color.NL(cn1, range=(t_low, t_up)),
                              color.NL(n_grid, range=(vmin, vmax)))
        jet_for_paint = np.maximum(jet_grid, 1e-20)
        img2 = jetmap(color.NL(jet_for_paint, range=(jmin, jmax)),
                      color.NL(cn0, range=(-7, -6)))
        scale = color.NL(jet_for_paint, range=(jmin, jmax))
        img = overlay(img1, img2, 2 * np.nan_to_num(scale))

        density_array = 10 ** np.linspace(vmin, vmax, 100)
        jet_array = 10 ** np.linspace(jmin, jmax, 100)
        Density_cmap, Jet_cmap = np.meshgrid(density_array, jet_array, indexing='ij')
        cbar_jet = jetmap(color.NL(Jet_cmap, range=(jmin, jmax)),
                          color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))
        cbar_density = color.CoolWarm(
            color.NL(np.ones_like(Density_cmap) * 10 ** np.mean([t_low, t_up]), range=(t_low, t_up)),
            color.NL(Density_cmap.T, range=(vmin, vmax)))

        if showbar == 'bottom':
            f, axes = plt.subplots(3, 1, height_ratios=[0.92, 0.05, 0.05], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.4)
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_jet, extent=[jmin, jmax, jmin, jmax], aspect=0.055)
            axes[1].set_xlabel(r'$\log X_\mathrm{jet}$', labelpad=2, fontsize=13)
            axes[1].set_yticks([])

            axes[2].imshow(cbar_density, extent=[vmin, vmax, vmin, vmax], aspect=0.055)
            axes[2].set_xlabel(r'log $n$ [cm$^{-3}$]', labelpad=2, fontsize=13)
            axes[2].set_yticks([])
        elif showbar == 'right':
            f, axes = plt.subplots(1, 3, figsize=(7.5, 5), width_ratios=[0.4, 0.05, 0.05])
            f.subplots_adjust(wspace=0.5)
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cbar_jet, axes=(1, 0, 2)), extent=[jmin, jmax, jmin, jmax], aspect=18, origin='lower')
            axes[1].set_ylabel(r'$\log X_\mathrm{jet}$', labelpad=2)
            axes[1].set_xticks([])
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')

            axes[2].imshow(np.transpose(cbar_density, axes=(1, 0, 2)), extent=[vmin, vmax, vmin, vmax], aspect=18, origin='lower')
            axes[2].set_ylabel(r'log $n$ [cm$^{-3}$]', labelpad=2)
            axes[2].set_xticks([])
            axes[2].yaxis.tick_right()
            axes[2].yaxis.set_label_position('right')
        elif showbar == 'none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_xticks([]); ax.set_yticks([])

        if savefig_file is not None:
            plt.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show:
            plt.show()
        else:
            plt.close()
        return f

    def slice_pressure(self, lbox, z_offset=0, imsize=2000, orientation='xy',
                       showbar='bottom', show=True, savefig_file=None, t0=0,
                       pmin=-15, pmax=-9, vmin=-5, vmax=0, center=None,
                       scalebar_size=None, scalebar_label=None):
        """
        plot thermal pressure slice (log scale, cgs dyn/cm^2) on shockmap

        Parameters
        ----------
        lbox: box length
        z_offset: offset along the perpendicular axis from center, default 0
        imsize: Npixel of the image
        orientation: projection of 'xy','yz','xz'
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show: whether to show the plot, boolean, default True
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        pmin, pmax: color range for pressure in log10 dyn/cm^2, default (-15, -9)
        vmin, vmax: log range for the colorbar density axis (cosmetic), default (-5, 0)
        center: center of the box, default None (box center)
        """
        _check_showbar(showbar)
        if center is None:
            center = self.center
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        part = h5py.File(self.fn, 'r')
        gasp = calculate_thermal_pressure(part)

        p_grid = self._slice_field(gasp, lbox, imsize=imsize, orientation=orientation,
                                   center=center, z_offset=z_offset)

        cn0 = np.ones((imsize, imsize)) * 1e-6

        img2 = shockmap(color.NL(p_grid, range=(pmin, pmax)),
                        color.NL(cn0, range=(-7, -6)))

        pressure_array = 10 ** np.linspace(pmin, pmax, 100)
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        Density_cmap, P_cmap = np.meshgrid(density_array, pressure_array, indexing='ij')
        cbar_p = shockmap(color.NL(P_cmap, range=(pmin, pmax)),
                          color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))

        if showbar == 'bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            axes[0].imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_p, extent=[pmin, pmax, pmin, pmax], aspect=0.055)
            axes[1].set_xlabel(r'log $P$ [dyn cm$^{-2}$]', labelpad=2)
            axes[1].set_yticks([])
        elif showbar == 'right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cbar_p, axes=(1, 0, 2)),
                           extent=[pmin, pmax, pmin, pmax], aspect='auto', origin='lower')
            axes[1].set_ylabel(r'log $P$ [dyn cm$^{-2}$]', labelpad=4)
            axes[1].set_xticks([])
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
        elif showbar == 'none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_xticks([]); ax.set_yticks([])

        if savefig_file is not None:
            plt.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show:
            plt.show()
        else:
            plt.close()
        return f

    def slice_sigma_velocity(self, lbox, z_offset=0, imsize=500, orientation='xy',
                             showbar='bottom', show=True, savefig_file=None, t0=0,
                             range=(0, 300), vmin=-5, vmax=0, k=32,
                             weight='density_square', center=None,
                             scalebar_size=None, scalebar_label=None):
        """
        plot line-of-sight velocity dispersion in a slice plane (km/s, linear).

        Unlike overlap_sigma_velocity (column second-moment), this queries the
        k nearest particles in 3D to each pixel center on the slice plane and
        computes the weighted std of v_los over those neighbors. This is a
        true volumetric statistic at the slice plane rather than a column
        statistic, so it differs from the projection version semantically.

        Note: imsize defaults to 500 here (vs 2000 for slice_temp / slice_pressure)
        because the per-pixel KDTree query is the bottleneck; raise it if you
        have time and need finer resolution.

        Parameters
        ----------
        lbox: box length
        z_offset: offset along the perpendicular axis from center, default 0
        imsize: Npixel of the image, default 500
        orientation: projection of 'xy','yz','xz'
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show: whether to show the plot, boolean, default True
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        range: linear color range for sigma_v in km/s, default (0, 300)
        vmin, vmax: log range for the colorbar density axis (cosmetic), default (-5, 0)
        k: number of nearest neighbors used per pixel, default 32
        weight: 'mass' or 'density_square', default 'density_square'
        center: center of the box, default None (box center)
        """
        _check_showbar(showbar)
        if center is None:
            center = self.center
        else:
            center = np.asarray(center, dtype=float)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        part = h5py.File(self.fn, 'r')
        pos = part['PartType0/Coordinates'][:]
        vel = part['PartType0/Velocities'][:]
        dens = part['PartType0/Density'][:]

        axis_map = {'xy': [0, 1], 'xz': [0, 2], 'yz': [1, 2]}
        axes_idx = axis_map[orientation]
        perp = 3 - axes_idx[0] - axes_idx[1]

        v_los = vel[:, perp] * unit_velocity / 1e5

        if weight == 'mass':
            w = part['PartType0/Masses'][:]
        elif weight == 'density_square':
            w = dens * dens
        else:
            raise NotImplementedError(f"weight {weight!r} not supported")

        cx = center[axes_idx[0]]
        cy = center[axes_idx[1]]
        cz = center[perp] + z_offset

        pix_x = np.linspace(cx - 0.5 * lbox, cx + 0.5 * lbox, imsize)
        pix_y = np.linspace(cy - 0.5 * lbox, cy + 0.5 * lbox, imsize)
        XX, YY = np.meshgrid(pix_x, pix_y, indexing='xy')
        qpts = np.empty((imsize * imsize, 3))
        qpts[:, axes_idx[0]] = XX.ravel()
        qpts[:, axes_idx[1]] = YY.ravel()
        qpts[:, perp] = cz

        tree = cKDTree(pos)
        _, idx = tree.query(qpts, k=k)

        v_neigh = v_los[idx]
        w_neigh = w[idx]
        sumw = w_neigh.sum(axis=1)
        mean_v = (w_neigh * v_neigh).sum(axis=1) / sumw
        var_v = (w_neigh * (v_neigh - mean_v[:, None]) ** 2).sum(axis=1) / sumw
        sigma_v = np.sqrt(np.maximum(var_v, 0))

        sigma_grid = sigma_v.reshape(imsize, imsize)

        sv_low, sv_up = range[0], range[1]
        cn0 = np.ones((imsize, imsize)) * 1e-6
        img2 = velmap(color.N(sigma_grid, range=(sv_low, sv_up)),
                      color.NL(cn0, range=(-7, -6)))

        density_array = 10 ** np.linspace(vmin, vmax, 100)
        sv_array = np.linspace(sv_low, sv_up, 100)
        Density_cmap, SV_cmap = np.meshgrid(density_array, sv_array, indexing='ij')
        cbar_sv = velmap(color.N(SV_cmap, range=(sv_low, sv_up)),
                         color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))

        if showbar == 'bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            axes[0].imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_sv, extent=[sv_low, sv_up, sv_low, sv_up], aspect=0.055)
            axes[1].set_xlabel(r'$\sigma_v$ [km s$^{-1}$]', labelpad=2)
            axes[1].set_yticks([])
        elif showbar == 'right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cbar_sv, axes=(1, 0, 2)),
                           extent=[sv_low, sv_up, sv_low, sv_up], aspect='auto', origin='lower')
            axes[1].set_ylabel(r'$\sigma_v$ [km s$^{-1}$]', labelpad=4)
            axes[1].set_xticks([])
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
        elif showbar == 'none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_xticks([]); ax.set_yticks([])

        if savefig_file is not None:
            plt.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show:
            plt.show()
        else:
            plt.close()
        return f

    def slice_voronoi(self, lbox, slab_width=None, z_offset=0, orientation='xy',
                      method='projected', imsize=800, showbar='bottom', show=True,
                      savefig_file=None, t0=0, color_by=None, vmin=None, vmax=None,
                      log=None, cmap='viridis', line_color='black', line_width=0.5,
                      line_alpha=0.6, show_points=False, point_size=1.0, pad=0.1,
                      center=None, scalebar_size=None, scalebar_label=None,
                      scalebar_color=None):
        """
        Draw the Voronoi mesh structure in a slice plane.

        Two ways of getting the cells, selected by `method`:

        'projected' (default)
            scipy.spatial.Voronoi on the in-plane coordinates of the gas cells
            in a slab of depth `slab_width`. Edges are analytic and crisp. This
            is the classic mesh figure, but it is the tessellation of the
            *projected* generators, so it is only ever an approximation to a
            real cross-section; see get_voronoi_cells for how the error trades
            off against `slab_width`.

        'exact'
            Nearest-generator lookup in 3D on an `imsize` x `imsize` pixel grid,
            which reproduces the true intersection of the mesh with the plane
            regardless of how the cells are stacked in depth. Boundaries
            follow the sampling grid, so they are a staircase at the pixel
            scale, but they are drawn as line segments and so keep the width
            `line_width` asks for however fine the grid is. Costs one KDTree
            query per pixel.

        Parameters
        ----------
        lbox: box length
        slab_width: slab depth for method='projected'; default None uses the
            median cell size over the crop, which is the best compromise
        z_offset: offset of the plane along the perpendicular axis, default 0
        orientation: 'xy', 'yz' or 'xz'
        method: 'projected' or 'exact'
        imsize: pixels per side for method='exact', default 800. Sets how
            finely small cells are resolved, at a cost going as imsize^2; it
            does not control how sharp the edges look. It also shifts the cell
            count in the title, which counts cells owning at least one pixel;
            see get_voronoi_grid for why that is a sampling number.
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show: whether to show the plot, boolean, default True
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        color_by: fill the cells with a field. None (default) leaves them empty
            and draws edges only, as in the plain mesh figure. Otherwise one of
            'numdensity', 'density', 'temperature', 'pressure', 'mass',
            'volume', 'cellsize', or a per-cell array over PartType0.
        vmin, vmax: color range in the plotted units; default 1 / 99 percentiles
            over the cells actually shown
        log: log-scale the fill; default None picks it from the field
        cmap: matplotlib colormap for the fill, default 'viridis'
        line_color, line_width, line_alpha: mesh edge styling
        show_points: also scatter the generators, default False
        point_size: marker size for the generators, default 1.0
        pad: for method='projected', fraction of lbox of extra generators taken
            beyond the crop so the outermost cells close properly, default 0.1
        center: center of the box, default None (self.center)
        scalebar_color: default None, which follows line_color so the bar stays
            visible on both the empty mesh and a filled one

        Returns the figure. The underlying structure is available on its own
        from get_voronoi_cells / get_voronoi_grid if you want the cells rather
        than the picture.
        """
        _check_showbar(showbar)
        if method not in ('projected', 'exact'):
            raise ValueError(f"method must be 'projected' or 'exact', got {method!r}")
        if center is None:
            center = self.center
        else:
            center = np.asarray(center, dtype=float)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'
        if scalebar_color is None:
            scalebar_color = line_color

        values, label, auto_log = _voronoi_field(self.fn, color_by)
        if log is None:
            log = auto_log

        if showbar == 'bottom':
            f, ax = plt.subplots(1, 1, figsize=(5.2, 5 / 0.7))
        elif showbar == 'right':
            f, ax = plt.subplots(1, 1, figsize=(7, 5))
        else:
            f, ax = plt.subplots(1, 1, figsize=(5, 5))

        if method == 'projected':
            vs = get_voronoi_cells(self.fn, center, lbox, slab_width=slab_width,
                                   orientation=orientation, z_offset=z_offset,
                                   pad=pad)
            mappable = None
            if values is not None:
                polys, keep = _voronoi_polygons(vs.vor)
                cell_vals = values[vs.mask][keep]
                norm = _voronoi_norm(cell_vals, vmin, vmax, log)
                pc = PolyCollection(polys, array=cell_vals, cmap=cmap, norm=norm,
                                    edgecolors='none')
                ax.add_collection(pc)
                mappable = pc
            ax.add_collection(LineCollection(
                _voronoi_ridge_segments(vs.vor, lbox), colors=line_color,
                linewidths=line_width, alpha=line_alpha))
            if show_points:
                ax.scatter(vs.points[:, 0], vs.points[:, 1], s=point_size,
                           c=line_color, linewidths=0)
            inside = ((vs.points >= 0) & (vs.points <= lbox)).all(axis=1)
            count = f'{int(inside.sum())} generators'
        else:
            vg = get_voronoi_grid(self.fn, center, lbox, orientation=orientation,
                                  z_offset=z_offset, imsize=imsize)
            mappable = None
            if values is not None:
                grid = values[vg.gen]
                norm = _voronoi_norm(grid, vmin, vmax, log)
                # 'antialiased' is nearest-neighbour while the grid is being
                # magnified and a proper filter once it is being minified, so a
                # large imsize degrades gracefully instead of aliasing
                mappable = ax.imshow(grid, extent=[0, lbox, 0, lbox], origin='lower',
                                     cmap=cmap, norm=norm, interpolation='antialiased')
            ax.add_collection(LineCollection(
                _voronoi_grid_segments(vg.gen, lbox), colors=line_color,
                linewidths=line_width, alpha=line_alpha))
            # cells owning at least one pixel center; slivers thinner than the
            # pixel spacing are not counted, so this rises with imsize
            count = f'{len(np.unique(vg.gen))} cells sampled'

        ax.set_xlim(0, lbox)
        ax.set_ylim(0, lbox)
        ax.set_aspect('equal')

        if showbar != 'blank':
            ax.set_title(self._time_title(t0) + f'  ({count})', fontsize=14)
            add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label,
                         color=scalebar_color)
        ax.set_xticks([]); ax.set_yticks([])

        if mappable is not None and showbar in ('bottom', 'right'):
            if showbar == 'bottom':
                cb = f.colorbar(mappable, ax=ax, orientation='horizontal',
                                fraction=0.06, pad=0.03)
                cb.set_label(label, labelpad=2)
            else:
                cb = f.colorbar(mappable, ax=ax, orientation='vertical',
                                fraction=0.05, pad=0.03)
                cb.set_label(label, labelpad=4)

        if savefig_file is not None:
            plt.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show:
            plt.show()
        else:
            plt.close()
        return f


# ---------------------------------------------------------------------------
# Voronoi mesh structure
# ---------------------------------------------------------------------------

AXIS_MAP = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}

VoronoiSlice = namedtuple(
    'VoronoiSlice',
    ['vor', 'points', 'mask', 'lbox', 'orientation', 'axes', 'perp', 'origin'])

VoronoiGrid = namedtuple(
    'VoronoiGrid',
    ['gen', 'edges', 'imsize', 'lbox', 'orientation', 'axes', 'perp', 'origin'])


def _slice_geometry(orientation, center, lbox, z_offset):
    """In-plane axis indices, perpendicular axis, and the shifted slab center."""
    if orientation not in AXIS_MAP:
        raise ValueError(f"orientation must be one of {tuple(AXIS_MAP)}, got {orientation!r}")
    axes = AXIS_MAP[orientation]
    perp = 3 - axes[0] - axes[1]
    c = np.asarray(center, dtype=float).copy()
    c[perp] += z_offset
    origin = np.array([c[axes[0]] - 0.5 * lbox, c[axes[1]] - 0.5 * lbox])
    return axes, perp, c, origin


def get_voronoi_cells(file, center, lbox, slab_width=None, orientation='xy',
                      z_offset=0.0, pad=0.1, coords_override=None):
    """
    Build the 2D Voronoi tessellation of the gas generators inside a slab.

    Gas cells within `slab_width` of the slice plane are selected, their two
    in-plane coordinates are taken as generator points, and scipy.spatial.Voronoi
    is run on them. Points are shifted so the crop spans [0, lbox] x [0, lbox],
    matching the `extent` used by the slice_* / overlap_* maps, so the result
    can be drawn straight on top of one.

    IMPORTANT — what this is and is not
    -----------------------------------
    This is the Voronoi diagram of the *projected* generators, not the
    cross-section of AREPO's 3D Voronoi mesh. Generators at different depths are
    projected on top of one another, so for a thick slab the result is a
    plausible-looking tessellation that no cell in the simulation actually has.

    No choice of slab_width makes it exact. Measured on a 2 kpc turbulent box
    (median cell 6 pc, 400 pc crop), against the 2435 cells the plane really
    crosses:

        slab_width     generators   of the plane's cells   that are on the plane
        0.2 x cell            264          11 %                    100 %
        1.0 x cell           1390          54 %                     95 %
        3.0 x cell           4181          94 %                     55 %

    so roughly one local cell size is the best compromise, and is what the
    default computes: thinner and you only catch the cells whose generator
    happens to fall in the slab, thicker and most of what you draw is not on
    the plane at all. Use get_voronoi_grid when you need the true cross-section.

    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length, same units as Coordinates)
           slab_width (float, slab depth; default None estimates the median
                       cell size over the crop, per the table above)
           orientation (string, 'xy', 'yz' or 'xz', default 'xy')
           z_offset (float, offset of the slab center along the perpendicular
                     axis, default 0)
           pad (float, fraction of lbox of extra generators taken beyond the
                crop on every side, default 0.1. Voronoi cells on the hull of
                the generator set are unbounded and cannot be filled, so
                without a margin the outermost cells of the crop come out
                empty; the padding pushes that ragged edge outside the plotted
                area. Set 0 to select exactly the crop.)
           coords_override ((N,3) array used instead of PartType0/Coordinates,
                            e.g. disk-aligned coords; default None)
    Output: VoronoiSlice namedtuple with fields
            vor         scipy.spatial.Voronoi built on `points`
            points      (N,2) generator coords, the crop spanning [0, lbox];
                        padded generators lie outside that range
            mask        boolean mask into PartType0 selecting the slab cells,
                        so any per-cell field lines up as field[vs.mask]
            lbox, orientation, axes, perp
            origin      (2,) absolute coords of the crop's lower-left corner

    Note: `points[:, 0]` is the first named axis and `points[:, 1]` the second
    ('yz' -> y horizontal, z vertical, both increasing), which is the convention
    the other slice_* maps use. The gaepsi2-painted overlap_* maps run 'yz' rows
    along -z instead, so do not mix the two for that orientation.
    """
    axes, perp, c, origin = _slice_geometry(orientation, center, lbox, z_offset)

    part = h5py.File(file, 'r')['PartType0']
    crop = lbox * (1 + 2 * pad)

    if slab_width is None:
        # median cell size over the whole column through the crop
        column, _ = cut(part, c, crop, lbox, orientation,
                        coords_override=coords_override)
        if not column.any():
            raise ValueError("no gas cells in the crop; check center and lbox")
        vol = part['Masses'][:][column] / part['Density'][:][column]
        slab_width = float(np.median(vol) ** (1.0 / 3.0))

    mask, ppos = cut(part, c, crop, slab_width, orientation,
                     coords_override=coords_override)

    points = np.column_stack([ppos[:, axes[0]], ppos[:, axes[1]]]) + 0.5 * lbox
    if len(points) < 4:
        raise ValueError(
            f"only {len(points)} gas cells in the slab (slab_width={slab_width:g}); "
            f"widen lbox or slab_width")

    return VoronoiSlice(vor=Voronoi(points), points=points, mask=mask, lbox=lbox,
                        orientation=orientation, axes=axes, perp=perp, origin=origin)


def get_voronoi_grid(file, center, lbox, orientation='xy', z_offset=0.0,
                     imsize=800, coords_override=None):
    """
    True cross-section of the 3D Voronoi mesh at the slice plane.

    Each pixel center on the plane is assigned the gas cell whose generator is
    nearest in 3D — which is the definition of a Voronoi cell, so the resulting
    tiling is the exact intersection of AREPO's mesh with the plane, sampled at
    the pixel resolution. Cell boundaries are the pixels where that assignment
    changes. Unlike get_voronoi_cells this involves no projection, so it stays
    correct however thick the region is.

    Choosing imsize
    ---------------
    imsize only sets how finely the plane is sampled, at one KDTree query per
    pixel, so the work grows as imsize^2. Note that a cell appears in `gen` only
    if it owns at least one pixel *center*: where the plane clips a thin sliver
    off a cell, that sliver can fall between sample points and be nearest to
    none of them. So the number of distinct entries in `gen` is a property of
    the sampling, not of the geometry, and it keeps creeping up as imsize grows
    — a plane through a Voronoi tessellation clips arbitrarily thin slivers, so
    it never converges. What converges, and fast, is the *area*. On the 2 kpc
    box, 400 pc crop, against an imsize=3200 reference:

        imsize   distinct owners   cells missed   their share of the plane
           200              2328            198            0.13 %
           400              2435             92            0.02 %
           800              2481             45            0.00 %
          1600              2505             23            0.00 %
          3200              2526              —                —

    The missed cells are always the ones whose cross-section is around a pixel
    or below (median area 0.61, 0.19, 0.047, 0.031 in those four rows, against
    pixel areas of 4.0, 1.0, 0.25, 0.062), while a typical cell covers ~40
    pixels. Nothing visible is lost even at imsize=200. Raise imsize to resolve
    genuinely small cells, not to sharpen the drawing — slice_voronoi draws the
    boundaries as line segments at a width you set in points, so they stay crisp
    at any imsize.

    The KDTree is built on every gas cell in the file (as slice_sigma_velocity
    does), because the generator nearest to a pixel may lie outside the crop.

    Input: file (filename, including directory)
           center (3-vector, center of the box)
           lbox (float, box length, same units as Coordinates)
           orientation (string, 'xy', 'yz' or 'xz', default 'xy')
           z_offset (float, offset of the plane along the perpendicular axis)
           imsize (int, pixels per side, default 800; see "Choosing imsize")
           coords_override ((N,3) array used instead of PartType0/Coordinates)
    Output: VoronoiGrid namedtuple with fields
            gen         (imsize, imsize) int index of the owning cell, indexed
                        into the full PartType0 arrays, so any per-cell field
                        becomes an image as field[vg.gen]. Cells thinner than
                        the pixel spacing may be absent; see "Choosing imsize"
            edges       (imsize, imsize) bool, True on a cell boundary
            imsize, lbox, orientation, axes, perp, origin

    Row/column convention matches get_voronoi_cells: gen[row, col] has col along
    the first named axis and row along the second, both increasing, so it draws
    with imshow(..., extent=[0, lbox, 0, lbox], origin='lower').
    """
    axes, perp, c, origin = _slice_geometry(orientation, center, lbox, z_offset)

    part = h5py.File(file, 'r')['PartType0']
    if coords_override is None:
        pos = part['Coordinates'][:]
    else:
        pos = np.asarray(coords_override, dtype=float)

    pix = (np.arange(imsize) + 0.5) * lbox / imsize
    XX, YY = np.meshgrid(origin[0] + pix, origin[1] + pix, indexing='xy')
    qpts = np.empty((imsize * imsize, 3))
    qpts[:, axes[0]] = XX.ravel()
    qpts[:, axes[1]] = YY.ravel()
    qpts[:, perp] = c[perp]

    _, idx = cKDTree(pos).query(qpts, k=1)
    gen = idx.reshape(imsize, imsize)

    edges = np.zeros(gen.shape, dtype=bool)
    edges[1:, :] |= gen[1:, :] != gen[:-1, :]
    edges[:, 1:] |= gen[:, 1:] != gen[:, :-1]

    return VoronoiGrid(gen=gen, edges=edges, imsize=imsize, lbox=lbox,
                       orientation=orientation, axes=axes, perp=perp, origin=origin)


_VORONOI_FIELDS = {
    'numdensity':  (r'$n$ [cm$^{-3}$]',        True),
    'density':     (r'$\rho$ [code units]',    True),
    'temperature': (r'$T$ [K]',                True),
    'pressure':    (r'$P$ [erg cm$^{-3}$]',    True),
    'mass':        (r'$m_{\rm cell}$ [code units]', True),
    'volume':      (r'$V_{\rm cell}$ [code units]', True),
    'cellsize':    (r'$V_{\rm cell}^{1/3}$',   True),
}


def _voronoi_field(file, color_by):
    """
    Resolve `color_by` to (per-cell values over all of PartType0, label, log).
    Accepts a name from _VORONOI_FIELDS, or a raw (N,) array, in which case the
    label is generic and the scale is linear.
    """
    if color_by is None:
        return None, None, False
    if not isinstance(color_by, str):
        return np.asarray(color_by), '', False
    if color_by not in _VORONOI_FIELDS:
        raise ValueError(
            f"color_by must be None, an array, or one of {tuple(_VORONOI_FIELDS)}, "
            f"got {color_by!r}")
    label, log = _VORONOI_FIELDS[color_by]

    snap = h5py.File(file, 'r')
    dens = snap['PartType0/Density'][:]
    if color_by == 'density':
        vals = dens
    elif color_by == 'numdensity':
        # fixed fully-ionized mu, as everywhere else in the library; this is
        # ~0.33 dex above the true n_H for neutral gas
        vals = dens * units_from_header(snap).rho_to_numdensity
    elif color_by == 'temperature':
        vals = get_temp(snap)
    elif color_by == 'pressure':
        vals = calculate_thermal_pressure(snap)
    elif color_by == 'mass':
        vals = snap['PartType0/Masses'][:]
    else:
        vol = snap['PartType0/Masses'][:] / dens
        vals = vol if color_by == 'volume' else vol ** (1.0 / 3.0)
    return vals, label, log


def _voronoi_ridge_segments(vor, lbox):
    """
    Line segments for every Voronoi ridge, with the semi-infinite ones extended
    well past the crop so they still close the outer cells. Same construction as
    scipy's voronoi_plot_2d; the segments are returned rather than drawn so the
    caller controls the artist.
    """
    segments = []
    center_pt = vor.points.mean(axis=0)
    for pointidx, simplex in zip(vor.ridge_points, np.asarray(vor.ridge_vertices)):
        if np.all(simplex >= 0):
            segments.append(vor.vertices[simplex])
            continue
        i = simplex[simplex >= 0][0]
        t = vor.points[pointidx[1]] - vor.points[pointidx[0]]
        t /= np.linalg.norm(t)
        n = np.array([-t[1], t[0]])
        midpoint = vor.points[pointidx].mean(axis=0)
        direction = np.sign(np.dot(midpoint - center_pt, n)) * n
        segments.append([vor.vertices[i], vor.vertices[i] + direction * 2 * lbox])
    return segments


def _bool_runs(M):
    """(row, start, stop) of every maximal run of True along axis 1 of M."""
    P = np.zeros((M.shape[0], M.shape[1] + 2), dtype=np.int8)
    P[:, 1:-1] = M
    d = np.diff(P, axis=1)
    starts = np.argwhere(d == 1)
    stops = np.argwhere(d == -1)
    return starts[:, 0], starts[:, 1], stops[:, 1]


def _voronoi_grid_segments(gen, lbox):
    """
    Cell boundaries of a nearest-generator grid as line segments in [0, lbox].

    A boundary sits on the pixel edge between two samples that belong to
    different cells, so the outline is a staircase at the sampling scale.
    Collinear runs are merged, which keeps the segment count near the number of
    boundary *edges* rather than boundary *pixels* — roughly a quarter as many,
    and it renders far faster.

    Drawing these instead of a one-pixel-wide raster mask is what keeps the mesh
    lines a fixed width in points: a rasterized edge is one array pixel wide, so
    it thins as imsize grows and falls apart once it drops below one pixel of
    the output image.
    """
    n = gen.shape[0]
    h = lbox / n
    segments = []

    # boundaries between vertically adjacent samples -> horizontal segments
    rows, j0, j1 = _bool_runs(gen[1:, :] != gen[:-1, :])
    y = (rows + 1) * h
    segments.append(np.stack([np.column_stack([j0 * h, y]),
                              np.column_stack([j1 * h, y])], axis=1))

    # boundaries between horizontally adjacent samples -> vertical segments
    cols, i0, i1 = _bool_runs((gen[:, 1:] != gen[:, :-1]).T)
    x = (cols + 1) * h
    segments.append(np.stack([np.column_stack([x, i0 * h]),
                              np.column_stack([x, i1 * h])], axis=1))

    return np.concatenate(segments) if segments else np.empty((0, 2, 2))


def _voronoi_polygons(vor):
    """(polygons, point_index) for the Voronoi cells that are closed."""
    polys, keep = [], []
    for ip, ir in enumerate(vor.point_region):
        region = vor.regions[ir]
        if not region or -1 in region:
            continue          # cell open at the hull; nothing sensible to fill
        polys.append(vor.vertices[region])
        keep.append(ip)
    return polys, np.array(keep, dtype=int)


def _voronoi_norm(values, vmin, vmax, log):
    """
    Normalizer for the cell fill. Defaults to the 1 / 99 percentiles of the
    cells actually on screen, which keeps a handful of extreme cells from
    flattening the rest.
    """
    finite = np.asarray(values)[np.isfinite(values)]
    if log:
        finite = finite[finite > 0]
    if finite.size == 0:
        raise ValueError("no finite (or positive, for log scaling) values to color by")
    if vmin is None:
        vmin = np.percentile(finite, 1)
    if vmax is None:
        vmax = np.percentile(finite, 99)
    if log:
        return mpl_colors.LogNorm(vmin=max(vmin, finite.min()), vmax=vmax)
    return mpl_colors.Normalize(vmin=vmin, vmax=vmax)
