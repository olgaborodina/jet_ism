from .. import (unit_velocity, unit_length, unit_mass, unit_time_in_megayr, PROTONMASS, BOLTZMANN, mu, GAMMA, get_time_from_snap, get_time_title, rho_to_numdensity, megayear, get_center_vec, TEMP_HOT_MIN, get_disk_frame)
from .base import *
from .base import _nice_scalebar_size, _check_showbar, SHOWBAR_OPTIONS
from .base import surface_density_factor, sfr_surface_density_factor
from ..gas.general import *
from .get_channel import *

import os
import warnings

import matplotlib.font_manager as fm
from matplotlib.patches import Circle


def _blank_axes(figsize=(5, 5)):
    """
    Figure for showbar='blank': one axes filling the figure edge to edge, with
    no frame and no ticks, so the map is the whole image.
    """
    f = plt.figure(figsize=figsize)
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    return f, ax


def _finish(f, showbar, savefig_file=None, show=True):
    """
    Save (300 dpi, tight bbox) and show or close a onepanel figure; returns f.

    showbar='blank' figures get no padding, both in savefig_file and in the
    notebook display (whose inline backend also saves with a tight bbox and the
    rcParams pad), so no white frame is left around the map. A figure displayed
    later from the returned f, rather than by show=True, still gets the default
    notebook padding.
    """
    nopad = {'savefig.pad_inches': 0} if showbar == 'blank' else {}
    with plt.rc_context(nopad):
        if savefig_file is not None:
            f.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show:
            plt.show()
        else:
            plt.close(f)
    return f


class snapshot:
    """
    Snapshot class to read in the snapshot and plot maps
    Input: fn (filename, including directory)
    Example: snap = snapshot(output_directory + 'snap_020.hdf5')
    """
    def __init__(self,fn):
        part = h5py.File(fn,'r')
        self.fn = fn
        try:
            self.UnitLength = part['Header'].attrs['UnitLength_in_cm']
            self.UnitVelocity = part['Header'].attrs['UnitVelocity_in_cm_per_s']
            self.UnitMass = part['Header'].attrs['UnitMass_in_g']
        except:
            self.UnitLength = unit_length # kpc
            self.UnitVelocity = unit_velocity # km/s
            self.UnitMass = unit_mass # 1e10Msun

        self.UnitTime = self.UnitLength/self.UnitVelocity
        self.UnitDensity = self.UnitMass / (self.UnitLength**3)
        self.UnitEnergy = self.UnitMass * (self.UnitLength**2) / (self.UnitTime**2)
        # self.temp_to_u = (BOLTZMANN/PROTONMASS)/mu/(GAMMA-1)/self.UnitVelocity/self.UnitVelocity
        self.rho_to_numdensity = 1.*self.UnitDensity/(mu*PROTONMASS)
        self.redshift = float(part['Header'].attrs['Redshift'])
        if abs(self.redshift) < 1e-6:
            self.time = float(part['Header'].attrs['Time']) * self.UnitTime / megayear
        else:
            self.time = 0.0

        BoxSize = part['Header'].attrs['BoxSize']
        self.BoxSize = BoxSize
        self.center = get_center_vec(part)

    def _sigma_factor(self, lbox, imsize):
        """
        Multiplier turning a painted mass channel into a surface density in
        Msun/pc^2. See maps.base.surface_density_factor: the channel builders
        paint particle mass, so channels[0] is mass per pixel in code units and
        scales as 1/imsize^2 until it is divided by the pixel area.
        """
        return surface_density_factor(self.UnitLength, self.UnitMass, lbox, imsize)

    def _time_title(self, t0=0):
        if abs(self.redshift) < 1e-6:
            return r'$t=$%.2f Myr' % (self.time - t0)
        else:
            return r'$z=$%.4f' % self.redshift

    def _orient(self, orientation, center, type='gas', r_max_kpc=15.0, T_max=1e5):
        """
        Resolve `orientation` for one map. Returns (proj, center, coords_override)
        to hand to every get_channel_* call of that map.

        'xy'/'yz'/'xz' project the raw coordinates about `center` (self.center
        when None). 'faceon'/'edgeon' (or 'face-on'/'edge-on') rotate the gas
        into the BH-centered disk frame of get_disk_frame once, here, and paint
        it face-on as 'xy' or edge-on as 'xz' (disk normal up the image), the
        same convention as the manypanels disk and zoom maps. That frame is
        centered on the BH, so `center` is ignored for those.
        """
        views = {'faceon': 'xy', 'face-on': 'xy', 'edgeon': 'xz', 'edge-on': 'xz'}
        if orientation in views:
            if center is not None:
                warnings.warn(f"center is ignored for orientation={orientation!r}: the "
                              "disk frame is centered on the black hole (or the gas "
                              "centroid when there is none).", stacklevel=3)
            with h5py.File(self.fn, 'r') as part:
                coords, _, _ = get_disk_frame(part, T_max=T_max, r_max_kpc=r_max_kpc, type=type)
            return views[orientation], np.zeros(3), coords
        return orientation, (self.center if center is None else center), None

    def overlap_jet(self, lbox, slab_width=None, imsize=2000, orientation='xy', showbar='bottom',
                    show=True, range=(-5,0), vmin=None, vmax=None, center=None,
                    t0=0, scalebar_size=None, scalebar_label=None, savefig_file=None,
                    type='gas', r_max_kpc=15.0, T_max=1e5,
                    show_scalebar=True, weight='tracer'):
        """
        plot jet map overlaid on top of gas density + temp map

        Parameters
        ----------
        lbox: box length
        slab_width: projection depth
        orientation: projection of 'xy','yz','xz', or 'faceon'/'edgeon' (also
            'face-on'/'edge-on') for the BH-centered disk frame of get_disk_frame;
            the disk views ignore center
        type, r_max_kpc, T_max: faceon/edgeon only, passed to get_disk_frame
        imsize: Npixel of the image
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        show: whether to show the plot, boolean, default True
        range: color range for the jet map in log scale, default (-5,0)
        vmin, vmax: color range for the density map in log scale, default None (1 and 99 percentiles)
        center: center of the box, default None (box center)
        t0: time offset for the title in Myr, default 0
        weight: passed to get_channel_jet_tracer, default 'tracer';
            'normalized' to compare jet and radio-mode runs
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        jet_label = NORMALIZED_TRACER_LABEL if weight == 'normalized' else r'$\log{X_\text{jet}}$'
        proj, center, coords = self._orient(orientation, center, type, r_max_kpc, T_max)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        cn0 = np.ones((imsize,imsize)) * 1e-6 # dens placeholder
        cn1 = np.ones((imsize,imsize)) * 1e4 # temp placeholder
        t_low, t_up = 2.0, 7.0 # 1e2K, 1e7K
        jmin, jmax = range

        # gas rho temp
        channels = get_channel_gas_rhotemp(self.fn,center=center,lbox=lbox,slab_width=slab_width,
                                   imsize=imsize,orientation=proj, coords_override=coords)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        channels[0] *= self._sigma_factor(lbox, imsize)
        x = channels[0][channels[0] > 0]
        vmin0, vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
        if vmin == None:
            vmin = vmin0
        if vmax == None:
            vmax = vmax0
        img1 = color.CoolWarm(color.NL(cn1, range=(t_low, t_up)), color.NL(channels[0], range=(vmin, vmax)))

        # jet tracer
        channels = get_channel_jet_tracer(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                          imsize=imsize, jetcolumn=-1, orientation=proj, coords_override=coords,
                                          weight=weight)
        img2 = jetmap(color.NL(channels[1], range=(jmin, jmax)), color.NL(cn0, range=(-7, -6)))

        scale = color.NL(channels[1], range=(jmin, jmax))
        img = overlay(img1, img2, 2 * np.nan_to_num(scale))

        # colorbars: jet tracer and density (mirrors manypanels)
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        jet_array = 10 ** np.linspace(jmin, jmax, 100)
        Density_cmap, Jet_cmap = np.meshgrid(density_array, jet_array, indexing='ij')
        cbar_jet = jetmap(color.NL(Jet_cmap, range=(jmin, jmax)), color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))
        cbar_density = color.CoolWarm(color.NL(np.ones_like(Density_cmap) * 10 ** np.mean([t_low, t_up]), range=(t_low, t_up)), color.NL(Density_cmap.T, range=(vmin, vmax)))

        #---------
        if showbar == 'bottom':
            f, axes = plt.subplots(3, 1, height_ratios=[0.92, 0.05, 0.05], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.4)
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_jet, extent=[jmin, jmax, jmin, jmax], aspect=0.055)
            axes[1].set_xlabel(jet_label, labelpad=2, fontsize=13)
            axes[1].set_yticks([])

            axes[2].imshow(cbar_density, extent=[vmin, vmax, vmin, vmax], aspect=0.055)
            axes[2].set_xlabel(r'log $\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$]', labelpad=2, fontsize=13)
            axes[2].set_yticks([])
        elif showbar == 'right':
            f, axes = plt.subplots(1, 3, figsize=(7.5, 5), width_ratios=[0.4, 0.05, 0.05])
            f.subplots_adjust(wspace=0.5)
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cbar_jet, axes=(1, 0, 2)), extent=[jmin, jmax, jmin, jmax], aspect=18, origin='lower')
            axes[1].set_ylabel(jet_label, labelpad=2)
            axes[1].set_xticks([])
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')

            axes[2].imshow(np.transpose(cbar_density, axes=(1, 0, 2)), extent=[vmin, vmax, vmin, vmax], aspect=18, origin='lower')
            axes[2].set_ylabel(r'log $\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$]', labelpad=2)
            axes[2].set_xticks([])
            axes[2].yaxis.tick_right()
            axes[2].yaxis.set_label_position('right')
        elif showbar == 'none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = _blank_axes()
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        return _finish(f, showbar, savefig_file, show)

    def overlap_shock(self, lbox, slab_width=None, imsize=2000, orientation='xy', showbar='bottom',
                        show=True, range=(-3.5, -1.8), vmin=None, vmax=None, center=None,
                        t0=0, scalebar_size=None, scalebar_label=None, savefig_file=None,
                        type='gas', r_max_kpc=15.0, T_max=1e5,
                        show_scalebar=True):
        """
        plot shock map overlaid on top of gas density+temp map

        Parameters
        ----------
        lbox: box length
        slab_width: projection depth
        orientation: projection of 'xy','yz','xz', or 'faceon'/'edgeon' (also
            'face-on'/'edge-on') for the BH-centered disk frame of get_disk_frame;
            the disk views ignore center
        type, r_max_kpc, T_max: faceon/edgeon only, passed to get_disk_frame
        imsize: Npixel of the image
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        show: whether to show the plot, boolean, default True
        range: color range for the shock map in log scale, default (-3.5, -1.8)
        vmin, vmax: color range for the density map in log scale, default None (1 and 99 percentiles)
        center: center of the box, default None (box center)
        t0: time offset for the title in Myr, default 0
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        proj, center, coords = self._orient(orientation, center, type, r_max_kpc, T_max)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        cn0 = np.ones((imsize, imsize))*1e-6 # dens placeholder
        cn1 = np.ones((imsize, imsize))*1e4 # temp placeholder
        t_low, t_up = 2.0, 7.0 # 1e2K, 1e7K
        smin, smax = range

        # gas rho temp
        channels = get_channel_gas_rhotemp(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                   imsize=imsize, orientation=proj, coords_override=coords)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        channels[0] *= self._sigma_factor(lbox, imsize)
        x = channels[0][channels[0] > 0]
        vmin0, vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
        if vmin == None:
            vmin = vmin0
        if vmax == None:
            vmax = vmax0

        img1 = color.CoolWarm(color.NL(cn1, range=(t_low, t_up)), color.NL(channels[0], range=(vmin, vmax)))

        # shock
        channels = get_channel_shock(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                          imsize=imsize, shockcolumn=-1, orientation=proj, coords_override=coords)
        img2 = shockmap(color.NL(channels[0], range=(smin, smax)), color.NL(cn0, range=(-7, -6)))

        scale = color.NL(channels[0], range=(smin, smax))
        img = overlay(img1, img2, 2 * np.nan_to_num(scale))

        # shock colorbar
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        shock_array = 10 ** np.linspace(smin, smax, 100)
        Density_cmap, Shock_cmap = np.meshgrid(density_array, shock_array, indexing='ij')
        cbar_shock = shockmap(color.NL(Shock_cmap, range=(smin, smax)), color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))

        #---------
        if showbar == 'bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_shock, extent=[smin, smax, smin, smax], aspect=0.32)
            axes[1].set_xlabel(r'log shock dissipation', labelpad=2)
            axes[1].set_yticks([])
        elif showbar == 'right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cbar_shock, axes=(1, 0, 2)), extent=[smin, smax, smin, smax], aspect=4.1, origin='lower')
            axes[1].set_ylabel(r'log shock dissipation', labelpad=4)
            axes[1].set_xticks([])
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
        elif showbar == 'none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = _blank_axes()
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        return _finish(f, showbar, savefig_file, show)


    def overlap_soundspeed(self, lbox, slab_width=None, imsize=2000, orientation='xy', show=True,
                            showbar='bottom', range=(4, 5.2), vmin=-2, vmax=2, center=None, savefig_file=None, t0=0,
                            scalebar_size=None, scalebar_label=None,
                            type='gas', r_max_kpc=15.0, T_max=1e5,
                            show_scalebar=True):
        """
        plot sound speed map overlaid on top of gas density+temp map

        Parameters
        ----------
        lbox: box length
        slab_width: projection depth
        orientation: projection of 'xy','yz','xz', or 'faceon'/'edgeon' (also
            'face-on'/'edge-on') for the BH-centered disk frame of get_disk_frame;
            the disk views ignore center
        type, r_max_kpc, T_max: faceon/edgeon only, passed to get_disk_frame
        imsize: Npixel of the image
        show: whether to show the plot, boolean, default True
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        range: color range for the sound speed map in log scale, default (4, 5.2)
        vmin, vmax: color range for the density map in log scale, default (-2, 2)
        center: center of the box, default None (box center)
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        proj, center, coords = self._orient(orientation, center, type, r_max_kpc, T_max)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'
        fontprop = fm.FontProperties(size=12)

        cn0 = np.ones((imsize,imsize))*1e-6 # dens placeholder
        cn1 = np.ones((imsize,imsize))*1e4 # temp placeholder
        t_low, t_up = 2.0, 7.0 # 1e2K, 1e7K
        ss_low, ss_up = 10 ** range[0], 10 ** range[1] # cm/s
        
        # gas rho temp
        channels = get_channel_gas_rhotemp(self.fn,center=center, lbox=lbox, slab_width=slab_width,
                                   imsize=imsize, orientation=proj, coords_override=coords)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        channels[0] *= self._sigma_factor(lbox, imsize)
        x = channels[0][channels[0] > 0]
        vmin0, vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
        if vmin == None:
            vmin = vmin0
        if vmax == None:
            vmax = vmax0

        img1 = color.CoolWarm(color.NL(cn1, range=(t_low, t_up)), color.NL(channels[0], range=(vmin, vmax)))
        
        # sound speed
        channels = get_channel_soundspeed(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                          imsize=imsize, sscolumn=-1, orientation=proj, coords_override=coords)
        img2 = shockmap(color.N(channels[0], range=(ss_low, ss_up)), color.NL(cn0, range=(-7, -6)))

        #---------

        scale = color.N(channels[0], range=(ss_low, ss_up))
        img = overlay(img1, img2, 2 * np.nan_to_num(scale))

        # create cmaps
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        temperature_array = 10 ** np.linspace(t_low, t_up, 100)
        ss_array = np.linspace(ss_low, ss_up, 100)
        Density_cmap, Temperature_cmap = np.meshgrid(density_array, temperature_array, indexing='ij')
        Density_cmap, ss_cmap = np.meshgrid(density_array, ss_array, indexing='ij')
        
        cmap_density_temperature = color.CoolWarm(color.NL(Temperature_cmap, range=(t_low, t_up)), color.NL(Density_cmap, range=(vmin, vmax)))

        cmap_density = color.CoolWarm(color.NL(np.ones_like(Temperature_cmap) * 10 ** np.mean([t_low, t_up]),range=(t_low, t_up)),color.NL(Density_cmap.T, range=(vmin,vmax)))
        cbar_ss = shockmap(color.N(ss_cmap, range=(ss_low, ss_up)), color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))
    
        if showbar=='bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            axes[0].imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_ss, extent=[ss_low, ss_up, ss_low, ss_up], aspect=0.055)
            axes[1].set_xlabel(r'sound speed cm/s', labelpad=2)
            axes[1].set_yticks([])
            axes[1].ticklabel_format(axis='x', style='sci', scilimits=(0, 0))
        elif showbar=='right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cbar_ss, axes=(1, 0, 2)),
                           extent=[ss_low, ss_up, ss_low, ss_up], aspect='auto', origin='lower')
            axes[1].set_ylabel(r'sound speed cm/s', labelpad=4)
            axes[1].set_xticks([])
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
            axes[1].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        elif showbar=='none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar=='blank':
            f, ax = _blank_axes()
            ax.imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        return _finish(f, showbar, savefig_file, show)


    def overlap_pressure(self, lbox, slab_width=None, imsize=2000, orientation='xy', show=True,
                         showbar='bottom', pmin=-15, pmax=-9, vmin=-2, vmax=2, center=None,
                         savefig_file=None, t0=0, scalebar_size=None, scalebar_label=None,
                         type='gas', r_max_kpc=15.0, T_max=1e5,
                         show_scalebar=True):
        """
        plot mass-weighted thermal pressure map (log scale, cgs dyn/cm^2)

        Parameters
        ----------
        lbox: box length
        slab_width: projection depth
        orientation: projection of 'xy','yz','xz', or 'faceon'/'edgeon' (also
            'face-on'/'edge-on') for the BH-centered disk frame of get_disk_frame;
            the disk views ignore center
        type, r_max_kpc, T_max: faceon/edgeon only, passed to get_disk_frame
        imsize: Npixel of the image
        show: whether to show the plot, boolean, default True
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        pmin, pmax: color range for the pressure map in log10 dyn/cm^2, default (-15, -9)
        vmin, vmax: color range for the density map in log scale, default (-2, 2)
        center: center of the box, default None (box center)
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        proj, center, coords = self._orient(orientation, center, type, r_max_kpc, T_max)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        cn0 = np.ones((imsize, imsize)) * 1e-6  # dens placeholder
        cn1 = np.ones((imsize, imsize)) * 1e4   # temp placeholder
        t_low, t_up = 2.0, 7.0

        # mass-weighted pressure
        channels = get_channel_pressure(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                        imsize=imsize, orientation=proj, coords_override=coords)
        img2 = shockmap(color.NL(channels[1], range=(pmin, pmax)), color.NL(cn0, range=(-7, -6)))

        # cmap for colorbar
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
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_p, extent=[pmin, pmax, pmin, pmax], aspect=0.055)
            axes[1].set_xlabel(r'log $P$ [dyn cm$^{-2}$]', labelpad=2)
            axes[1].set_yticks([])
        elif showbar == 'right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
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
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = _blank_axes()
            ax.imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        return _finish(f, showbar, savefig_file, show)


    def overlap_pressure_ratio(self, lbox, slab_width=None, imsize=2000, orientation='xy', show=True,
                         showbar='bottom', fmin=-15, fmax=-9, vmin=-2, vmax=2, center=None,
                         savefig_file=None, t0=0, scalebar_size=None, scalebar_label=None,
                         type='gas', r_max_kpc=15.0, T_max=1e5,
                         show_scalebar=True):
        """
        plo thermal pressure to ram pressure map (log scale)

        Parameters
        ----------
        lbox: box length
        slab_width: projection depth
        orientation: projection of 'xy','yz','xz', or 'faceon'/'edgeon' (also
            'face-on'/'edge-on') for the BH-centered disk frame of get_disk_frame;
            the disk views ignore center
        type, r_max_kpc, T_max: faceon/edgeon only, passed to get_disk_frame
        imsize: Npixel of the image
        show: whether to show the plot, boolean, default True
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        fmin, fmax: color range for the pressure ratio map in log10, default (-15, -9)
        vmin, vmax: color range for the density map in log scale, default (-2, 2)
        center: center of the box, default None (box center)
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        proj, center, coords = self._orient(orientation, center, type, r_max_kpc, T_max)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        cn0 = np.ones((imsize, imsize)) * 1e-6  # dens placeholder
        cn1 = np.ones((imsize, imsize)) * 1e4   # temp placeholder
        t_low, t_up = 2.0, 7.0

        # mass-weighted pressure
        channels_p = get_channel_pressure(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                        imsize=imsize, orientation=proj, coords_override=coords)
        channels_ramp = get_channel_ram_pressure(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                        imsize=imsize, orientation=proj, coords_override=coords)
        img2 = shockmap(color.NL(channels_p[1] / channels_ramp[1], range=(fmin, fmax)), color.NL(cn0, range=(-7, -6)))

        # cmap for colorbar
        pressure_array = 10 ** np.linspace(fmin, fmax, 100)
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        Density_cmap, P_cmap = np.meshgrid(density_array, pressure_array, indexing='ij')
        cbar_p = shockmap(color.NL(P_cmap, range=(fmin, fmax)),
                          color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))

        if showbar == 'bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            axes[0].imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_p, extent=[fmin, fmax, fmin, fmax], aspect=0.055, origin='lower')
            axes[1].set_xlabel(r'log (thermal / ram pressure) ', labelpad=2)
            axes[1].set_yticks([])
        elif showbar == 'right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cbar_p, axes=(1, 0, 2)),
                           extent=[fmin, fmax, fmin, fmax], aspect='auto', origin='lower')
            axes[1].set_ylabel(r'log (thermal / ram pressure)', labelpad=4)
            axes[1].set_xticks([])
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
        elif showbar == 'none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = _blank_axes()
            ax.imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        return _finish(f, showbar, savefig_file, show)
    

    def overlap_temp(self, lbox, slab_width=None, imsize=2000, orientation='xy', showbar='bottom',
                    show=True, savefig_file=None, t0=0, tmin=2.5, tmax=7.0, vmin=-2, vmax=2, center=None,
                    scalebar_size=None, scalebar_label=None,
                    type='gas', r_max_kpc=15.0, T_max=1e5,
                    show_scalebar=True):
        """
        plot jet map overlaid on top of gas density+temp map
        
        Parameters
        ----------
        lbox: box length
        slab_width: projection depth
        imsize: Npixel of the image
        orientation: projection of 'xy','yz','xz', or 'faceon'/'edgeon' (also
            'face-on'/'edge-on') for the BH-centered disk frame of get_disk_frame;
            the disk views ignore center
        type, r_max_kpc, T_max: faceon/edgeon only, passed to get_disk_frame
        showbar: whether to show the colorbar, bottom, right, none, or blank
        show_scalebar: draw the scalebar, default True; independent of showbar
        show: whether to show the plot, boolean, default True
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        tmin, tmax: color range for the temperature map in log scale, default (2.5, 7.0)
        vmin, vmax: color range for the density map in log scale, default None (1 and 99 percentiles)
        center: center of the box, default None (box center)
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        proj, center, coords = self._orient(orientation, center, type, r_max_kpc, T_max)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        cn0 = np.ones((imsize,imsize)) * 1e-6 # dens placeholder
        cn1 = np.ones((imsize,imsize)) * 1e4 # temp placeholder
        t_low, t_up = tmin, tmax

        # gas rho temp
        channels = get_channel_gas_rhotemp(self.fn,center=center,lbox=lbox,slab_width=slab_width,
                                   imsize=imsize,orientation=proj, coords_override=coords)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        channels[0] *= self._sigma_factor(lbox, imsize)
        x = channels[0][channels[0]>0]
        vmin0,vmax0 = np.log10(np.percentile(x,1)),np.log10(np.percentile(x,99))
        if vmin == None:
            vmin = vmin0
        if vmax == None:
            vmax = vmax0
        img1 = color.CoolWarm(color.NL(channels[1], range=(t_low, t_up)), color.NL(channels[0], range=(vmin, vmax)))

        #-------- create cmaps:
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        temperature_array = 10 ** np.linspace(t_low, t_up, 100)
        Density_cmap, Temperature_cmap = np.meshgrid(density_array, temperature_array, indexing='ij')
        
        cmap_density_temperature = color.CoolWarm(color.NL(Temperature_cmap,range=(t_low, t_up)), color.NL(Density_cmap, range=(vmin, vmax)))

        #---------
        if showbar=='bottom':
            f,axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            axes[0].imshow(img1, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cmap_density_temperature, extent=[t_low, t_up, vmin, vmax], aspect=0.32, origin='lower')
            axes[1].set_xlabel(r'log $T$ [K]', labelpad=2)
            axes[1].set_ylabel(r'$\log{\Sigma_{\rm gas}}$ ' + '\n' + r' [$M_\odot$ pc$^{-2}$])', labelpad=2)
        elif showbar=='right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img1, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cmap_density_temperature, axes=(1, 0, 2)), extent=[vmin, vmax, t_low, t_up], aspect=4.1, origin='lower')
            axes[1].set_ylabel('log (temperature [K])', labelpad=4)
            axes[1].set_xlabel(r'log ($\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$])', labelpad=2)
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
        elif showbar=='none':
            f,ax = plt.subplots(1, 1, figsize=(5,5))
            ax.imshow(img1,extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar=='blank':
            f, ax = _blank_axes()
            ax.imshow(img1,extent=[0, lbox, 0, lbox], origin='lower')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        return _finish(f, showbar, savefig_file, show)

    def overlap_metallicity(self, lbox, slab_width=None, imsize=2000, orientation='xy',
                            showbar='bottom', show=True, range=None,
                            vmin=None, vmax=None, weight='mass', center=None,
                            background=True, snapshot_jet=None, contour_weight='mass',
                            contour_levels=[1e-5], contour_color='lightpink',
                            t0=0, scalebar_size=None, scalebar_label=None,
                            savefig_file=None,
                            type='gas', r_max_kpc=15.0, T_max=1e5,
                            show_scalebar=True):
        """
        plot the column-averaged gas metallicity in ZSUN, or with
        weight='line-emission' the emission-weighted oxygen abundance
        12 + log(O/H) (see get_channel_metallicity).

        Rendered as a field, not as an alpha overlay: hue carries the
        metallicity and brightness carries the column density, the same
        two-channel idiom as the rho-temp map in overlap_temp. Metallicity has
        no empty state the way the jet tracer does -- every cell carries some Z
        -- so an overlay taking its alpha from the field itself comes out
        opaque nearly everywhere and just hides the background.

        Parameters
        ----------
        lbox: box length
        slab_width: projection depth, default lbox
        imsize: Npixel of the image
        orientation: projection of 'xy','yz','xz', or 'faceon'/'edgeon' (also
            'face-on'/'edge-on') for the BH-centered disk frame of get_disk_frame;
            the disk views ignore center
        type, r_max_kpc, T_max: faceon/edgeon only, passed to get_disk_frame
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        show: whether to show the plot, boolean, default True
        range: color range of the hue; log10 Z in ZSUN, default (-1.3, 0.5) =
            0.05-3.2 ZSUN, or 12 + log(O/H) for weight='line-emission', default
            (7.5, 9.3)
        vmin, vmax: log color range for the column density (the brightness
            axis); default None (1 and 99 percentiles)
        weight: weighting passed to get_channel_metallicity, 'mass' (default),
            'volume', 'density_square', or 'line-emission', which also switches
            the quantity to 12 + log(O/H). Pixels with no weight (no gas, or for
            'line-emission' no emitting gas) are drawn black
        center: center of the box, default None (box center)
        background: if True (default) brightness tracks the column density; if
            False the map is drawn at flat brightness, which shows Z in the
            diffuse CGM that the density modulation would otherwise black out
        snapshot_jet: optional snapshot whose jet tracer is drawn as a contour on
            top of the map; reuses this method's slab_width/orientation/center/imsize
        contour_weight: 'mass' (default, column mass-weighted tracer fraction in
            [0,1]) or 'tracer' (column sum gasm*gasjet, can exceed 1)
        contour_levels: levels passed to ax.contour, default [1e-5]; units match
            contour_weight
        contour_color: contour color, default 'lightpink'
        t0: time offset for the title in Myr, default 0
        savefig_file: filename to save the figure, default None (not saving)
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        proj, center, coords = self._orient(orientation, center, type, r_max_kpc, T_max)
        if (coords is not None and snapshot_jet is not None
                and not os.path.samefile(snapshot_jet.fn, self.fn)):
            raise ValueError(
                "snapshot_jet must be this same snapshot for a face-on/edge-on map; "
                "another snapshot would need carrying into this one's disk frame")
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        line_emission = weight == 'line-emission'
        if range is None:
            range = (7.5, 9.3) if line_emission else (-1.3, 0.5)
        z_low, z_up = range[0], range[1]
        z_label = r'$12+\log({\rm O/H})$' if line_emission else r'$\log{Z}$ [$Z_\odot$]'

        channels = get_channel_metallicity(self.fn, center=center, lbox=lbox,
                                           slab_width=slab_width, imsize=imsize,
                                           orientation=proj, coords_override=coords, weight=weight)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        channels[0] *= self._sigma_factor(lbox, imsize)
        x = channels[0][channels[0] > 0]
        vmin0, vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
        if vmin is None:
            vmin = vmin0
        if vmax is None:
            vmax = vmax0

        # pixels with no weight have no value: draw them black explicitly rather
        # than leave a NaN hue to the colormap's float -> uint8 cast
        nodata = ~(channels[1] > 0)
        hue = np.where(nodata, 0.0, color.NL(channels[1], range=(z_low, z_up)))
        if background:
            bright = color.NL(channels[0], range=(vmin, vmax))
        else:
            cn0 = np.ones((imsize, imsize)) * 1e-6
            bright = color.NL(cn0, range=(-7, -6))
        img = metalmap(hue, np.where(nodata, 0.0, bright))

        #-------- create cmaps:
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        metal_array = 10 ** np.linspace(z_low, z_up, 100)
        Density_cmap, Metal_cmap = np.meshgrid(density_array, metal_array, indexing='ij')
        if background:
            cmap_density_metal = metalmap(color.NL(Metal_cmap, range=(z_low, z_up)),
                                          color.NL(Density_cmap, range=(vmin, vmax)))
        else:
            cmap_density_metal = metalmap(color.NL(Metal_cmap, range=(z_low, z_up)),
                                          color.NL(np.ones_like(Density_cmap) * 1e-6,
                                                   range=(-7, -6)))

        #---------
        if showbar == 'bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            map_ax = axes[0]
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            # as built: rows are density, cols are metallicity -> x=Z, y=Sigma
            axes[1].imshow(cmap_density_metal,
                           extent=[z_low, z_up, vmin, vmax], aspect=0.32, origin='lower')
            axes[1].set_xlabel(z_label, labelpad=2)
            axes[1].set_ylabel(r'$\log{\Sigma_{\rm gas}}$ ' + '\n' + r' [$M_\odot$ pc$^{-2}$])', labelpad=2)
        elif showbar == 'right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            map_ax = axes[0]
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            # transposed: rows become metallicity, cols density -> x=Sigma, y=Z
            axes[1].imshow(np.transpose(cmap_density_metal, axes=(1, 0, 2)),
                           extent=[vmin, vmax, z_low, z_up], aspect=4.1, origin='lower')
            axes[1].set_ylabel(z_label, labelpad=4)
            axes[1].set_xlabel(r'log ($\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$])', labelpad=2)
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
        elif showbar == 'none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            map_ax = ax
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = _blank_axes()
            map_ax = ax
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        if snapshot_jet is not None:
            _draw_jet_contour(map_ax, snapshot_jet, lbox, slab_width=slab_width,
                              orientation=proj, center=center,
                              coords_override=coords, imsize=imsize,
                              weight=contour_weight, levels=contour_levels,
                              contour_color=contour_color)

        return _finish(f, showbar, savefig_file, show)

    def overlap_sigma_velocity(self, lbox, slab_width=None, imsize=2000, orientation='xy', show=True,
                                showbar='bottom', range=(0, 300), vmin=None, vmax=None,
                                weight='density_square', center=None,
                                t0=0, scalebar_size=None, scalebar_label=None,
                                savefig_file=None,
                                show_scalebar=True):
        """
        plot line-of-sight velocity dispersion map (km/s, linear) overlaid on
        gas density+temp map.

        Parameters
        ----------
        lbox: box length
        slab_width: projection depth
        orientation: projection of 'xy','yz','xz'
        imsize: Npixel of the image
        show: whether to show the plot, boolean, default True
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        range: color range for sigma_v in km/s, default (0, 300)
        vmin, vmax: log color range for the background density, default None (1 and 99 percentiles)
        weight: weighting passed to get_channel_sigma_velocity, default 'density_square'
        center: center of the box, default None (box center)
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        if center is None:
            center = self.center
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        cn0 = np.ones((imsize, imsize)) * 1e-6  # dens placeholder
        cn1 = np.ones((imsize, imsize)) * 1e4   # temp placeholder
        t_low, t_up = 2.0, 7.0
        sv_low, sv_up = range[0], range[1]

        # gas rho temp background
        channels = get_channel_gas_rhotemp(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                           imsize=imsize, orientation=orientation)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        channels[0] *= self._sigma_factor(lbox, imsize)
        x = channels[0][channels[0] > 0]
        vmin0, vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
        if vmin is None:
            vmin = vmin0
        if vmax is None:
            vmax = vmax0
        img1 = color.CoolWarm(color.NL(channels[1], range=(t_low, t_up)),
                              color.NL(channels[0], range=(vmin, vmax)))

        # sigma_v foreground
        channels = get_channel_sigma_velocity(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                              imsize=imsize, orientation=orientation, weight=weight)
        img2 = velmap(color.N(channels[1], range=(sv_low, sv_up)),
                      color.NL(cn0, range=(-7, -6)))

        scale = color.N(channels[1], range=(sv_low, sv_up))
        img = overlay(img1, img2, 2 * np.nan_to_num(scale))

        # cmap for colorbar
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        sv_array = np.linspace(sv_low, sv_up, 100)
        Density_cmap, SV_cmap = np.meshgrid(density_array, sv_array, indexing='ij')
        cbar_sv = velmap(color.N(SV_cmap, range=(sv_low, sv_up)),
                         color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))

        if showbar == 'bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_sv, extent=[sv_low, sv_up, sv_low, sv_up], aspect=0.055)
            axes[1].set_xlabel(r'$\sigma_v$ [km s$^{-1}$]', labelpad=2)
            axes[1].set_yticks([])
        elif showbar == 'right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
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
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = _blank_axes()
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        return _finish(f, showbar, savefig_file, show)

    
    def overlap_sigma_velocity_coarse(self, lbox, coarse_size, slab_width=None,
                                      orientation='xy', show=True, showbar='bottom',
                                      range=(0, 300), vmin=None, vmax=None,
                                      weight='density_square', center=None,
                                      background=True, warm_only=False,
                                      snapshot_jet=None, contour_weight='tracer',
                                      contour_levels=[1e-4], contour_color='lightpink',
                                      t0=0, scalebar_size=None, scalebar_label=None,
                                      savefig_file=None,
                                      show_scalebar=True):
        """
        Coarse-grained line-of-sight velocity dispersion map (km/s) overlaid on
        gas density+temp background. Both layers are rendered at the coarse-grid
        resolution n_bins = max(1, round(lbox / coarse_size)) so that the
        per-bin dispersion is a true particle-level statistic rather than the
        per-kernel painted second moment of overlap_sigma_velocity.

        Parameters
        ----------
        lbox: box length
        coarse_size: cell edge in box units (REQUIRED; defines n_bins via lbox)
        slab_width: projection depth, default lbox
        orientation: 'xy','yz','xz'
        showbar: 'bottom' | 'right' | 'none' | 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        range: linear color range for sigma_v in km/s, default (0, 300)
        vmin, vmax: log color range for the background density; default = 1/99 percentiles
        weight: 'mass' or 'density_square'
        center: center of the box; default = self.center
        warm_only: if True, restrict the sigma_v calculation to gas cells with
            T < TEMP_HOT_MIN (=10**4.4 K), i.e. warm+cold gas only; the jet
            contour overlay is unaffected
        snapshot_jet: optional snapshot whose jet tracer is drawn as a contour on
            top of the map; the contour is rendered at the coarse grid resolution
            (imsize=n_bins) and reuses this method's slab_width/orientation/center
        contour_weight: 'tracer' (default, column sum gasm*gasjet, can exceed 1)
            or 'mass' (mass-weighted column average tracer fraction, in [0,1])
        contour_levels: levels passed to ax.contour, default [1e-4]; units match
            contour_weight (column units for 'tracer', fraction for 'mass')
        contour_color: contour color, default 'lightpink'
        t0: time offset for the title in Myr
        """
        _check_showbar(showbar)
        if coarse_size is None or coarse_size <= 0:
            raise ValueError("coarse_size (>0, in box units) is required")
        BoxSize = self.BoxSize
        if center is None:
            center = self.center
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        n_bins = max(1, int(round(lbox / coarse_size)))
        cn0 = np.ones((n_bins, n_bins)) * 1e-6
        t_low, t_up = 2.0, 7.0
        sv_low, sv_up = range[0], range[1]

        # coarse-grained sigma_v
        fg = get_channel_sigma_velocity_coarse(self.fn, center=center, lbox=lbox,
                                               slab_width=slab_width, coarse_size=coarse_size,
                                               orientation=orientation, weight=weight,
                                               temp_max=(TEMP_HOT_MIN if warm_only else None))
        img2 = velmap(color.N(fg[1], range=(sv_low, sv_up)),
                      color.NL(cn0, range=(-7, -6)))

        if background:
            # gas rho temp background at the coarse resolution
            bg = get_channel_gas_rhotemp(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                         imsize=n_bins, orientation=orientation)
            # painted mass per pixel -> Msun/pc^2 (resolution independent)
            bg[0] *= self._sigma_factor(lbox, n_bins)
            x = bg[0][bg[0] > 0]
            vmin0, vmax0 = (np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))) if x.size else (-5, 0)
            if vmin is None:
                vmin = vmin0
            if vmax is None:
                vmax = vmax0
            img1 = color.CoolWarm(color.NL(bg[1], range=(t_low, t_up)),
                                  color.NL(bg[0], range=(vmin, vmax)))
            scale = color.N(fg[1], range=(sv_low, sv_up))
            img = overlay(img1, img2, 2 * np.nan_to_num(scale))
        else:
            if vmin is None: vmin = -5
            if vmax is None: vmax = 0
            img = img2

        density_array = 10 ** np.linspace(vmin, vmax, 100)
        sv_array = np.linspace(sv_low, sv_up, 100)
        Density_cmap, SV_cmap = np.meshgrid(density_array, sv_array, indexing='ij')
        cbar_sv = velmap(color.N(SV_cmap, range=(sv_low, sv_up)),
                         color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))

        if showbar == 'bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            map_ax = axes[0]
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower', interpolation='nearest')
            axes[0].set_title(self._time_title(t0) + f'  ($n_{{bins}}$={n_bins})', fontsize=14)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_sv, extent=[sv_low, sv_up, sv_low, sv_up], aspect=0.055)
            axes[1].set_xlabel(r'$\sigma_v$ [km s$^{-1}$]', labelpad=2)
            axes[1].set_yticks([])
        elif showbar == 'right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            map_ax = axes[0]
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower', interpolation='nearest')
            axes[0].set_title(self._time_title(t0) + f'  ($n_{{bins}}$={n_bins})', fontsize=14)
            if show_scalebar:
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
            map_ax = ax
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower', interpolation='nearest')
            ax.set_title(self._time_title(t0) + f'  ($n_{{bins}}$={n_bins})', fontsize=14)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = _blank_axes()
            map_ax = ax
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower', interpolation='nearest')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        if snapshot_jet is not None:
            _draw_jet_contour(map_ax, snapshot_jet, lbox, slab_width=slab_width,
                              orientation=orientation, center=center, imsize=n_bins,
                              weight=contour_weight, levels=contour_levels,
                              contour_color=contour_color)

        return _finish(f, showbar, savefig_file, show)


    def overlap_sfr(self, lbox, slab_width=None, imsize=2000, orientation='xy', showbar='bottom',
                    show=True, range=(-3, 1), vmin=None, vmax=None, weight='sfr', center=None,
                    t0=0, scalebar_size=None, scalebar_label=None, savefig_file=None,
                    type='gas', r_max_kpc=15.0, T_max=1e5,
                    show_scalebar=True):
        """
        plot the star formation rate surface density on top of a gas density map.

        Drawn as an alpha overlay, unlike overlap_metallicity: star formation is
        sparse -- 99.8 % of gas cells have StarFormationRate exactly 0 -- so the
        overlay alpha is ~0 over almost the whole frame (median 15/255, 95 % of
        pixels below 30) and the density background shows through everywhere
        except where stars are actually forming. That is the case the overlay
        idiom is for.

        With weight='sfr' the map is Sigma_SFR in Msun/yr/kpc^2, converted from
        the painted per-pixel SFR by maps.base.sfr_surface_density_factor, so the
        colour range means the same thing at any imsize and can be read against
        published Kennicutt-Schmidt values.

        Resolution caveat: the painter clamps the smoothing length at one pixel,
        and the SMUGGLE star-forming cells are ~7 pc across, so they land in a
        single pixel at any practical imsize and the brightest pixels keep
        climbing with imsize (~30x in peak between imsize 125 and 2000 over a
        30 kpc box). The body of the map is stable -- the 99th percentile moves
        by under a factor 2 over the same range -- so read the colours, not the
        peak, and keep imsize fixed when comparing panels.

        Parameters
        ----------
        lbox: box length
        slab_width: projection depth
        orientation: projection of 'xy','yz','xz', or 'faceon'/'edgeon' (also
            'face-on'/'edge-on') for the BH-centered disk frame of get_disk_frame;
            the disk views ignore center
        type, r_max_kpc, T_max: faceon/edgeon only, passed to get_disk_frame
        imsize: Npixel of the image
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        show: whether to show the plot, boolean, default True
        range: log10 color range for Sigma_SFR in Msun/yr/kpc^2, default (-3, 1).
            With weight='mass' the quantity is instead the mass-weighted mean
            per-cell SFR and this range does not apply.
        vmin, vmax: color range for the density map in log scale, default None (1 and 99 percentiles)
        weight: weighting for the SFR map, 'sfr' (default, gives Sigma_SFR) or
            'mass' (mass-weighted mean of the per-cell StarFormationRate, which
            is not a surface density and is left unconverted)
        t0: time offset for the title in Myr, default 0
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        proj, center, coords = self._orient(orientation, center, type, r_max_kpc, T_max)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        cn0 = np.ones((imsize,imsize)) * 1e-6 # dens placeholder
        cn1 = np.ones((imsize,imsize)) * 1e4 # temp placeholder
        t_low, t_up = 2.0, 7.0 # 1e2K, 1e7K
        smin, smax = range

        # gas rho temp
        channels = get_channel_gas_rhotemp(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                   imsize=imsize, orientation=proj, coords_override=coords)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        channels[0] *= self._sigma_factor(lbox, imsize)
        x = channels[0][channels[0]>0]
        vmin0, vmax0 = np.log10(np.percentile(x,1)),np.log10(np.percentile(x,99))
        if vmin == None:
            vmin = vmin0
        if vmax == None:
            vmax = vmax0
        img1 = color.CoolWarm(color.NL(cn1, range=(t_low, t_up)), color.NL(channels[0], range=(vmin, vmax)))

        # SFR
        channels = get_channel_sfr(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                          imsize=imsize, sfrcolumn=-1, orientation=proj, coords_override=coords, weight=weight)
        if weight == 'sfr':
            # painted SFR per pixel -> Msun/yr/kpc^2 (resolution independent)
            channels[1] *= sfr_surface_density_factor(self.UnitLength, lbox, imsize)
        img2 = sfrmap(color.NL(channels[1], range=(smin, smax)), color.NL(cn0, range=(-7, -6)))

        scale = color.NL(channels[1], range=(smin, smax))
        img = overlay(img1, img2, 2 * np.nan_to_num(scale))

        # SFR colorbar
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        sfr_array = 10 ** np.linspace(smin, smax, 100)
        Density_cmap, Sfr_cmap = np.meshgrid(density_array, sfr_array, indexing='ij')
        cbar_sfr = sfrmap(color.NL(Sfr_cmap, range=(smin, smax)), color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))

        #---------
        if showbar == 'bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_sfr, extent=[smin, smax, smin, smax], aspect=0.32)
            axes[1].set_xlabel(r'$\log\Sigma_{\rm SFR}$ [$M_\odot$ yr$^{-1}$ kpc$^{-2}$]', labelpad=2)
            axes[1].set_yticks([])
        elif showbar == 'right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cbar_sfr, axes=(1, 0, 2)), extent=[smin, smax, smin, smax], aspect=4.1, origin='lower')
            axes[1].set_ylabel(r'$\log\Sigma_{\rm SFR}$ [$M_\odot$ yr$^{-1}$ kpc$^{-2}$]', labelpad=4)
            axes[1].set_xticks([])
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
        elif showbar == 'none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = _blank_axes()
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        return _finish(f, showbar, savefig_file, show)


    def overlap_random(self, mask_random, lbox, slab_width=None, imsize=2000, orientation='xy', showbar='bottom',
                        show=True, range=(-5,0), vmin=-2, vmax=2, center=None,
                        t0=0, scalebar_size=None, scalebar_label=None, savefig_file=None,
                        type='gas', r_max_kpc=15.0, T_max=1e5,
                        show_scalebar=True):
        """
        plot map of a random mask overlaid on top of gas density+temp map

        Parameters
        ----------
        mask_random: boolean array of the random mask, shape (number of gas particles in snapshot file)
        lbox: box length
        slab_width: projection depth
        orientation: projection of 'xy','yz','xz', or 'faceon'/'edgeon' (also
            'face-on'/'edge-on') for the BH-centered disk frame of get_disk_frame;
            the disk views ignore center
        type, r_max_kpc, T_max: faceon/edgeon only, passed to get_disk_frame
        imsize: Npixel of the image
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        show: whether to show the plot, boolean, default True
        range: color range for the random map in log scale, default (-5,0)
        vmin, vmax: color range for the density map in log scale, default None (1 and 99 percentiles)
        t0: time offset for the title in Myr, default 0
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        proj, center, coords = self._orient(orientation, center, type, r_max_kpc, T_max)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        cn0 = np.ones((imsize, imsize))*1e-6 # dens placeholder
        cn1 = np.ones((imsize, imsize))*1e4 # temp placeholder
        t_low, t_up = 2.0, 7.0 # 1e2K, 1e7K
        rmin, rmax = range

        # gas rho temp
        channels = get_channel_gas_rhotemp(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                   imsize=imsize, orientation=proj, coords_override=coords)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        channels[0] *= self._sigma_factor(lbox, imsize)
        x = channels[0][channels[0] > 0]
        vmin0, vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
        if vmin == None:
            vmin = vmin0
        if vmax == None:
            vmax = vmax0
        img1 = color.CoolWarm(color.NL(cn1, range=(t_low, t_up)), color.NL(channels[0], range=(vmin, vmax)))

        # random field
        channels = get_channel_random(self.fn, mask_random, center=center, lbox=lbox, slab_width=slab_width,
                                          imsize=imsize, orientation=proj, coords_override=coords)
        img2 = randommap(color.NL(channels[1], range=(rmin, rmax)), color.NL(cn0, range=(-7, -6)))

        scale = color.NL(channels[1], range=(rmin, rmax))
        img = overlay(img1, img2, 2 * np.nan_to_num(scale))

        # random field colorbar
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        r_array = 10 ** np.linspace(rmin, rmax, 100)
        Density_cmap, R_cmap = np.meshgrid(density_array, r_array, indexing='ij')
        cbar_random = randommap(color.NL(R_cmap, range=(rmin, rmax)), color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))

        #---------
        if showbar == 'bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cbar_random, extent=[rmin, rmax, rmin, rmax], aspect=0.32)
            axes[1].set_xlabel(r'log random', labelpad=2)
            axes[1].set_yticks([])
        elif showbar == 'right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cbar_random, axes=(1, 0, 2)), extent=[rmin, rmax, rmin, rmax], aspect=4.1, origin='lower')
            axes[1].set_ylabel(r'log random', labelpad=4)
            axes[1].set_xticks([])
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
        elif showbar == 'none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar == 'blank':
            f, ax = _blank_axes()
            ax.imshow(img, extent=[0, lbox, 0, lbox], origin='lower')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        return _finish(f, showbar, savefig_file, show)



    def overlap_temp_stars(self, lbox, slab_width=None, imsize=2000, orientation='xy', showbar='bottom', show=True, savefig_file=None, t0=0,
                            tmin=2.5, tmax=7.0, vmin=-2, vmax=2, center=None, age_cut=False,
                            scalebar_size=None, scalebar_label=None,
                            show_scalebar=True):
        """
        plot density+temperature map with star particles overlaid

        Parameters
        ----------
        lbox: box length
        slab_width: projection depth
        orientation: projection of 'xy','yz','xz'
        imsize: Npixel of the image
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        show: whether to show the plot, boolean, default True
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        tmin, tmax: color range for the temperature map in log scale, default (2.5, 7.0)
        vmin, vmax: color range for the density map in log scale, default (-2, 2)
        center: center of the box, default None (box center)
        age_cut: whether to apply age cut (1 Myr) for the star particles, boolean, default False
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        if center is None:
            center = self.center
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        cn0 = np.ones((imsize, imsize)) * 1e-6 # dens placeholder
        cn1 = np.ones((imsize, imsize)) * 1e4 # temp placeholder
        t_low, t_up = tmin, tmax

        # gas rho temp
        channels = get_channel_gas_rhotemp(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                   imsize=imsize, orientation=orientation)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        channels[0] *= self._sigma_factor(lbox, imsize)
        x = channels[0][channels[0] > 0]
        vmin0,vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
        if vmin == None:
            vmin = vmin0
        if vmax == None:
            vmax = vmax0
        img1 = color.CoolWarm(color.NL(channels[1], range=(t_low, t_up)), color.NL(channels[0], range=(vmin, vmax)))

        stars_coords, stars_mass = get_channel_stars(self.fn,center=center,lbox=lbox,slab_width=slab_width,
                                   imsize=imsize, orientation=orientation, age_cut=age_cut)
        coord_shift = np.array(center) - 0.5 * lbox
        
        #-------- create cmaps:
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        temperature_array = 10 ** np.linspace(t_low, t_up, 100)
        Density_cmap, Temperature_cmap = np.meshgrid(density_array, temperature_array, indexing='ij')
        
        cmap_density_temperature = color.CoolWarm(color.NL(Temperature_cmap, range=(t_low, t_up)), color.NL(Density_cmap, range=(vmin, vmax)))

        #---------
        fontprop = fm.FontProperties(size=12)

        def _plot_stars(target_ax):
            target_ax.imshow(img1, extent=[0, lbox, 0, lbox], origin='lower')
            if len(stars_mass) > 0:
                target_ax.scatter(stars_coords[0] - coord_shift[0], stars_coords[1] - coord_shift[1],
                                  c='yellow', s=25 * (stars_mass / stars_mass.max()) ** 2, marker='*')

        if showbar=='bottom':
            f, axes = plt.subplots(2, 1, height_ratios=[0.93, 0.2], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.3)
            _plot_stars(axes[0])
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cmap_density_temperature, extent=[t_low, t_up, vmin, vmax], aspect=0.32, origin='lower')
            axes[1].set_xlabel(r'log $T$ [K]', labelpad=2)
            axes[1].set_ylabel(r'$\log{\Sigma_{\rm gas}}$ ' + '\n' + r' [$M_\odot$ pc$^{-2}$])', labelpad=2)
        elif showbar=='right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            _plot_stars(axes[0])
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cmap_density_temperature, axes=(1, 0, 2)),
                           extent=[vmin, vmax, t_low, t_up], aspect=4.1, origin='lower')
            axes[1].set_ylabel('log (temperature [K])', labelpad=4)
            axes[1].set_xlabel(r'log ($\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$])', labelpad=2)
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
        elif showbar=='none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            _plot_stars(ax)
            ax.set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar=='blank':
            f, ax = _blank_axes()
            _plot_stars(ax)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        return _finish(f, showbar, savefig_file, show)

    def overlap_coolingtime(self, lbox, slab_width=None, imsize=2000, orientation='xy', show=True, showbar='bottom',
                    range=(-1, 5), vmin=None, vmax=None, weight='none', t0=0, postprocessing=False,
                    center=None, savefig_file=None,
                    scalebar_size=None, scalebar_label=None,
                    type='gas', r_max_kpc=15.0, T_max=1e5,
                    show_scalebar=True):
        """
        plot cooling-time map overlaid on top of gas density+temp map

        Parameters
        ----------
        lbox: box length
        slab_width: projection depth
        orientation: projection of 'xy','yz','xz', or 'faceon'/'edgeon' (also
            'face-on'/'edge-on') for the BH-centered disk frame of get_disk_frame;
            the disk views ignore center
        type, r_max_kpc, T_max: faceon/edgeon only, passed to get_disk_frame
        imsize: Npixel of the image
        show: whether to show the plot, boolean, default True
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show_scalebar: draw the scalebar, default True; independent of showbar
        range: color range for the cooling time in log scale, default (-1, 5)
        vmin, vmax: color range for the density map in log scale, default None (1 and 99 percentiles)
        weight: weighting for the cooling time map, default 'none'
        t0: time offset for the title in Myr, default 0
        center: center of the box, default None (box center)
        savefig_file: filename to save the figure, default None (not saving)
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        proj, center, coords = self._orient(orientation, center, type, r_max_kpc, T_max)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        cn0 = np.ones((imsize,imsize)) * 1e-6 # dens placeholder
        cn1 = np.ones((imsize,imsize)) * 1e4 # temp placeholder
        t_low, t_up = 2.0, 7.0 # 1e2K, 1e7K

        # cooling time
        channels = get_channel_coolingtime(self.fn, center=center, lbox=lbox, slab_width=slab_width,
                                   imsize=imsize, orientation=proj, coords_override=coords, postprocessing=postprocessing,  weight=weight,)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        channels[0] *= self._sigma_factor(lbox, imsize)
        x = channels[0][channels[0]>0]
        vmin0, vmax0 = np.log10(np.percentile(x,1)),np.log10(np.percentile(x,99))
        if vmin == None:
            vmin = vmin0
        if vmax == None:
            vmax = vmax0
        img1 = color.CoolWarm(color.NL(cn1, range=(t_low, t_up)), color.NL(channels[0], range=(vmin, vmax)))


        img2 = jetmap(color.NL(channels[1], range=range), color.NL(cn0, range=(-7, -6)))

        cooltime_array = 10 ** np.linspace(range[0], range[1], 100)
        density_array = 10 ** np.linspace(vmin,vmax, 100)
        Density_cmap, Cooltime_cmap = np.meshgrid(density_array, cooltime_array, indexing='ij')
        cmap_cooltime = jetmap(color.NL(Cooltime_cmap, range=range),color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7,-6)))

        if showbar=='bottom':
            f,axes = plt.subplots(2, 1, height_ratios=[0.93, 0.1], figsize=(5.2, 5 / 0.7))
            f.subplots_adjust(hspace=0.1)
            axes[0].imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(cmap_cooltime, extent=[range[0], range[1], range[0], range[1]], aspect=0.055)
            axes[1].set_xlabel(r'$\log{t_\text{cool}}$', labelpad=2, fontsize=13)
            axes[1].set_yticklabels([])
            axes[1].set_yticks([])
        elif showbar=='right':
            f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.1])
            axes[0].imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            axes[0].set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
            axes[0].set_xticks([]); axes[0].set_yticks([])

            axes[1].imshow(np.transpose(cmap_cooltime, axes=(1, 0, 2)),
                           extent=[range[0], range[1], range[1], range[0]], aspect='auto', origin='lower')
            axes[1].set_ylabel(r'$\log{t_\text{cool}}$', labelpad=4, fontsize=13)
            axes[1].set_xticks([])
            axes[1].yaxis.tick_right()
            axes[1].yaxis.set_label_position('right')
        elif showbar=='none':
            f, ax = plt.subplots(1, 1, figsize=(5, 5))
            ax.imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            ax.set_title(self._time_title(t0), fontsize=18)
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
            ax.set_xticks([]); ax.set_yticks([])
        elif showbar=='blank':
            f, ax = _blank_axes()
            ax.imshow(img2, extent=[0, lbox, 0, lbox], origin='lower')
            if show_scalebar:
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

        return _finish(f, showbar, savefig_file, show)


def _draw_jet_contour(ax, snapshot_jet, lbox, slab_width=None, orientation='xy',
                      center=None, imsize=2000, weight='tracer',
                      levels=[1e-4], contour_color='lightpink', linewidths=1.5,
                      coords_override=None):
    """
    Overlay a jet-tracer contour on an axis that already shows a map spanning the
    box extent [0, lbox, 0, lbox] (any overlap_* background).

    No value clipping is applied: the contour is drawn directly on the
    get_channel_jet_tracer output and is controlled entirely by `levels`. This
    differs from overlap_jet_contour, which clips channels_jet to range_jet —
    that clipping creates spurious inner contours when contour levels fall
    above the clip floor, because the clipped region becomes a 1e-24 "moat" the
    contour also has to trace around.

    weight selects the get_channel_jet_tracer mode:
        'tracer' (default, matches overlap_jet_contour): channels[1] is the
            SPH-painted column sum of the tracer, sum(gasjet) per pixel — can
            far exceed 1 and depends on imsize; level value is in those units.
        'mass': channels[1] is the column-mass-weighted average tracer fraction
            sum(gasm * gasjet) / sum(gasm), bounded in [0, 1]; level value is
            then a dimensionless mass fraction.
        'normalized': tracer mass per kpc^2 / snapshot's total tracer mass;
            levels in kpc^-2.

    imsize is the grid resolution for the jet-tracer channel; pass the calling
    map's own resolution so the contour matches it (e.g. n_bins for the coarse map).

    coords_override: snapshot_jet's PartType0 coords in the calling map's frame,
    for face-on/edge-on maps (pass that map's projection as `orientation`).
    """
    if center is None:
        center = snapshot_jet.center
    channels_jet = get_channel_jet_tracer(snapshot_jet.fn, center=center, lbox=lbox,
                                          slab_width=slab_width, imsize=imsize,
                                          jetcolumn=-1, orientation=orientation,
                                          weight=weight, coords_override=coords_override)
    # Pass explicit pixel centers rather than extent=. ax.contour with
    # extent= and the default origin=None puts channels_jet[0,0] at (0,0) and
    # [-1,-1] at (lbox,lbox), while imshow(extent=[0,lbox,0,lbox]) reads the
    # extent as outer pixel boundaries, i.e. centers at (i+0.5)*lbox/imsize.
    # The two grids then differ by up to half a cell, which is visible when
    # imsize is the coarse n_bins.
    cen = (np.arange(imsize) + 0.5) * lbox / imsize
    ax.contour(cen, cen, channels_jet[1], levels=levels,
               colors=contour_color, linewidths=linewidths)


def overlap_jet_contour(snapshot_turb, snapshot_jet, lbox, slab_width=None, imsize=2000, orientation='xy', showbar='bottom', show_BH=False,
                    show=True, vmin=None, vmax=None, center=None, savefig_file=None, t0=15, range_jet=(1e-4,2e-4), levels=1,
                        contour_color='lightpink', scalebar_size=None, scalebar_label=None,
                        show_scalebar=True):
    _check_showbar(showbar)
    assert abs(snapshot_jet.time - snapshot_turb.time) < 0.03
    if snapshot_turb.BoxSize == snapshot_jet.BoxSize:
        BoxSize = snapshot_turb.BoxSize
    else:
        raise('box sizes are not the same')
    
    if center is None:
        if snapshot_turb.center.all() == snapshot_jet.center.all():
            center = snapshot_turb.center
        else:
            raise('center is not the same for the snapshots, specify it as an argument')

    if scalebar_size is None:
        scalebar_size = _nice_scalebar_size(lbox)
    if scalebar_label is None:
        scalebar_label = f'{scalebar_size:g}'

    cn0 = np.ones((imsize,imsize)) * 1e-6 # dens placeholder
    cn1 = np.ones((imsize,imsize)) * 1e4 # temp placeholder
    t_low, t_up = 2.0, 7.0 # 1e2K, 1e7K
    
    # gas rho temp
    channels = get_channel_gas_rhotemp(snapshot_turb.fn,center=center,lbox=lbox,slab_width=slab_width,
                               imsize=imsize,orientation=orientation)
    # painted mass per pixel -> Msun/pc^2 (resolution independent)
    channels[0] *= snapshot_turb._sigma_factor(lbox, imsize)
    x = channels[0][channels[0] > 0]
    vmin0, vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
    if vmin == None:
        vmin = vmin0
    if vmax == None:
        vmax = vmax0
    img1 = color.CoolWarm(color.NL(cn1, range=(t_low, t_up)), color.NL(channels[0], range=(vmin, vmax)))
    
    # jet tracer
    channels_jet = get_channel_jet_tracer(snapshot_jet.fn, center=center, lbox=lbox, slab_width=slab_width,
                                      imsize=imsize, jetcolumn=-1, orientation=orientation)
    channels_jet[channels_jet < range_jet[0]] = 1e-24
    channels_jet[channels_jet > range_jet[1]] = 1e-24

    density_array = 10 ** np.linspace(vmin, vmax, 100)
    jet_array = 10 ** np.linspace(range_jet[0], range_jet[1], 100)
    Density_cmap, Jet_cmap = np.meshgrid(density_array, jet_array, indexing='ij')
    cmap_density = color.CoolWarm(color.NL(np.ones_like(Jet_cmap) * 10 ** np.mean(range_jet),range=range_jet),color.NL(Density_cmap.T, range=(vmin,vmax)))

    #---------
    if showbar=='bottom':
        f,axes = plt.subplots(2, 1, height_ratios=[0.93, 0.1], figsize=(5.2, 5 /0.7))
        axes[0].imshow(img1, extent=[0, lbox, 0, lbox], origin='lower')
        axes[0].set_title(snapshot_jet._time_title(t0), fontsize=18)
        axes[0].contour(channels_jet[1], extent=[0, lbox, 0, lbox], levels=levels, colors=contour_color, linewidths=1.5)

        if show_BH:
            inner = Circle((lbox / 2, lbox / 2), 30, ec='black', fc="none", lw=2, ls= '--')
            outer = Circle((lbox / 2, lbox / 2), 90, ec='black', fc="none", lw=2, ls= '-')
            axes[0].add_patch(inner)
            axes[0].add_patch(outer)

        if show_scalebar:
            add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
        axes[0].set_xticks([]); axes[0].set_yticks([])

        axes[1].imshow(cmap_density, extent=[vmin, vmax, 0, 1], aspect=0.4)
        axes[1].set_yticks([])
        axes[1].set_xlabel(r'log $\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$]', labelpad=2, fontsize=13)
        plt.tight_layout()

    elif showbar=='right':
        f, axes = plt.subplots(1, 2, figsize=(7, 5), width_ratios=[0.4, 0.05], gridspec_kw={'wspace': 0.02})
        axes[0].imshow(img1,extent=[0, lbox, 0, lbox], origin='lower')
        axes[0].set_title(snapshot_jet._time_title(t0), fontsize=18)
        axes[0].contour(channels_jet[1], extent=[0, lbox, 0, lbox],levels=levels, colors=contour_color, linewidths=1.5)

        if show_BH:
            inner = Circle((lbox / 2, lbox / 2), 30, ec='black', fc="none", lw=2, ls= '--')
            outer = Circle((lbox / 2, lbox / 2), 90, ec='black', fc="none", lw=2, ls= '-')
            axes[0].add_patch(inner)
            axes[0].add_patch(outer)

        if show_scalebar:
            add_scalebar(axes[0], lbox, size=scalebar_size, label=scalebar_label)
        axes[0].set_xticks([]); axes[0].set_yticks([])

        axes[1].imshow(np.transpose(cmap_density, axes=(1, 0, 2)), extent=[t_low, t_up, vmin, vmax], aspect=10, origin='lower')
        axes[1].set_xticks([])
        axes[1].set_ylabel(r'log ($\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$])', labelpad=2)
        axes[1].yaxis.tick_right()
        axes[1].yaxis.set_label_position('right')

    elif showbar=='none':
        f,ax = plt.subplots(1, 1, figsize=(5,5))
        ax.imshow(img1,extent=[0, lbox, 0, lbox], origin='lower')
        ax.set_title(snapshot_jet._time_title(t0), fontsize=18)
        ax.contour(channels_jet[1], extent=[0, lbox, 0, lbox],levels=levels, colors=contour_color, linewidths=1.5)
        if show_scalebar:
            add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
        ax.set_xticks([]); ax.set_yticks([])

    elif showbar=='blank':
        f, ax = _blank_axes()
        ax.imshow(img1,extent=[0, lbox, 0, lbox], origin='lower')
        ax.contour(channels_jet[1], extent=[0, lbox, 0, lbox], levels=levels, colors=contour_color, linewidths=1.5)
        if show_scalebar:
            add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)

    return _finish(f, showbar, savefig_file, show)
