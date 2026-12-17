from .. import (unit_velocity, unit_length, unit_mass, unit_time_in_megayr, PROTONMASS, BOLTZMANN, mu, GAMMA, get_time_from_snap, get_time_title, rho_to_numdensity, _make_gif, megayear, get_center_vec, TEMP_HOT_MIN, get_disk_frame)
from .base import *
from .base import _nice_scalebar_size, _check_showbar, SHOWBAR_OPTIONS
from .base import surface_density_factor, project_vector
from ..gas.general import *
from .get_channel import *
from .onepanel import _draw_jet_contour

import matplotlib.font_manager as fm
from matplotlib.patches import Rectangle, ConnectionPatch, FancyArrowPatch
from matplotlib.ticker import MaxNLocator
from matplotlib import patheffects
import warnings

class snapshot2:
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

    def _time_title(self, t0=0):
        if abs(self.redshift) < 1e-6:
            return r'$t=$%.2f Myr' % (self.time - t0)
        else:
            return r'$z=$%.4f' % self.redshift

    def _sigma_factor(self, lbox, imsize):
        """
        Multiplier turning a painted mass channel into a surface density in
        Msun/pc^2. See maps.base.surface_density_factor: the channel builders
        paint particle mass, so channels[0] is mass per pixel in code units and
        scales as 1/imsize^2 until it is divided by the pixel area.
        """
        return surface_density_factor(self.UnitLength, self.UnitMass, lbox, imsize)

    def _length_unit_label(self):
        """
        Best-guess unit string for self.UnitLength, used only for panel labels.
        Returns 'pc', 'kpc', 'Mpc', or 'code' when it matches none of them.
        """
        PC_IN_CM = 3.08568e18
        for name, cm in (('pc', PC_IN_CM), ('kpc', 1e3 * PC_IN_CM), ('Mpc', 1e6 * PC_IN_CM)):
            if abs(self.UnitLength / cm - 1.0) < 0.1:
                return name
        return 'code'


    def overlap2_jet_temp(self, lbox, slab_width=None, imsize=2000, orientation='xy', show=True, center=None, cmap_jet='plasma', showbar='bottom', title='', vmin=-2, vmax=2, jmin=-5, jmax=-0, tmin=2.5, tmax=7, savefig_file=None, t0=0,
                            scalebar_size=None, scalebar_label=None,
                            type='gas', r_max_kpc=15.0, T_max=1e5, weight='tracer'):
        """
        plot jet map together with gas density+temp map

        Parameters
        ----------
        lbox: box length
        slab_width: projection depth
        imsize: Npixel of the image
        orientation: projection of 'xy','yz','xz', or 'disk' for the edge-on view
            of the disk-aligned frame from get_disk_frame (disk normal along the
            image vertical, so the disk lies edge-on across the panel)
        showbar: colorbar placement, one of 'bottom', 'right', 'none', 'blank'
        show: whether to show the plot, boolean, default True
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        tmin, tmax: color range for the temperature map in log scale, default (2.5, 7.0)
        jmin, jmax: color range for the jet map in log scale, default (-5, 0)
        vmin, vmax: color range for the density map in log scale, default None (1 and 99 percentiles)
        center: center of the box, default None (box center). Ignored with a
            warning when orientation='disk', which always centers on the BH.
        type: {'gas', 'stars'}. orientation='disk' only. Which population defines
            the disk normal. 'stars' always recomputes the axis from PartType4,
            ignoring the gas-aligned RotatedCoordinates when present.
        r_max_kpc: kpc. orientation='disk' only. Only particles within this radius
            of the BH define the disk normal; pass None to use all of them.
        T_max: K. orientation='disk' only. Upper temperature cut on the gas that
            sets the axis (type='gas').
        weight: passed to get_channel_jet_tracer, default 'tracer';
            'normalized' to compare jet and radio-mode runs
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
        normalized = weight == 'normalized'
        coords_disk = None
        if orientation == 'disk':
            # Rotate into the BH-centered disk frame (normal -> +z) and project
            # along y, so the disk normal stays vertical in the image.
            with h5py.File(self.fn, 'r') as part:
                coords_disk, _, _ = get_disk_frame(part, T_max=T_max,
                                                   r_max_kpc=r_max_kpc, type=type)
            orientation = 'xz'
            if center is not None:
                # A box-frame center would select no cells in the disk frame and
                # blow up downstream on an empty array, so drop it rather than fail.
                warnings.warn(
                    "orientation='disk' already centers on the black hole; "
                    "the center argument is ignored.", stacklevel=2)
            center = np.zeros(3)
        elif orientation not in ('xy', 'yz', 'xz'):
            raise ValueError(
                f"orientation must be one of ('xy', 'yz', 'xz', 'disk'), got {orientation!r}"
            )
        elif center is None:
            center = self.center
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'
        t_low, t_up = tmin, tmax
        
        cn0 = np.ones((imsize,imsize))*1e-6 # dens placeholder
        cn1 = np.ones((imsize,imsize)) * 10 ** np.mean([t_low, t_up]) # temp placeholder
        
        
        #---------

        #f.tight_layout()
        # gas rho temp
        channels = get_channel_gas_rhotemp(self.fn,center=center,lbox=lbox,slab_width=slab_width,
                                   imsize=imsize,orientation=orientation,
                                   coords_override=coords_disk)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        channels[0] *= self._sigma_factor(lbox, imsize)

        x = channels[0][channels[0]>0]
        
        vmin0,vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
        if vmin == None:
            vmin = vmin0
        if vmax == None:
            vmax = vmax0
            
        img_dens = color.CoolWarm(color.NL(cn1,range=(t_low,t_up)),color.NL(channels[0], range=(vmin,vmax)))
        img_temp = color.CoolWarm(color.NL(channels[1],range=(t_low,t_up)),color.NL(cn0, range=(-7,-6)))
        img_2field = color.CoolWarm(color.NL(channels[1],range=(t_low,t_up)),color.NL(channels[0], range=(vmin,vmax)))
        
        # jet tracer
        jetmap = make_colormap(cmap_jet)
        channels = get_channel_jet_tracer(self.fn,center=center,lbox=lbox,slab_width=slab_width,
                                          imsize=imsize,jetcolumn=-1,orientation=orientation,
                                          coords_override=coords_disk, weight=weight)

        _img_jet = jetmap(color.NL(channels[1],range=(jmin, jmax)),color.NL(cn0, range=(-7,-6)))
        scale = color.NL(channels[1],range=(jmin, jmax))
        img_jet = overlay(img_dens,_img_jet,1 * np.nan_to_num(scale))
        
        #-------- create cmaps:
        density_array = 10 ** np.linspace(vmin,vmax, 100)
        temperature_array = 10 ** np.linspace(t_low,t_up, 100)
        jet_array = 10 ** np.linspace(jmin, jmax, 100)
        Density_cmap, Temperature_cmap = np.meshgrid(density_array, temperature_array, indexing='ij')
        Density_cmap, Jet_cmap = np.meshgrid(density_array, jet_array, indexing='ij')
        
        cmap_density_temperature = color.CoolWarm(color.NL(Temperature_cmap,range=(t_low,t_up)),color.NL(Density_cmap, range=(vmin,vmax)))

        cmap_density = color.CoolWarm(color.NL(np.ones_like(Temperature_cmap) * 10 ** np.mean([t_low, t_up]),range=(t_low,t_up)),color.NL(Density_cmap.T, range=(vmin,vmax)))
        cmap_jet = jetmap(color.NL(Jet_cmap, range=(jmin, jmax)),color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7,-6)))

        
        # scale_cmap = color.NL(Jet_cmap,range=(-5,0))
        # cmap_density_jet = overlay(cmap_density, cmap_jet, 0.2 * np.nan_to_num(scale_cmap))
        #---------
        fields = [img_jet, img_2field]
        labels = [r'Density + Jet Tracer', r'Density + Temperature']

        if showbar == 'bottom':
            f,axes = plt.subplots(3,2, width_ratios=[0.5, 0.5], height_ratios=[0.92, 0.05, 0.05], figsize=(11,7))
            f.subplots_adjust(hspace=0.5,wspace=0.3)
            for i in range(0,len(fields)):
                ax = axes[0][i]
                ax.imshow(fields[i],extent=[0,lbox,0,lbox],origin='lower')
                ax.text(0.05,0.9,labels[i],color='white',fontsize=15,weight="bold", transform=ax.transAxes)
                if i==0:
                    ax.set_title(title, fontsize=15)
                if i==1:
                    ax.set_title(self._time_title(t0), fontsize=15)
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
                ax.set_xticks([]); ax.set_yticks([])
            axes[1][0].imshow(cmap_jet, extent=[jmin, jmax, jmin, jmax], aspect=0.055)
            axes[1][0].set_xlabel(NORMALIZED_TRACER_LABEL if normalized else r'$\log{X_\text{jet}}$',
                                  labelpad=2, fontsize=13)
            axes[1][0].set_yticklabels([])
            axes[1][0].set_yticks([])
            axes[2][0].imshow(cmap_density, extent=[vmin, vmax, vmin, vmax], aspect=0.055)
            axes[2][0].set_yticklabels([])
            axes[2][0].set_yticks([])
            axes[2][0].set_xlabel(r'log $\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$]', labelpad=2, fontsize=13)

            gs = axes[1, 1].get_gridspec()
            for ax in axes[1:, -1]:
                ax.remove()
            axbig = f.add_subplot(gs[1:, -1])
            axbig.imshow(cmap_density_temperature, extent=[t_low, t_up, vmin, vmax], aspect=0.4, origin='lower')
            axbig.set_xlim(t_low, t_up)
            axbig.set_xlabel(r'$\log T$ [K]', labelpad=2, fontsize=13)
            axbig.set_ylabel(r'log $\Sigma_{\rm gas}$ ' + '\n' + r' [$M_\odot$ pc$^{-2}$]', labelpad=2, fontsize=13)

        elif showbar == 'right':
            f,axes = plt.subplots(1,5, width_ratios=[0.07, 0.07, 0.3, 0.3, 0.11], figsize=(16,5))
            f.subplots_adjust(hspace=0.5,wspace=0.01)
            for i in range(0,len(fields)):
                ax = axes[i+2]
                ax.imshow(fields[i],extent=[0,lbox,0,lbox],origin='lower')
                ax.text(0.05,0.9,labels[i],color='white',fontsize=15,weight="bold", transform=ax.transAxes)
                if i==0:
                    ax.set_title(title, fontsize=15)
                if i==1:
                    ax.set_title(self._time_title(t0), fontsize=15)
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
                ax.set_xticks([]); ax.set_yticks([])
            # origin='lower' with an ascending y-extent so the bar reads low at the
            # bottom, high at the top; extent=[.., jmax, jmin] alone inverts the axis
            axes[0].imshow(np.transpose(cmap_jet, axes=(1,0,2)), extent=[jmin, jmax, jmin, jmax],
                           origin='lower', aspect=18)
            axes[0].set_ylabel(NORMALIZED_TRACER_LABEL if normalized else r'$\log{X_\text{jet}}$', labelpad=2)
            axes[0].set_xticklabels([])
            axes[3].set_yticks([])
            axes[1].imshow(np.transpose(cmap_density, axes=(1,0,2)), extent=[vmin, vmax, vmin, vmax], aspect=18, origin='lower')
            axes[1].set_xticklabels([])
            axes[1].set_xticks([])
            axes[1].set_ylabel(r'log ($\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$])', labelpad=2)

            axes[4].imshow(np.transpose(cmap_density_temperature, axes=(1,0,2)), extent=[vmin, vmax, t_low, t_up], aspect=4.3, origin='lower')
            axes[4].set_ylabel('log (temperature [K])', labelpad=4)
            axes[4].set_xlabel(r'log ($\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$])', labelpad=2)
            axes[4].yaxis.tick_right()
            axes[4].yaxis.set_label_position('right')

        elif showbar == 'none':
            f,axes = plt.subplots(1,2, width_ratios=[0.5, 0.5], figsize=(11,7*0.92))
            f.subplots_adjust(wspace=0.3)
            for i in range(0,len(fields)):
                ax = axes[i]
                ax.imshow(fields[i],extent=[0,lbox,0,lbox],origin='lower')
                ax.text(0.05,0.9,labels[i],color='white',fontsize=15,weight="bold", transform=ax.transAxes)
                if i==0:
                    ax.set_title(title, fontsize=15)
                if i==1:
                    ax.set_title(self._time_title(t0), fontsize=15)
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
                ax.set_xticks([]); ax.set_yticks([])

        elif showbar == 'blank':
            f,axes = plt.subplots(1,2, width_ratios=[0.5, 0.5], figsize=(11,7*0.92))
            f.subplots_adjust(wspace=0.3)
            for i in range(0,len(fields)):
                ax = axes[i]
                ax.imshow(fields[i],extent=[0,lbox,0,lbox],origin='lower')
                ax.set_xticks([]); ax.set_yticks([])

        if savefig_file is not None:
            plt.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show == True:
            plt.show()
        else:
            plt.close()
        return f


    def overlap2_disk_temp(self, lbox, slab_width=None, imsize=2000,
                            showbar='bottom', show=True, savefig_file=None, t0=0,
                            tmin=2.5, tmax=7.0, vmin=-2, vmax=2, title='',
                            T_max=1e5, r_max_kpc=15.0, type='gas',
                            scalebar_size=None, scalebar_label=None):
        """
        Two-panel face-on and edge-on density+temperature maps using disk-aligned
        coordinates from get_disk_frame (BH-centered; falls back to cold-gas
        angular momentum within r_max_kpc when PartType0/RotatedCoordinates is
        absent).

        Parameters
        ----------
        lbox, slab_width, imsize : projection geometry (same as overlap_temp)
        showbar : 'bottom' | 'right' | 'none' | 'blank'
        tmin, tmax : log temperature range for color
        vmin, vmax : log density range for color (None -> 1/99 percentile auto)
        T_max : K. Upper temperature cut on the gas that sets the axis (type='gas').
        r_max_kpc : kpc. Only particles within this radius of the BH define the
            disk normal; pass None to use all of them.
        type : {'gas', 'stars'}. Which population sets the disk normal. 'stars'
            always recomputes the axis from PartType4, ignoring the gas-aligned
            RotatedCoordinates when present.
        title : optional title above the face-on panel
        """
        _check_showbar(showbar)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'
        t_low, t_up = tmin, tmax

        with h5py.File(self.fn, 'r') as part:
            coords_disk, _, axis_info = get_disk_frame(part, T_max=T_max,
                                                       r_max_kpc=r_max_kpc, type=type)

        center_zero = np.zeros(3)
        ch_face = get_channel_gas_rhotemp(self.fn, center=center_zero, lbox=lbox,
                                           slab_width=slab_width, imsize=imsize,
                                           orientation='xy', coords_override=coords_disk)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        ch_face[0] *= self._sigma_factor(lbox, imsize)
        ch_edge = get_channel_gas_rhotemp(self.fn, center=center_zero, lbox=lbox,
                                           slab_width=slab_width, imsize=imsize,
                                           orientation='xz', coords_override=coords_disk)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        ch_edge[0] *= self._sigma_factor(lbox, imsize)

        if vmin is None or vmax is None:
            x = ch_face[0][ch_face[0] > 0]
            vmin0, vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
            if vmin is None: vmin = vmin0
            if vmax is None: vmax = vmax0

        img_face = color.CoolWarm(color.NL(ch_face[1], range=(t_low, t_up)),
                                   color.NL(ch_face[0], range=(vmin, vmax)))
        img_edge = color.CoolWarm(color.NL(ch_edge[1], range=(t_low, t_up)),
                                   color.NL(ch_edge[0], range=(vmin, vmax)))

        density_array = 10 ** np.linspace(vmin, vmax, 100)
        temperature_array = 10 ** np.linspace(t_low, t_up, 100)
        Density_cmap, Temperature_cmap = np.meshgrid(density_array, temperature_array, indexing='ij')
        cmap_density_temperature = color.CoolWarm(color.NL(Temperature_cmap, range=(t_low, t_up)),
                                                   color.NL(Density_cmap, range=(vmin, vmax)))

        fields = [img_face, img_edge]
        labels = ['Face-on', 'Edge-on']
        extent = [-lbox / 2, lbox / 2, -lbox / 2, lbox / 2]

        if showbar == 'bottom':
            f, axes = plt.subplots(2, 2, width_ratios=[0.5, 0.5],
                                    height_ratios=[0.85, 0.18], figsize=(11, 6.5))
            f.subplots_adjust(hspace=0.35, wspace=0.05)
            for i in range(2):
                ax = axes[0][i]
                ax.imshow(fields[i], extent=extent, origin='lower')
                ax.text(0.05, 0.92, labels[i], color='white', fontsize=15,
                        weight='bold', transform=ax.transAxes)
                if i == 0:
                    ax.set_title(title, fontsize=15)
                if i == 1:
                    ax.set_title(self._time_title(t0), fontsize=15)
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
                ax.set_xticks([]); ax.set_yticks([])
            gs = axes[1, 0].get_gridspec()
            for ax in axes[1, :]:
                ax.remove()
            axbig = f.add_subplot(gs[1, :])
            axbig.imshow(np.transpose(cmap_density_temperature, axes=(1, 0, 2)),
                          extent=[vmin, vmax, t_low, t_up], aspect=0.55, origin='lower')
            axbig.set_xlabel(r'$\log\,\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$]', fontsize=13)
            axbig.set_ylabel(r'$\log\,T$ [K]', fontsize=13)

        elif showbar == 'right':
            f, axes = plt.subplots(1, 3, width_ratios=[0.45, 0.45, 0.1], figsize=(13, 5))
            for i in range(2):
                ax = axes[i]
                ax.imshow(fields[i], extent=extent, origin='lower')
                ax.text(0.05, 0.92, labels[i], color='white', fontsize=15,
                        weight='bold', transform=ax.transAxes)
                if i == 0:
                    ax.set_title(title, fontsize=15)
                if i == 1:
                    ax.set_title(self._time_title(t0), fontsize=15)
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
                ax.set_xticks([]); ax.set_yticks([])
            axes[2].imshow(np.transpose(cmap_density_temperature, axes=(1, 0, 2)),
                            extent=[vmin, vmax, t_low, t_up], aspect=4.1, origin='lower')
            axes[2].set_ylabel(r'$\log\,T$ [K]', labelpad=4)
            axes[2].set_xlabel(r'$\log\,\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$]', labelpad=2)
            axes[2].yaxis.tick_right()
            axes[2].yaxis.set_label_position('right')

        elif showbar == 'none':
            f, axes = plt.subplots(1, 2, width_ratios=[0.5, 0.5], figsize=(11, 5.5))
            for i in range(2):
                ax = axes[i]
                ax.imshow(fields[i], extent=extent, origin='lower')
                ax.text(0.05, 0.92, labels[i], color='white', fontsize=15,
                        weight='bold', transform=ax.transAxes)
                if i == 0:
                    ax.set_title(title, fontsize=15)
                if i == 1:
                    ax.set_title(self._time_title(t0), fontsize=15)
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
                ax.set_xticks([]); ax.set_yticks([])

        elif showbar == 'blank':
            f, axes = plt.subplots(1, 2, width_ratios=[0.5, 0.5], figsize=(11, 5.5))
            for i in range(2):
                ax = axes[i]
                ax.imshow(fields[i], extent=extent, origin='lower')
                ax.set_xticks([]); ax.set_yticks([])

        if savefig_file is not None:
            plt.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show:
            plt.show()
        else:
            plt.close()
        return f


    def overlap2_disk_random(self, mask_random, lbox, slab_width=None, imsize=2000,
                              showbar='bottom', show=True, savefig_file=None, t0=0,
                              range=(-5, 0), vmin=-2, vmax=2, title='',
                              T_max=1e5, r_max_kpc=15.0, type='gas',
                              scalebar_size=None, scalebar_label=None):
        """
        Two-panel face-on and edge-on maps of a random mask overlaid on the gas
        density map, in disk-aligned coordinates from get_disk_frame (BH-centered;
        falls back to cold-gas angular momentum within r_max_kpc when
        PartType0/RotatedCoordinates is absent).

        The disk-frame two-panel twin of snapshot.overlap_random (onepanel): same
        density base (fixed-temperature CoolWarm) with the random field painted on
        top through sfrmap.

        Parameters
        ----------
        mask_random: boolean array of the random mask, shape (number of gas particles in snapshot file)
        lbox, slab_width, imsize : projection geometry (same as overlap2_disk_temp)
        showbar : 'bottom' | 'right' | 'none' | 'blank'
        show: whether to show the plot, boolean, default True
        savefig_file: filename to save the figure, default None (not saving)
        t0: time offset for the title in Myr, default 0
        range: color range for the random map in log scale, default (-5, 0)
        vmin, vmax: log density range for color, default (-2, 2); None -> 1/99 percentile auto
        T_max : K. Upper temperature cut on the gas that sets the axis (type='gas').
        r_max_kpc : kpc. Only particles within this radius of the BH define the
            disk normal; pass None to use all of them.
        type : {'gas', 'stars'}. Which population sets the disk normal. 'stars'
            always recomputes the axis from PartType4, ignoring the gas-aligned
            RotatedCoordinates when present.
        title : optional title above the face-on panel
        """
        _check_showbar(showbar)
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'
        t_low, t_up = 2.0, 7.0  # 1e2K, 1e7K, the fixed base shade of overlap_random
        rmin, rmax = range

        with h5py.File(self.fn, 'r') as part:
            coords_disk, _, _ = get_disk_frame(part, T_max=T_max,
                                               r_max_kpc=r_max_kpc, type=type)

        cn0 = np.ones((imsize, imsize)) * 1e-6  # dens placeholder
        cn1 = np.ones((imsize, imsize)) * 1e4   # temp placeholder

        center_zero = np.zeros(3)
        ch_face = get_channel_gas_rhotemp(self.fn, center=center_zero, lbox=lbox,
                                           slab_width=slab_width, imsize=imsize,
                                           orientation='xy', coords_override=coords_disk)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        ch_face[0] *= self._sigma_factor(lbox, imsize)
        ch_edge = get_channel_gas_rhotemp(self.fn, center=center_zero, lbox=lbox,
                                           slab_width=slab_width, imsize=imsize,
                                           orientation='xz', coords_override=coords_disk)
        # painted mass per pixel -> Msun/pc^2 (resolution independent)
        ch_edge[0] *= self._sigma_factor(lbox, imsize)

        if vmin is None or vmax is None:
            x = ch_face[0][ch_face[0] > 0]
            vmin0, vmax0 = np.log10(np.percentile(x, 1)), np.log10(np.percentile(x, 99))
            if vmin is None: vmin = vmin0
            if vmax is None: vmax = vmax0

        rn_face = get_channel_random(self.fn, mask_random, center=center_zero, lbox=lbox,
                                      slab_width=slab_width, imsize=imsize,
                                      orientation='xy', coords_override=coords_disk)
        rn_edge = get_channel_random(self.fn, mask_random, center=center_zero, lbox=lbox,
                                      slab_width=slab_width, imsize=imsize,
                                      orientation='xz', coords_override=coords_disk)

        # `range` is shadowed by the color-range argument, so no builtin range() below
        fields = []
        for ch_gas, ch_rn in ((ch_face, rn_face), (ch_edge, rn_edge)):
            img_dens = color.CoolWarm(color.NL(cn1, range=(t_low, t_up)),
                                       color.NL(ch_gas[0], range=(vmin, vmax)))
            img_rn = randommap(color.NL(ch_rn[1], range=(rmin, rmax)),
                             color.NL(cn0, range=(-7, -6)))
            scale = color.NL(ch_rn[1], range=(rmin, rmax))
            fields.append(overlay(img_dens, img_rn, 2 * np.nan_to_num(scale)))

        #-------- create cmaps:
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        r_array = 10 ** np.linspace(rmin, rmax, 100)
        Density_cmap, R_cmap = np.meshgrid(density_array, r_array, indexing='ij')
        cbar_random = randommap(color.NL(R_cmap, range=(rmin, rmax)),
                              color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))
        cbar_density = color.CoolWarm(
            color.NL(np.ones_like(Density_cmap) * 1e4, range=(t_low, t_up)),
            color.NL(Density_cmap.T, range=(vmin, vmax)))

        #---------
        labels = ['Face-on', 'Edge-on']
        extent = [-lbox / 2, lbox / 2, -lbox / 2, lbox / 2]

        def _draw_panels(panel_axes):
            for i, img in enumerate(fields):
                ax = panel_axes[i]
                ax.imshow(img, extent=extent, origin='lower')
                ax.text(0.05, 0.92, labels[i], color='white', fontsize=15,
                        weight='bold', transform=ax.transAxes)
                if i == 0:
                    ax.set_title(title, fontsize=15)
                if i == 1:
                    ax.set_title(self._time_title(t0), fontsize=15)
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
                ax.set_xticks([]); ax.set_yticks([])

        if showbar == 'bottom':
            f, axes = plt.subplots(2, 2, width_ratios=[0.5, 0.5],
                                    height_ratios=[0.85, 0.15], figsize=(11, 6.5))
            f.subplots_adjust(hspace=0.35, wspace=0.05)
            _draw_panels(axes[0])
            axes[1][0].imshow(cbar_random, extent=[rmin, rmax, rmin, rmax], aspect=0.18)
            axes[1][0].set_xlabel(r'log random', labelpad=2, fontsize=13)
            axes[1][0].set_yticks([])
            axes[1][1].imshow(cbar_density, extent=[vmin, vmax, vmin, vmax], aspect=0.18)
            axes[1][1].set_xlabel(r'log $\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$]', labelpad=2, fontsize=13)
            axes[1][1].set_yticks([])

        elif showbar == 'right':
            f, axes = plt.subplots(1, 4, width_ratios=[0.45, 0.45, 0.06, 0.06], figsize=(13, 5))
            f.subplots_adjust(wspace=0.3)
            _draw_panels(axes)
            axes[2].imshow(np.transpose(cbar_random, axes=(1, 0, 2)),
                            extent=[rmin, rmax, rmin, rmax], aspect=6.5, origin='lower')
            axes[2].set_ylabel(r'log random', labelpad=4)
            axes[2].set_xticks([])
            axes[3].imshow(np.transpose(cbar_density, axes=(1, 0, 2)),
                            extent=[vmin, vmax, vmin, vmax], aspect=6.5, origin='lower')
            axes[3].set_ylabel(r'log $\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$]', labelpad=4)
            axes[3].set_xticks([])
            axes[3].yaxis.tick_right()
            axes[3].yaxis.set_label_position('right')

        elif showbar == 'none':
            f, axes = plt.subplots(1, 2, width_ratios=[0.5, 0.5], figsize=(11, 5.5))
            f.subplots_adjust(wspace=0.05)
            _draw_panels(axes)

        elif showbar == 'blank':
            f, axes = plt.subplots(1, 2, width_ratios=[0.5, 0.5], figsize=(11, 5.5))
            f.subplots_adjust(wspace=0.05)
            for i, img in enumerate(fields):
                axes[i].imshow(img, extent=extent, origin='lower')
                axes[i].set_xticks([]); axes[i].set_yticks([])

        if savefig_file is not None:
            plt.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show:
            plt.show()
        else:
            plt.close()
        return f


    def overlap2_sigma_v_los_coarse(self, lbox, coarse_size, slab_width=None,
                                     orientation='xy', show=True, showbar='bottom',
                                     range_sigma=(0, 300), range_vlos=(-300, 300),
                                     vmin=None, vmax=None,
                                     weight='density_square', center=None,
                                     background=True, warm_only=False,
                                     snapshot_jet=None, contour_weight='tracer',
                                     contour_levels=[1e-4], contour_color='lightpink',
                                     t0=0, scalebar_size=None, scalebar_label=None,
                                     savefig_file=None):
        """
        Two-panel coarse-grained kinematic map: sigma_v (left) and weighted
        <v_los> (right). Both panels share the same coarse-grid binning
        (n_bins = max(1, round(lbox/coarse_size))), the same per-bin weighting,
        and the same optional warm-only temperature mask. If snapshot_jet is
        given, the jet-tracer contour is drawn unmodified on both panels (no
        temperature filter applied to the contour).

        Parameters
        ----------
        lbox, coarse_size, slab_width, orientation, weight, center, background,
        warm_only: same meaning as snapshot.overlap_sigma_velocity_coarse in
            onepanel (the sigma_v panel is identical to that function).
        range_sigma: linear color range for sigma_v in km/s, default (0, 300).
        range_vlos: linear color range for <v_los> in km/s, default (-300, 300)
            — symmetric so v=0 sits at the coolwarm midpoint (white).
        vmin, vmax: log color range for the background density.
        snapshot_jet, contour_weight, contour_levels, contour_color: same
            meaning as in overlap_sigma_velocity_coarse; contour is drawn on
            both panels.
        showbar: 'bottom' | 'right' | 'none' | 'blank'.
        """
        _check_showbar(showbar)
        if coarse_size is None or coarse_size <= 0:
            raise ValueError("coarse_size (>0, in box units) is required")
        if center is None:
            center = self.center
        if scalebar_size is None:
            scalebar_size = _nice_scalebar_size(lbox)
        if scalebar_label is None:
            scalebar_label = f'{scalebar_size:g}'

        n_bins = max(1, int(round(lbox / coarse_size)))
        cn0 = np.ones((n_bins, n_bins)) * 1e-6
        t_low, t_up = 2.0, 7.0
        sv_low, sv_up = range_sigma
        v_low,  v_up  = range_vlos
        v_abs_max = max(abs(v_low), abs(v_up))
        temp_max = TEMP_HOT_MIN if warm_only else None

        # coarse-grained sigma_v and <v_los> with the same masking
        fg_sigma = get_channel_sigma_velocity_coarse(
            self.fn, center=center, lbox=lbox, slab_width=slab_width,
            coarse_size=coarse_size, orientation=orientation,
            weight=weight, temp_max=temp_max)
        fg_vlos = get_channel_v_los_coarse(
            self.fn, center=center, lbox=lbox, slab_width=slab_width,
            coarse_size=coarse_size, orientation=orientation,
            weight=weight, temp_max=temp_max)

        img_sigma_fg = velmap(color.N(fg_sigma[1], range=(sv_low, sv_up)),
                              color.NL(cn0, range=(-7, -6)))
        img_vlos_fg  = velmap(color.N(fg_vlos[1],  range=(v_low,  v_up)),
                              color.NL(cn0, range=(-7, -6)))

        if background:
            bg = get_channel_gas_rhotemp(self.fn, center=center, lbox=lbox,
                                         slab_width=slab_width, imsize=n_bins,
                                         orientation=orientation)
            # painted mass per pixel -> Msun/pc^2 (resolution independent)
            bg[0] *= self._sigma_factor(lbox, n_bins)
            x = bg[0][bg[0] > 0]
            vmin0, vmax0 = (np.log10(np.percentile(x, 1)),
                            np.log10(np.percentile(x, 99))) if x.size else (-5, 0)
            if vmin is None: vmin = vmin0
            if vmax is None: vmax = vmax0
            img1 = color.CoolWarm(color.NL(bg[1], range=(t_low, t_up)),
                                  color.NL(bg[0], range=(vmin, vmax)))
            sc_sigma = color.N(fg_sigma[1], range=(sv_low, sv_up))
            # alpha for v_los uses |v_los| so empty/zero-velocity bins fade to bg
            sc_vlos = color.N(np.abs(fg_vlos[1]), range=(0, v_abs_max))
            img_sigma_panel = overlay(img1, img_sigma_fg, 2 * np.nan_to_num(sc_sigma))
            img_vlos_panel  = overlay(img1, img_vlos_fg,  2 * np.nan_to_num(sc_vlos))
        else:
            if vmin is None: vmin = -5
            if vmax is None: vmax = 0
            img_sigma_panel = img_sigma_fg
            img_vlos_panel  = img_vlos_fg

        density_array = 10 ** np.linspace(vmin, vmax, 100)
        sv_array = np.linspace(sv_low, sv_up, 100)
        vl_array = np.linspace(v_low,  v_up,  100)
        Density_cmap, SV_cmap = np.meshgrid(density_array, sv_array, indexing='ij')
        _,           VL_cmap = np.meshgrid(density_array, vl_array, indexing='ij')
        cbar_sv = velmap(color.N(SV_cmap, range=(sv_low, sv_up)),
                         color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))
        cbar_vl = velmap(color.N(VL_cmap, range=(v_low, v_up)),
                         color.NL(np.ones_like(Density_cmap) * 1e-6, range=(-7, -6)))

        time_info = self._time_title(t0) + f'   ($n_\\mathrm{{bins}}={n_bins}$)'
        if warm_only:
            time_info += r'   $T<10^{4.4}$ K'
        label_sigma = r'$\sigma_v$'
        label_vlos  = r'$v_\mathrm{los}$'

        if showbar == 'bottom':
            f, axes = plt.subplots(2, 2, height_ratios=[0.93, 0.2],
                                   figsize=(10, 5 / 0.7))
            f.subplots_adjust(hspace=0.3, wspace=0.1)
            axes[0][0].imshow(img_sigma_panel, extent=[0, lbox, 0, lbox],
                              origin='lower', interpolation='nearest')
            axes[0][1].imshow(img_vlos_panel,  extent=[0, lbox, 0, lbox],
                              origin='lower', interpolation='nearest')
            axes[0][1].set_title(time_info, fontsize=15)
            axes[0][0].text(0.05, 0.9, label_sigma, color='white', fontsize=15,
                            weight='bold', transform=axes[0][0].transAxes)
            axes[0][1].text(0.05, 0.9, label_vlos,  color='white', fontsize=15,
                            weight='bold', transform=axes[0][1].transAxes)
            for ax in (axes[0][0], axes[0][1]):
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
                ax.set_xticks([]); ax.set_yticks([])

            axes[1][0].imshow(cbar_sv, extent=[sv_low, sv_up, sv_low, sv_up], aspect=0.055)
            axes[1][0].set_xlabel(r'$\sigma_v$ [km s$^{-1}$]', labelpad=2)
            axes[1][0].set_yticks([])
            axes[1][1].imshow(cbar_vl, extent=[v_low, v_up, v_low, v_up], aspect=0.055)
            axes[1][1].set_xlabel(r'$\langle v_\mathrm{los}\rangle$ [km s$^{-1}$]', labelpad=2)
            axes[1][1].set_yticks([])
            map_axes = [axes[0][0], axes[0][1]]

        elif showbar == 'right':
            f, axes = plt.subplots(1, 4, figsize=(13, 5),
                                   width_ratios=[0.4, 0.4, 0.08, 0.08])
            f.subplots_adjust(wspace=0.08)
            axes[0].imshow(img_sigma_panel, extent=[0, lbox, 0, lbox],
                           origin='lower', interpolation='nearest')
            axes[1].imshow(img_vlos_panel,  extent=[0, lbox, 0, lbox],
                           origin='lower', interpolation='nearest')
            axes[1].set_title(time_info, fontsize=15)
            axes[0].text(0.05, 0.9, label_sigma, color='white', fontsize=15,
                         weight='bold', transform=axes[0].transAxes)
            axes[1].text(0.05, 0.9, label_vlos,  color='white', fontsize=15,
                         weight='bold', transform=axes[1].transAxes)
            for ax in (axes[0], axes[1]):
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
                ax.set_xticks([]); ax.set_yticks([])

            axes[2].imshow(np.transpose(cbar_sv, axes=(1, 0, 2)),
                           extent=[sv_low, sv_up, sv_low, sv_up], aspect='auto', origin='lower')
            axes[2].set_ylabel(r'$\sigma_v$ [km s$^{-1}$]', labelpad=4)
            axes[2].set_xticks([])
            axes[2].yaxis.tick_right(); axes[2].yaxis.set_label_position('right')
            axes[3].imshow(np.transpose(cbar_vl, axes=(1, 0, 2)),
                           extent=[v_low, v_up, v_low, v_up], aspect='auto', origin='lower')
            axes[3].set_ylabel(r'$\langle v_\mathrm{los}\rangle$ [km s$^{-1}$]', labelpad=4)
            axes[3].set_xticks([])
            axes[3].yaxis.tick_right(); axes[3].yaxis.set_label_position('right')
            map_axes = [axes[0], axes[1]]

        elif showbar == 'none':
            f, axes = plt.subplots(1, 2, figsize=(10, 5))
            f.subplots_adjust(wspace=0.1)
            axes[0].imshow(img_sigma_panel, extent=[0, lbox, 0, lbox],
                           origin='lower', interpolation='nearest')
            axes[1].imshow(img_vlos_panel,  extent=[0, lbox, 0, lbox],
                           origin='lower', interpolation='nearest')
            axes[1].set_title(time_info, fontsize=15)
            axes[0].text(0.05, 0.9, label_sigma, color='white', fontsize=15,
                         weight='bold', transform=axes[0].transAxes)
            axes[1].text(0.05, 0.9, label_vlos,  color='white', fontsize=15,
                         weight='bold', transform=axes[1].transAxes)
            for ax in (axes[0], axes[1]):
                add_scalebar(ax, lbox, size=scalebar_size, label=scalebar_label)
                ax.set_xticks([]); ax.set_yticks([])
            map_axes = [axes[0], axes[1]]

        elif showbar == 'blank':
            f, axes = plt.subplots(1, 2, figsize=(10, 5))
            f.subplots_adjust(wspace=0.1)
            axes[0].imshow(img_sigma_panel, extent=[0, lbox, 0, lbox],
                           origin='lower', interpolation='nearest')
            axes[1].imshow(img_vlos_panel,  extent=[0, lbox, 0, lbox],
                           origin='lower', interpolation='nearest')
            for ax in (axes[0], axes[1]):
                ax.set_xticks([]); ax.set_yticks([])
            map_axes = [axes[0], axes[1]]

        if snapshot_jet is not None:
            for ax in map_axes:
                _draw_jet_contour(ax, snapshot_jet, lbox, slab_width=slab_width,
                                  orientation=orientation, center=center,
                                  imsize=n_bins, weight=contour_weight,
                                  levels=contour_levels, contour_color=contour_color)

        if savefig_file is not None:
            plt.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show == True:
            plt.show()
        else:
            plt.close()
        return f


    # ------------------------------------------------------------------
    # shared scaffolding for the overlap2_zoom_* rows
    # ------------------------------------------------------------------

    @staticmethod
    def _zoom_boxes(boxes):
        """Normalize `boxes` to [(lbox, slab_width), ...] and sanity-check order."""
        norm = []
        for b in boxes:
            if np.isscalar(b):
                lb, sw = float(b), float(b)
            else:
                b = tuple(b)
                lb = float(b[0])
                sw = float(b[1]) if len(b) > 1 and b[1] is not None else float(b[0])
            norm.append((lb, sw))
        if len(norm) == 0:
            raise ValueError("boxes must contain at least one (lbox, slab_width) entry")
        if any(norm[i + 1][0] >= norm[i][0] for i in range(len(norm) - 1)):
            warnings.warn(
                "boxes are not strictly decreasing in lbox; the zoom boxes and "
                "connector lines assume each panel is contained in the previous one.",
                stacklevel=3,
            )
        return norm

    @staticmethod
    def _zoom_per_panel(val, n, name):
        """Broadcast None/scalar to one value per panel, or validate a sequence."""
        if val is None or np.isscalar(val):
            return [val] * n
        val = list(val)
        if len(val) != n:
            raise ValueError(
                f"{name} must be None, a scalar, or a sequence of length {n}"
            )
        return val

    def _zoom_resolve_vlims(self, vlims, vmin, vmax, n):
        """vlims (one (lo, hi) per panel) wins over vmin/vmax; returns two lists."""
        if vlims is not None:
            vlims = [tuple(v) for v in vlims]
            if len(vlims) != n:
                raise ValueError(
                    f"vlims must have one (lo, hi) pair per panel, i.e. length "
                    f"{n}, got {len(vlims)}"
                )
            if vmin is not None or vmax is not None:
                warnings.warn("vlims overrides vmin/vmax; ignoring vmin/vmax.",
                              stacklevel=3)
            return [v[0] for v in vlims], [v[1] for v in vlims]
        return (self._zoom_per_panel(vmin, n, 'vmin'),
                self._zoom_per_panel(vmax, n, 'vmax'))

    def _zoom_frame(self, orientation, center, T_max, r_max_kpc, type, length_unit):
        """
        Resolve the single coordinate frame every panel of a zoom row shares.

        Returns (proj, coords_override, center_use, length_unit, R), where R
        carries a vector from the raw simulation frame into the frame the panels
        are painted in (identity for 'xy'/'yz'/'xz'; None when the disk frame
        came from shipped RotatedCoordinates, whose rotation is unrecoverable).
        For 'face-on'/'edge-on' the disk frame is computed once here, so the
        panels cannot drift relative to one another.
        """
        disk_views = {'face-on': 'xy', 'faceon': 'xy', 'edge-on': 'xz', 'edgeon': 'xz'}
        if orientation in disk_views:
            proj = disk_views[orientation]
            if center is not None:
                warnings.warn(
                    f"center is ignored for orientation={orientation!r}: the disk "
                    "frame from get_disk_frame is centered on the black hole "
                    "(or the gas centroid when there is none).",
                    stacklevel=3,
                )
            with h5py.File(self.fn, 'r') as part:
                coords_override, _, axis_info = get_disk_frame(
                    part, T_max=T_max, r_max_kpc=r_max_kpc, type=type)
            center_use = np.zeros(3)
            rot = axis_info['R']
        elif orientation in ('xy', 'yz', 'xz'):
            proj = orientation
            coords_override = None
            center_use = self.center if center is None else np.asarray(center, dtype=float)
            rot = np.eye(3)
        else:
            raise ValueError(
                "orientation must be one of 'xy', 'yz', 'xz', 'face-on', 'edge-on', "
                f"got {orientation!r}"
            )

        if length_unit is None:
            length_unit = self._length_unit_label()

        with h5py.File(self.fn, 'r') as p:
            H = p['Header'].attrs
            hub = float(H.get('HubbleParam', 1.0))
            a = 1.0 / (1.0 + float(H.get('Redshift', 0.0)))
        if abs(hub - 1.0) > 1e-6 or abs(a - 1.0) > 1e-6:
            warnings.warn(
                f"snapshot has HubbleParam={hub:g}, a={a:g}: lengths and masses "
                "are left in code units, so the scalebar is in comoving "
                f"{length_unit}/h and the colorbar in Msun/(pc/h)^2 with no "
                "Hubble correction. Divide lengths and masses by h yourself (and "
                "relabel the density axis) if you need physical units.",
                stacklevel=3,
            )
        return proj, coords_override, center_use, length_unit, rot

    def _zoom_auto_vlim(self, sigma, lo, hi, i, lb):
        """Fill in whichever of (lo, hi) is None from the 1st/99th percentile."""
        if lo is not None and hi is not None:
            return lo, hi
        x = sigma[sigma > 0]
        if x.size == 0:
            warnings.warn(
                f"panel {i} (lbox={lb:g}) has no gas with positive column "
                "density; falling back to a (-2, 2) log density range.",
                stacklevel=3,
            )
            lo0, hi0 = -2.0, 2.0   # log Msun/pc^2
        else:
            lo0 = np.log10(np.percentile(x, 1))
            hi0 = np.log10(np.percentile(x, 99))
        return (lo0 if lo is None else lo), (hi0 if hi is None else hi)

    def _zoom_draw_panels(self, map_axes, norm_boxes, imgs, showbar, length_unit,
                          panel_labels, sb_sizes, sb_labels, title, t0,
                          zoom_lines, zoom_color, zoom_lw, zoom_outline,
                          sb_color='white', sb_loc='lower center', sb_fontsize=12,
                          jet_axis=False, jet_axis_vec=(1, 0, 0),
                          jet_axis_length=None, jet_axis_color='white',
                          jet_axis_lw=0.8, rot=None, proj=None):
        """Draw the panel images, scalebars, titles, zoom boxes and connectors."""
        n = len(norm_boxes)
        for i, (lb, sw) in enumerate(norm_boxes):
            ax = map_axes[i]
            half = lb / 2
            ax.imshow(imgs[i], extent=[-half, half, -half, half], origin='lower')
            ax.set_xlim(-half, half)
            ax.set_ylim(-half, half)
            ax.set_xticks([])
            ax.set_yticks([])
            if showbar == 'blank':
                continue

            if panel_labels:
                label = f'{lb:g} {length_unit}'
                if sw != lb:
                    label += f', depth {sw:g}'
                ax.text(0.05, 0.93, label, color='white', fontsize=12,
                        weight='bold', transform=ax.transAxes)
            sb_size = sb_sizes[i] if sb_sizes[i] is not None else _nice_scalebar_size(lb)
            sb_label = (sb_labels[i] if sb_labels[i] is not None
                        else f'{sb_size:g} {length_unit}')
            add_scalebar(ax, lb, size=sb_size, label=sb_label,
                         color=sb_color, loc=sb_loc, fontsize=sb_fontsize)
            if jet_axis:
                # default arm length is this panel's own scalebar, so the marker
                # is legible at every zoom and its foreshortening can be read off
                # against the bar next to it
                alen = jet_axis_length if jet_axis_length is not None else sb_size
                apw = [patheffects.withStroke(linewidth=jet_axis_lw + 1.0,
                                              foreground='0.15')]
                self._zoom_draw_axis_arrow(ax, jet_axis_vec, rot, proj, alen,
                                           jet_axis_color, jet_axis_lw, apw)
            if i == 0 and title:
                ax.set_title(title, fontsize=15, loc='left')
            if i == n - 1:
                ax.set_title(self._time_title(t0), fontsize=15, loc='right')

        if showbar == 'blank':
            return
        # a white line vanishes over the white gap between two panels, so both
        # the box and the connectors are stroked with a contrasting outline
        pe = ([patheffects.withStroke(linewidth=zoom_lw + 1.6,
                                      foreground=zoom_outline)]
              if zoom_outline is not None else None)
        for i in range(n - 1):
            half_next = norm_boxes[i + 1][0] / 2
            ax_a, ax_b = map_axes[i], map_axes[i + 1]
            ax_a.add_patch(Rectangle((-half_next, -half_next),
                                     2 * half_next, 2 * half_next,
                                     fill=False, edgecolor=zoom_color,
                                     lw=zoom_lw, zorder=10, path_effects=pe))
            if not zoom_lines:
                continue
            # right edge of the zoom box -> matching corner of the next frame.
            # The connector belongs to the LEFT axes, not the figure: a figure
            # artist paints after every axes, so it would cut through both the
            # box outline and the next panel whatever zorder it carried. Owned
            # by ax_a it draws above ax_a's image (zorder 0) and above its
            # spines (2.5), so the line runs unbroken out through the frame,
            # but under the box (zorder 10); and because ax_a is drawn before
            # ax_b, the next panel and its spine cover it where they meet.
            for sgn in (1, -1):
                con = ConnectionPatch(
                    xyA=(half_next, sgn * half_next), coordsA=ax_a.transData,
                    xyB=(-half_next, sgn * half_next), coordsB=ax_b.transData,
                    color=zoom_color, lw=zoom_lw, zorder=3, path_effects=pe)
                ax_a.add_artist(con)

    @staticmethod
    def _zoom_draw_axis_arrow(ax, vec_raw, rot, proj, length, color, lw, pe):
        """
        Draw an arrow from the panel centre along a fixed simulation-frame
        direction, carried into the frame the panel is painted in.

        Drawn double-headed, because a jet axis is bipolar and its sign is not
        meaningful. Each arm is `length` in 3D, in code length units, so what is
        drawn is the projection: an axis tilted out of the plane of the sky comes
        out short, and one pointing straight at the viewer collapses to nothing.
        That foreshortening is the point -- with length tied to the scalebar, the
        arm is as long as the bar only when the axis lies in the plane of the sky,
        so the two can be compared by eye.
        """
        v = np.asarray(vec_raw, dtype=float)
        n = np.linalg.norm(v)
        if n == 0:
            raise ValueError("jet_axis_vec must be a non-zero vector")
        dx, dy = project_vector(np.asarray(rot) @ (v / n) * length, proj)
        if dx == 0.0 and dy == 0.0:
            return None
        arrow = FancyArrowPatch((-dx, -dy), (dx, dy), arrowstyle='<|-|>',
                                mutation_scale=5, color=color, lw=lw,
                                shrinkA=0, shrinkB=0, zorder=11, path_effects=pe)
        ax.add_patch(arrow)
        # hub at the launch point, in points so it looks the same at every zoom
        ax.plot([0.0], [0.0], marker='o', markersize=3.2, color='black',
                linestyle='none', zorder=12)
        return arrow

    @staticmethod
    def _zoom_style_cbar(cax, nticks=3, axis='y', **kw):
        """
        Pin the tick geometry instead of inheriting it. styles.make_scientific
        loads the 'science' style, which points ticks inward and adds them to the
        top and right; on an image colorbar that puts marks inside the dark bar
        and on two edges that carry no numbers, so the marks and their labels end
        up on opposite sides.
        """
        opts = dict(which='both', labelsize=8, direction='out',
                    top=False, right=False)
        opts.update(kw)
        cax.tick_params(**opts)
        # the bars are short, so cap the ticks rather than let them crowd
        if axis == 'y':
            cax.yaxis.set_major_locator(MaxNLocator(nticks))
        else:
            cax.xaxis.set_major_locator(MaxNLocator(nticks))

    @staticmethod
    def _zoom_center_cbars(f, cbar_axes, map_axes):
        """
        Centre each colorbar under its own panel.

        The gridspec spreads the bottom row between the same outer margins as the
        maps, which left-aligns the first colorbar and right-aligns the last
        instead of centring them. Draw once so the maps' aspect has been applied,
        then recentre each bar, keeping the width the gridspec gave it.
        """
        f.canvas.draw()
        for cax, map_ax in zip(cbar_axes, map_axes):
            mp = map_ax.get_position()
            cp = cax.get_position()
            cax.set_position([mp.x0 + 0.5 * (mp.width - cp.width), cp.y0,
                              cp.width, cp.height])

    def overlap2_zoom_temp(self, boxes=((120, 120), (60, 60), (20, 20), (6, 3)),
                            imsize=2000, orientation='xy', showbar='bottom',
                            show=True, savefig_file=None, t0=0,
                            tmin=2.5, tmax=7.0, vmin=None, vmax=None, vlims=None,
                            center=None, panel_labels=False,
                            title='', T_max=1e5, r_max_kpc=15.0, type='gas',
                            zoom_lines=True, zoom_color='white', zoom_lw=0.99,
                            zoom_outline='0.25',
                            length_unit=None, rho_label=None, figsize=None,
                            scalebar_size=None, scalebar_label=None,
                            scalebar_color='white', scalebar_loc='lower center',
                            scalebar_fontsize=12):
        """
        Row of density+temperature maps zooming progressively into the center,
        each panel outlined in the previous one.

        Every panel is painted in the *same* coordinate frame and about the same
        center -- only the field of view shrinks -- so the sequence is a pure
        crop with no re-centering or re-orientation between panels.

        Each panel gets its own density normalization (brightness), because the
        column density inside a 6 kpc box is far higher than inside a 120 kpc
        box and a shared range would leave the inner panels washed out or black.
        The temperature range (hue) is shared across the row. Consequently each
        panel carries its own 2D colorbar: the log-T axis is common, the log-rho
        axis is per-panel.

        Parameters
        ----------
        boxes : sequence of (lbox, slab_width), ordered widest to narrowest.
            A bare scalar entry is read as (lbox, lbox). slab_width=None likewise
            falls back to lbox. Default ((120,120),(60,60),(20,20),(6,3)), in code
            length units (kpc for TNG cutouts, pc for the idealized 2 kpc runs).
        imsize : Npixel per panel, default 2000. Each panel is painted from a
            separate full pass over the snapshot, so the cost scales with len(boxes).
        orientation : 'xy' | 'yz' | 'xz' | 'face-on' | 'edge-on'.
            The first three project the raw simulation axes about `center`.
            'face-on'/'edge-on' rotate into the disk frame from get_disk_frame
            (BH-centered, disk normal -> +z); that frame is computed once and
            reused by every panel, and `center` is ignored.
        showbar : 'bottom' (a 2D colorbar under each panel) | 'none' (maps with
            titles and scalebars) | 'blank' (bare maps). 'right' is not supported
            here -- a single shared bar cannot describe four density ranges.
        tmin, tmax : shared log temperature range for the color hue.
        vmin, vmax : log density range. None -> per-panel 1st/99th percentile of
            the nonzero pixels (this is what makes the brightness track the zoom).
            A scalar applies one value to every panel; a sequence of len(boxes)
            sets them panel by panel.
        vlims : sequence of (lo, hi) log density pairs, one per panel -- the
            convenient way to pin the brightness so it does not drift between
            frames of a movie or between runs being compared. Takes precedence
            over vmin/vmax. Whatever ranges a call ends up using are always left
            on self.zoom_vlims, so the usual recipe is to auto-scale once on a
            reference snapshot and reuse that list::

                f = ref.overlap2_zoom_temp(orientation='edge-on')
                vl = ref.zoom_vlims          # [(lo, hi), ...], one per panel
                for snap in series:
                    snap.overlap2_zoom_temp(orientation='edge-on', vlims=vl)
        center : 3-vector for the 'xy'/'yz'/'xz' projections; default self.center.
            Ignored (with a warning) for 'face-on'/'edge-on'.
        panel_labels : write each panel's lbox (and slab depth, when it differs)
            in its top-left corner, default False. The scalebar already carries
            the scale; this is for when the depth needs to be on the figure.
        title : optional title over the first panel. The time/redshift is put over
            the last panel.
        T_max, r_max_kpc, type : passed to get_disk_frame for 'face-on'/'edge-on'.
            type='stars' gives a much more aperture-stable axis than 'gas'.
        zoom_lines : draw the two connector lines from each zoom box to the edges
            of the next panel, default True. The box always marks the *in-plane*
            footprint of the next panel; a change in slab_width is not visible in
            the plane and is noted in the panel label instead.
        zoom_color, zoom_lw : styling of the zoom box and connectors.
        zoom_outline : color of a thin contrasting stroke drawn under the box and
            the connectors, default '0.25'. Without it a white connector is
            invisible where it crosses the white gap between two panels. Pass
            None to disable.
        length_unit : label for the panel sizes, e.g. 'kpc'. Default None ->
            inferred from the snapshot's UnitLength_in_cm.
        rho_label : y-axis label of the colorbars. Default None -> log Sigma_gas
            in Msun/pc^2, which is what is actually plotted: the painted mass
            channel is divided by the physical pixel area, so the values are
            real surface densities and do not move when imsize changes. No
            Hubble correction is applied (exact for the h = 1 runs; a warning
            is issued otherwise).
        scalebar_size, scalebar_label : scalar or per-panel sequence, e.g.
            scalebar_size=[20, 10, 5, 1] with scalebar_label=['20 kpc', ...].
            Default None -> a nice round ~10% of that panel's own lbox. Pass
            them explicitly to keep the bars identical across a movie's frames.
        scalebar_color, scalebar_loc, scalebar_fontsize : bar styling, forwarded
            to maps.base.add_scalebar. Defaults 'white', 'lower center', 12.

        Returns
        -------
        matplotlib Figure. The log density range used for each panel is also
        left on self.zoom_vlims as a list of (lo, hi) pairs.
        """
        _check_showbar(showbar)
        if showbar == 'right':
            raise ValueError(
                "showbar='right' is not supported by overlap2_zoom_temp: each panel "
                "has its own density normalization, so one shared colorbar to the "
                "right would be wrong for three of the four panels. "
                "Use 'bottom' (a colorbar per panel), 'none', or 'blank'."
            )

        norm_boxes = self._zoom_boxes(boxes)
        n = len(norm_boxes)
        vmins, vmaxs = self._zoom_resolve_vlims(vlims, vmin, vmax, n)
        sb_sizes = self._zoom_per_panel(scalebar_size, n, 'scalebar_size')
        sb_labels = self._zoom_per_panel(scalebar_label, n, 'scalebar_label')
        if rho_label is None:
            rho_label = r'$\log\,\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$]'

        proj, coords_override, center_use, length_unit, rot = self._zoom_frame(
            orientation, center, T_max, r_max_kpc, type, length_unit)

        # --- paint every panel in that frame ---
        imgs, used_vlims = [], []
        for i, (lb, sw) in enumerate(norm_boxes):
            ch = get_channel_gas_rhotemp(self.fn, center=center_use, lbox=lb,
                                         slab_width=sw, imsize=imsize,
                                         orientation=proj,
                                         coords_override=coords_override)
            # channels[0] is mass per pixel in code units, so it scales as
            # 1/imsize^2; divide by the pixel area for a real Msun/pc^2 column
            # density whose limits mean the same thing at any resolution
            sigma = ch[0] * surface_density_factor(self.UnitLength, self.UnitMass,
                                                   lb, imsize)
            lo, hi = self._zoom_auto_vlim(sigma, vmins[i], vmaxs[i], i, lb)
            imgs.append(color.CoolWarm(color.NL(ch[1], range=(tmin, tmax)),
                                       color.NL(sigma, range=(lo, hi))))
            used_vlims.append((lo, hi))

        # --- layout ---
        if showbar == 'bottom':
            if figsize is None:
                figsize = (3.3 * n, 4.6)
            f, axes = plt.subplots(2, n, height_ratios=[1.0, 0.17], figsize=figsize,
                                   squeeze=False)
            f.subplots_adjust(wspace=0.08, hspace=0.05)
            map_axes = list(axes[0])
            # the maps want to sit close together so the connectors stay short,
            # but every colorbar carries its own rho axis and needs room for the
            # ticks, so the bottom row is rebuilt with its own wider spacing
            gs = axes[1, 0].get_gridspec()
            for ax in axes[1]:
                ax.remove()
            gs_cbar = gs[1, :].subgridspec(1, n, wspace=0.45)
            cbar_axes = [f.add_subplot(gs_cbar[0, i]) for i in range(n)]
        else:
            if figsize is None:
                figsize = (3.3 * n, 3.7)
            f, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)
            f.subplots_adjust(wspace=0.08)
            map_axes = list(axes[0])
            cbar_axes = None

        self._zoom_draw_panels(map_axes, norm_boxes, imgs, showbar, length_unit,
                               panel_labels, sb_sizes, sb_labels, title, t0,
                               zoom_lines, zoom_color, zoom_lw, zoom_outline,
                               scalebar_color, scalebar_loc, scalebar_fontsize)

        # --- one 2D colorbar per panel: shared log T, per-panel log rho ---
        if cbar_axes is not None:
            temperature_array = 10 ** np.linspace(tmin, tmax, 100)
            for i, (lo, hi) in enumerate(used_vlims):
                cax = cbar_axes[i]
                density_array = 10 ** np.linspace(lo, hi, 100)
                Density_cmap, Temperature_cmap = np.meshgrid(density_array,
                                                             temperature_array,
                                                             indexing='ij')
                cmap_density_temperature = color.CoolWarm(
                    color.NL(Temperature_cmap, range=(tmin, tmax)),
                    color.NL(Density_cmap, range=(lo, hi)))
                # axis 0 of the meshgrid is rho and axis 1 is T, which imshow
                # reads as (rows=y, cols=x): T horizontal, rho vertical.
                cax.imshow(cmap_density_temperature,
                           extent=[tmin, tmax, lo, hi], aspect='auto',
                           origin='lower')
                cax.set_xlabel(r'$\log\,T$ [K]', fontsize=10)
                self._zoom_style_cbar(cax)
                # same quantity on every bar, only the range differs, so one
                # label on the left and per-panel ticks on each
                if i == 0:
                    cax.set_ylabel(rho_label, fontsize=10)

        if cbar_axes is not None:
            self._zoom_center_cbars(f, cbar_axes, map_axes)

        # left on the instance so an auto-scaled reference frame can be reused
        # verbatim via vlims= for the rest of a movie or comparison set
        self.zoom_vlims = used_vlims

        if savefig_file is not None:
            plt.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show:
            plt.show()
        else:
            plt.close()
        return f

    @staticmethod
    def _zoom_blend(base_rgba, top_rgba, alpha):
        """
        Alpha-composite `top` over `base` with an explicit per-pixel alpha.

        base.overlay is deliberately not used here: it squashes its weight
        through a sigmoid that returns ~0.71 for a weight of zero, so pixels
        with no jet tracer at all would still be covered by 70% of the jet
        colormap's dark low end and the greyscale underneath would be lost.
        A linear ramp leaves the base untouched at jmin and matches the colorbar.
        """
        a = alpha[..., None]
        rgb = base_rgba[..., :3] * (1.0 - a) + top_rgba[..., :3] * a
        return np.clip(rgb, 0, 255).astype(np.uint8)

    def overlap2_zoom_jet(self, boxes=((120, 120), (60, 60), (20, 20), (6, 3)),
                           imsize=2000, orientation='xy', showbar='bottom',
                           show=True, savefig_file=None, t0=0,
                           jmin=-5, jmax=0,
                           vmin=None, vmax=None, vlims=None,
                           center=None, panel_labels=False, title='',
                           T_max=1e5, r_max_kpc=15.0, type='gas', weight='mass',
                           cmap_density='gray', cmap_jet='plasma',
                           zoom_lines=True, zoom_color='white', zoom_lw=0.99,
                           zoom_outline='0.25', length_unit=None,
                           rho_label=None, jet_label=None, figsize=None,
                           scalebar_size=None, scalebar_label=None,
                           scalebar_color='white', scalebar_loc='lower center',
                           scalebar_fontsize=12, jet_axis=False,
                           jet_axis_vec=(1, 0, 0), jet_axis_length=None,
                           jet_axis_color='white', jet_axis_lw=0.8):
        """
        Row of panels zooming into the centre, jet tracer over a greyscale gas
        surface density map. The jet counterpart of overlap2_zoom_temp, sharing
        its frame, zoom boxes and connectors.

        The gas is greyscale so the colour channel is free for the jet tracer.
        Density is normalised per panel, because the column density inside a
        6 kpc box is far above that of a 120 kpc box and one shared range would
        leave the inner panels black or blown out; each panel therefore carries
        its own density bar. The jet tracer is on one range for the whole row,
        so its colours mean the same thing in every panel and it needs only a
        single shared bar, drawn vertically beside the maps.

        Requires a tracer field (Jet_Tracer, JetPassiveScalar or
        AdiosWindPassiveScalar, see jet_ism.JET_TRACER_FIELDS);
        get_channel_jet_tracer raises a clear error on snapshots without one.

        Parameters
        ----------
        boxes : sequence of (lbox, slab_width), widest to narrowest. A bare
            scalar entry means (lbox, lbox). Default
            ((120,120),(60,60),(20,20),(6,3)) in code length units.
        imsize : Npixel per panel. Each panel is a separate pass over the
            snapshot, and this method paints two channels per panel.
        orientation : 'xy' | 'yz' | 'xz' | 'face-on' | 'edge-on'. The disk frame
            is computed once and reused by every panel, so the row is a pure
            crop. 'face-on'/'edge-on' centre on the BH and ignore `center`.
        showbar : 'bottom' (density bar per panel + one shared jet bar) |
            'none' | 'blank'. 'right' is not supported.
        jmin, jmax : log jet tracer range, shared by every panel, which also sets
            the overlay opacity: transparent at jmin, opaque at jmax. Default
            (-5, 0), fixed so colours mean the same in every panel, snapshot and run.
        vmin, vmax, vlims : log gas surface density range in Msun/pc^2. None ->
            per-panel 1st/99th percentile. `vlims` takes one (lo, hi) per panel
            and is the way to pin the greyscale across a movie; the ranges used
            are always left on self.zoom_vlims.
        jet_axis : draw an arrow from each panel's centre along a fixed
            simulation-frame direction, default False. Useful once the panels
            are in the disk frame, where the launch axis is no longer any of the
            plotted axes.
        jet_axis_vec : that direction in the RAW simulation frame, default
            (1, 0, 0) -- the +x launch axis of the jet runs.
        jet_axis_length : each arm's 3D length in code length units. Default
            None -> that panel's own scalebar, so the marker stays legible from
            the widest panel to the narrowest. What is drawn is the projection,
            so an arm reaches the scalebar's length only when the axis lies in
            the plane of the sky; anything shorter is foreshortening, and an axis
            along the line of sight collapses to nothing.
        jet_axis_color, jet_axis_lw : marker colour and line width, default
            'white' and 0.8. It is drawn double-headed, with a small black hub at
            the launch point: a jet axis is bipolar, so the launch vector's sign
            carries no information.
        weight : passed to get_channel_jet_tracer. 'mass' (default) gives the
            mass-weighted mean jet tracer, sum(m X)/sum(m): a real fraction,
            independent of pixel size, so the colour tracks how jet-dominated
            the gas actually is and the jet spine stays bright as you zoom in.
            'tracer' instead paints the bare sum of X over the column, which is
            extensive -- it falls with pixel area and with how much jet material
            happens to lie along the sightline, so the jet appears to fade when
            zooming in even though nothing physical changed.
            'normalized': tracer mass per kpc^2 / snapshot's total tracer mass,
            to compare jet and radio-mode runs.
        cmap_density, cmap_jet : matplotlib colormap names for the gas and the
            jet. Default 'gray' and 'plasma'.
        type, T_max, r_max_kpc : disk-axis options for 'face-on'/'edge-on';
            type='stars' gives a much more aperture-stable axis.
        Remaining arguments behave as in overlap2_zoom_temp.

        Returns
        -------
        matplotlib Figure. The density range used per panel is also left on
        self.zoom_vlims as a list of (lo, hi) pairs.
        """
        _check_showbar(showbar)
        if showbar == 'right':
            raise ValueError(
                "showbar='right' is not supported by overlap2_zoom_jet: each panel "
                "has its own density normalization, so one shared density bar to "
                "the right would be wrong for all but one panel. Use 'bottom' "
                "(a density bar per panel plus the shared jet bar), 'none', or 'blank'."
            )

        norm_boxes = self._zoom_boxes(boxes)
        n = len(norm_boxes)
        vmins, vmaxs = self._zoom_resolve_vlims(vlims, vmin, vmax, n)
        sb_sizes = self._zoom_per_panel(scalebar_size, n, 'scalebar_size')
        sb_labels = self._zoom_per_panel(scalebar_label, n, 'scalebar_label')
        if rho_label is None:
            rho_label = r'$\log\,\Sigma_{\rm gas}$ [$M_\odot$ pc$^{-2}$]'
        if jet_label is None:
            jet_label = NORMALIZED_TRACER_LABEL if weight == 'normalized' else r'$\log{X_\text{jet}}$'

        proj, coords_override, center_use, length_unit, rot = self._zoom_frame(
            orientation, center, T_max, r_max_kpc, type, length_unit)

        greymap = make_colormap(cmap_density)
        jetcmap = make_colormap(cmap_jet)

        # The jet range is fixed, not derived from the data, so a colour means
        # the same jet fraction in every panel, every snapshot and every run
        # without anything having to be pinned.
        self.zoom_jlims = (jmin, jmax)

        imgs, used_vlims = [], []
        for i, (lb, sw) in enumerate(norm_boxes):
            ch = get_channel_gas_rhotemp(self.fn, center=center_use, lbox=lb,
                                         slab_width=sw, imsize=imsize,
                                         orientation=proj,
                                         coords_override=coords_override)
            # mass per pixel in code units -> Msun/pc^2, resolution independent
            sigma = ch[0] * surface_density_factor(self.UnitLength, self.UnitMass,
                                                   lb, imsize)
            lo, hi = self._zoom_auto_vlim(sigma, vmins[i], vmaxs[i], i, lb)
            chj = get_channel_jet_tracer(self.fn, center=center_use, lbox=lb,
                                         slab_width=sw, imsize=imsize,
                                         orientation=proj, weight=weight,
                                         coords_override=coords_override)
            # NL returns nan for empty pixels; gaepsi2 interpolates the raw array,
            # so clean them before indexing the colormap
            with np.errstate(divide='ignore', invalid='ignore'):
                sn = color.NL(sigma, range=(lo, hi))
                jn = color.NL(chj[1], range=(jmin, jmax))
            sn = np.clip(np.nan_to_num(sn, nan=0.0), 0.0, 1.0)
            jn = np.clip(np.nan_to_num(jn, nan=0.0), 0.0, 1.0)
            imgs.append(self._zoom_blend(greymap(sn), jetcmap(jn), jn))
            used_vlims.append((lo, hi))

        # --- layout: maps, a density bar per panel, one shared jet bar at right ---
        if showbar == 'bottom':
            if figsize is None:
                figsize = (3.3 * n, 4.6)
            f, axes = plt.subplots(2, n, height_ratios=[1.0, 0.17], figsize=figsize,
                                   squeeze=False)
            # right margin leaves the strip the shared jet bar is placed into
            f.subplots_adjust(wspace=0.08, hspace=0.05, right=0.93)
            map_axes = list(axes[0])
            gs = axes[1, 0].get_gridspec()
            for ax in axes[1]:
                ax.remove()
            gs_cbar = gs[1, :].subgridspec(1, n, wspace=0.45)
            cbar_axes = [f.add_subplot(gs_cbar[0, i]) for i in range(n)]
        else:
            if figsize is None:
                figsize = (3.3 * n, 3.7)
            f, axes = plt.subplots(1, n, figsize=figsize, squeeze=False)
            f.subplots_adjust(wspace=0.08)
            map_axes = list(axes[0])
            cbar_axes = None

        self._zoom_draw_panels(map_axes, norm_boxes, imgs, showbar, length_unit,
                               panel_labels, sb_sizes, sb_labels, title, t0,
                               zoom_lines, zoom_color, zoom_lw, zoom_outline,
                               scalebar_color, scalebar_loc, scalebar_fontsize,
                               jet_axis, jet_axis_vec, jet_axis_length,
                               jet_axis_color, jet_axis_lw, rot, proj)

        if cbar_axes is not None:
            # one greyscale density bar per panel, each on its own range
            for i, (lo, hi) in enumerate(used_vlims):
                cax = cbar_axes[i]
                grad = np.repeat((10 ** np.linspace(lo, hi, 256))[None, :], 8, axis=0)
                cax.imshow(greymap(color.NL(grad, range=(lo, hi))),
                           extent=[lo, hi, 0, 1], aspect='auto', origin='lower')
                cax.set_yticks([])
                self._zoom_style_cbar(cax, nticks=4, axis='x')
                # same quantity on every bar, only the range differs, so the
                # label goes once and each bar keeps its own ticks
                if i == 0:
                    cax.set_xlabel(rho_label, fontsize=10)
            self._zoom_center_cbars(f, cbar_axes, map_axes)

            # the jet range is shared, so one bar serves the whole row; put it
            # vertically beside the maps rather than under any single panel
            mp = map_axes[-1].get_position()
            jax = f.add_axes([mp.x1 + 0.010, mp.y0, 0.011, mp.height])
            jgrad = np.repeat((10 ** np.linspace(jmin, jmax, 256))[:, None], 8, axis=1)
            jax.imshow(jetcmap(color.NL(jgrad, range=(jmin, jmax))),
                       extent=[0, 1, jmin, jmax], aspect='auto', origin='lower')
            jax.set_xticks([])
            jax.yaxis.tick_right()
            jax.yaxis.set_label_position('right')
            jax.set_ylabel(jet_label, fontsize=11)
            self._zoom_style_cbar(jax, nticks=4, right=True, left=False)

        self.zoom_vlims = used_vlims

        if savefig_file is not None:
            plt.savefig(savefig_file, bbox_inches='tight', dpi=300)
        if show:
            plt.show()
        else:
            plt.close()
        return f

def overlap2_jet_temp_gif(figures_directory, lbox, slab_width, timestep=4):
    """
    Create a gif from the phase diagram images in the given directory
    Input: figures_directory (string, location of the figure files)
           timestep (integer, time between frames in the gif in ms, default is 4)
    Output: None
    """       
    ifilename = figures_directory + f'gaepsi_2jettemp_{lbox}_{slab_width}*.png'
    ofilename = figures_directory + f'/gaepsi_2jettemp_{lbox}_{slab_width}.gif'
    _make_gif(ifilename, ofilename, timestep)
