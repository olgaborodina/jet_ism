from .. import (unit_velocity, unit_length, unit_mass, unit_time_in_megayr, PROTONMASS, BOLTZMANN, mu, GAMMA, get_time_from_snap, get_time_title, rho_to_numdensity, _make_gif, megayear, get_center_vec, TEMP_HOT_MIN, get_disk_frame)
from .base import *
from .base import _nice_scalebar_size, _check_showbar, SHOWBAR_OPTIONS
from ..gas.general import *
from .get_channel import *
from .onepanel import _draw_jet_contour

import matplotlib.font_manager as fm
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


    def overlap2_jet_temp(self, lbox, slab_width=None, imsize=2000, orientation='xy', show=True, center=None, cmap_jet='plasma', showbar='bottom', title='', vmin=-2, vmax=2, jmin=-5, jmax=-0, tmin=2.5, tmax=7, savefig_file=None, t0=0,
                            scalebar_size=None, scalebar_label=None,
                            type='gas', r_max_kpc=15.0, T_max=1e5):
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
        """
        _check_showbar(showbar)
        BoxSize = self.BoxSize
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
                                          coords_override=coords_disk)
        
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
            axes[1][0].set_xlabel(r'$\log{X_\text{jet}}$', labelpad=2, fontsize=13)
            axes[1][0].set_yticklabels([])
            axes[1][0].set_yticks([])
            axes[2][0].imshow(cmap_density, extent=[vmin, vmax, vmin, vmax], aspect=0.055)
            axes[2][0].set_yticklabels([])
            axes[2][0].set_yticks([])
            axes[2][0].set_xlabel(r'log $\rho$ [$M_\odot$ pc$^{-2}$]', labelpad=2, fontsize=13)

            gs = axes[1, 1].get_gridspec()
            for ax in axes[1:, -1]:
                ax.remove()
            axbig = f.add_subplot(gs[1:, -1])
            axbig.imshow(cmap_density_temperature, extent=[t_low, t_up, vmax, vmin], aspect=0.4)
            axbig.set_xlim(t_low, t_up)
            axbig.set_xlabel(r'$\log T$ [K]', labelpad=2, fontsize=13)
            axbig.set_ylabel(r'log $\rho$ ' + '\n' + r' [$M_\odot$ pc$^{-2}$]', labelpad=2, fontsize=13)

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
            axes[0].imshow(np.transpose(cmap_jet, axes=(1,0,2)), extent=[jmax, jmin, jmax, jmin], aspect=18)
            axes[0].set_ylabel('log (jet tracer)', labelpad=2)
            axes[0].set_xticklabels([])
            axes[3].set_yticks([])
            axes[1].imshow(np.transpose(cmap_density, axes=(1,0,2)), extent=[vmax, vmin, vmax, vmin], aspect=18)
            axes[1].set_xticklabels([])
            axes[1].set_xticks([])
            axes[1].set_ylabel(r'log ($\rho$ [$M_\odot$ pc$^{-2}$])', labelpad=2)

            axes[4].imshow(np.transpose(cmap_density_temperature, axes=(1,0,2)), extent=[vmin, vmax, t_up, t_low], aspect=4.3)
            axes[4].set_ylabel('log (temperature [K])', labelpad=4)
            axes[4].set_xlabel(r'log ($\rho$ [$M_\odot$ pc$^{-2}$])', labelpad=2)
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
        ch_edge = get_channel_gas_rhotemp(self.fn, center=center_zero, lbox=lbox,
                                           slab_width=slab_width, imsize=imsize,
                                           orientation='xz', coords_override=coords_disk)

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
                          extent=[vmin, vmax, t_up, t_low], aspect=0.55)
            axbig.set_xlabel(r'$\log\,\rho$ [$M_\odot$ pc$^{-2}$]', fontsize=13)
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
                            extent=[vmin, vmax, t_up, t_low], aspect=4.1)
            axes[2].set_ylabel(r'$\log\,T$ [K]', labelpad=4)
            axes[2].set_xlabel(r'$\log\,\rho$ [$M_\odot$ pc$^{-2}$]', labelpad=2)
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
        ch_edge = get_channel_gas_rhotemp(self.fn, center=center_zero, lbox=lbox,
                                           slab_width=slab_width, imsize=imsize,
                                           orientation='xz', coords_override=coords_disk)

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
            img_rn = sfrmap(color.NL(ch_rn[1], range=(rmin, rmax)),
                             color.NL(cn0, range=(-7, -6)))
            scale = color.NL(ch_rn[1], range=(rmin, rmax))
            fields.append(overlay(img_dens, img_rn, 2 * np.nan_to_num(scale)))

        #-------- create cmaps:
        density_array = 10 ** np.linspace(vmin, vmax, 100)
        r_array = 10 ** np.linspace(rmin, rmax, 100)
        Density_cmap, R_cmap = np.meshgrid(density_array, r_array, indexing='ij')
        cbar_random = sfrmap(color.NL(R_cmap, range=(rmin, rmax)),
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
            axes[1][1].set_xlabel(r'log $\rho$ [$M_\odot$ pc$^{-2}$]', labelpad=2, fontsize=13)
            axes[1][1].set_yticks([])

        elif showbar == 'right':
            f, axes = plt.subplots(1, 4, width_ratios=[0.45, 0.45, 0.06, 0.06], figsize=(13, 5))
            f.subplots_adjust(wspace=0.3)
            _draw_panels(axes)
            axes[2].imshow(np.transpose(cbar_random, axes=(1, 0, 2)),
                            extent=[rmin, rmax, rmax, rmin], aspect=6.5)
            axes[2].set_ylabel(r'log random', labelpad=4)
            axes[2].set_xticks([])
            axes[3].imshow(np.transpose(cbar_density, axes=(1, 0, 2)),
                            extent=[vmin, vmax, vmax, vmin], aspect=6.5)
            axes[3].set_ylabel(r'log $\rho$ [$M_\odot$ pc$^{-2}$]', labelpad=4)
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
                           extent=[sv_low, sv_up, sv_up, sv_low], aspect='auto')
            axes[2].set_ylabel(r'$\sigma_v$ [km s$^{-1}$]', labelpad=4)
            axes[2].set_xticks([])
            axes[2].yaxis.tick_right(); axes[2].yaxis.set_label_position('right')
            axes[3].imshow(np.transpose(cbar_vl, axes=(1, 0, 2)),
                           extent=[v_low, v_up, v_up, v_low], aspect='auto')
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