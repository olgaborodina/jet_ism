"""
Disk-aligned, BH-centered coordinate frame for PartType0 gas.

`get_disk_frame(part)` is the canonical entry point for any analysis that needs
"face-on / edge-on" geometry or a perpendicular-to-disk axis (outflow fluxes,
scale-height, line-of-sight kinematics):

    - Origin: the most-massive PartType5 (central SMBH). Positions *and* velocities
      are shifted to the BH rest frame, so velocity components in the returned
      frame are already gas-relative-to-BH.
    - Orientation: set by `type`. For type='gas' (default), if
      PartType0/RotatedCoordinates and RotatedVelocities exist (Scott zoomins)
      they're trusted as the disk-aligned frame (n̂ = +z); otherwise the
      angular-momentum vector of gas with T < T_max within r_max_kpc of the BH
      sets the disk normal. For type='stars', the PartType4 angular momentum
      within r_max_kpc sets it (computed from the raw frame — see below).
    - Fallback: if no PartType5 exists, the gas-mass centroid replaces the BH.

Importing this module top-level via `from jet_ism import get_disk_frame` keeps
`maps.manypanels`, `outflows`, and external callers (AGN-cutout/cutout_utils.py)
from each rolling their own disk-finding logic.
"""
import numpy as np

from . import units_from_header, is_cutout
from .gas.general import get_temp


_KPC_CM = 3.086e21


def _kpc_per_code(part):
    """kpc per code length unit, accounting for scale factor and h on cutouts."""
    u = units_from_header(part)
    if is_cutout(part):
        a = float(part['Header'].attrs['Time'])
        return u.length / _KPC_CM * a / u.h
    return u.length / _KPC_CM


def get_disk_frame(part, T_max=1e5, r_max_kpc=15.0, type='gas'):
    """Return PartType0 coords and velocities in a BH-centered, disk-aligned frame.

    Parameters
    ----------
    part : open h5py.File for the snapshot.
    T_max : K. Only gas colder than this contributes to the L axis (type='gas' only).
    r_max_kpc : kpc. Only particles inside this radius from the BH contribute to L.
        Limiting to the disk-scale (~15 kpc) keeps outflowing/accreting material
        from polluting the axis. Pass None to use all particles.
    type : {'gas', 'stars'}. Which population defines the disk normal.
        'gas'   - angular momentum of gas colder than T_max (default). Uses
                  PartType0/RotatedCoordinates directly when present.
        'stars' - angular momentum of PartType4 within r_max_kpc. Always computed
                  from the raw Coordinates, even when RotatedCoordinates exist,
                  because that shipped frame is gas-aligned.

    Returns
    -------
    coords : (N, 3) float32, BH-centered with n̂ rotated to +ẑ, in code length units.
    vels   : (N, 3) float32, BH-rest-frame velocities rotated into the same frame,
             in code velocity units.
    info   : dict with keys
        n_hat          : (3,) disk normal in the input (pre-rotation) frame
        source         : 'RotatedCoordinates', 'computed_from_cold_gas', or
                         'computed_from_stars'
        center_source  : 'blackhole' or 'gas_centroid'
        center         : (3,) BH (or gas-centroid) position in the input frame
        center_vel     : (3,) BH (or gas-centroid) velocity in the input frame
        R              : (3,3) rotation carrying a vector from the input frame
                         into the returned disk frame. Use it to carry a fixed
                         direction (e.g. the jet launch axis) into that frame.
                         Note "input frame" means whatever pos_key was read: for
                         a snapshot carrying RotatedCoordinates with type='gas'
                         that is already the shipped disk-aligned frame, so R is
                         the identity and a direction given in raw Coordinates
                         would not be carried correctly.
    """
    if type not in ('gas', 'stars'):
        raise ValueError("type must be 'gas' or 'stars'")

    p0 = part['PartType0']
    mass = p0['Masses'][:]
    has_rotated = 'RotatedCoordinates' in p0 and 'RotatedVelocities' in p0
    has_bh = 'PartType5' in part and 'Masses' in part['PartType5']

    # RotatedCoordinates is a gas/disk-aligned frame, so it is only a valid shortcut
    # for the gas-driven axis; a star-driven axis is computed from the raw frame.
    use_rotated = has_rotated and type == 'gas'
    pos_key = 'RotatedCoordinates' if use_rotated else 'Coordinates'
    vel_key = 'RotatedVelocities' if use_rotated else 'Velocities'

    coords_in = p0[pos_key][:]
    vels_in = p0[vel_key][:]

    if has_bh:
        p5 = part['PartType5']
        i_bh = int(np.argmax(p5['Masses'][:]))
        c_pos = p5[pos_key][:][i_bh].astype(np.float64)
        c_vel = p5[vel_key][:][i_bh].astype(np.float64)
        center_source = 'blackhole'
    else:
        c_pos = (mass[:, None] * coords_in).sum(0) / mass.sum()
        c_vel = (mass[:, None] * vels_in).sum(0) / mass.sum()
        center_source = 'gas_centroid'

    coords = coords_in - c_pos
    vels = vels_in - c_vel

    if use_rotated:
        n_hat = np.array([0.0, 0.0, 1.0])
        source = 'RotatedCoordinates'
    else:
        from scipy.spatial.transform import Rotation as R
        if type == 'gas':
            m_ax, ax_coords, ax_vels = mass, coords, vels
            sel = get_temp(part) < T_max
            source = 'computed_from_cold_gas'
        else:  # stars
            p4 = part['PartType4']
            m_ax = p4['Masses'][:]
            ax_coords = p4['Coordinates'][:] - c_pos
            ax_vels = p4['Velocities'][:] - c_vel
            sel = np.ones(m_ax.shape[0], dtype=bool)
            source = 'computed_from_stars'
        if r_max_kpc is not None:
            r2max = (r_max_kpc / _kpc_per_code(part)) ** 2
            sel = sel & (np.sum(ax_coords * ax_coords, axis=1) < r2max)
        L = (m_ax[sel, None] * np.cross(ax_coords[sel], ax_vels[sel])).sum(0)
        n_hat = L / np.linalg.norm(L)
        rot, _ = R.align_vectors([[0.0, 0.0, 1.0]], [n_hat])
        coords = rot.apply(coords)
        vels = rot.apply(vels)

    return coords.astype(np.float32), vels.astype(np.float32), {
        'n_hat': n_hat,
        'source': source,
        'center_source': center_source,
        'center': c_pos,
        'center_vel': c_vel,
        'R': np.eye(3) if use_rotated else rot.as_matrix(),
    }
