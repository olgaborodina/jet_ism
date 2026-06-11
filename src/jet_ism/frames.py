"""
Disk-aligned, BH-centered coordinate frame for PartType0 gas.

`get_disk_frame(part)` is the canonical entry point for any analysis that needs
"face-on / edge-on" geometry or a perpendicular-to-disk axis (outflow fluxes,
scale-height, line-of-sight kinematics):

    - Origin: the most-massive PartType5 (central SMBH). Positions *and* velocities
      are shifted to the BH rest frame, so velocity components in the returned
      frame are already gas-relative-to-BH.
    - Orientation: if PartType0/RotatedCoordinates and RotatedVelocities exist
      (Scott zoomins), they're trusted as the disk-aligned frame (n̂ = +z).
      Otherwise the angular-momentum vector of gas with T < T_max within
      r_max_kpc of the BH sets the disk normal and a rotation aligns it to +z.
    - Fallback: if no PartType5 exists, the gas-mass centroid replaces the BH.

Importing this module top-level via `from jet_ism import get_disk_frame` keeps
`maps.manypanels`, `outflows`, and external callers (AGN-cutout/cutout_utils.py)
from each rolling their own disk-finding logic.
"""
import numpy as np

from . import units_from_header, is_cutout
from .gas.general import get_temp


_KPC_CM = 3.086e21


def get_disk_frame(part, T_max=1e5, r_max_kpc=15.0):
    """Return PartType0 coords and velocities in a BH-centered, disk-aligned frame.

    Parameters
    ----------
    part : open h5py.File for the snapshot.
    T_max : K. Only gas colder than this contributes to the L axis.
    r_max_kpc : kpc. Only gas inside this radius from the BH contributes to L.
        Limiting to the disk-scale (~15 kpc) keeps outflowing material from
        polluting the axis. Pass None to use all cold gas.

    Returns
    -------
    coords : (N, 3) float32, BH-centered with n̂ rotated to +ẑ, in code length units.
    vels   : (N, 3) float32, BH-rest-frame velocities rotated into the same frame,
             in code velocity units.
    info   : dict with keys
        n_hat          : (3,) disk normal in the input (pre-rotation) frame
        source         : 'RotatedCoordinates' or 'computed_from_cold_gas'
        center_source  : 'blackhole' or 'gas_centroid'
        center         : (3,) BH (or gas-centroid) position in the input frame
        center_vel     : (3,) BH (or gas-centroid) velocity in the input frame
    """
    p0 = part['PartType0']
    mass = p0['Masses'][:]
    has_rotated = 'RotatedCoordinates' in p0 and 'RotatedVelocities' in p0
    has_bh = 'PartType5' in part and 'Masses' in part['PartType5']

    if has_rotated:
        coords_in = p0['RotatedCoordinates'][:]
        vels_in = p0['RotatedVelocities'][:]
        source = 'RotatedCoordinates'
    else:
        coords_in = p0['Coordinates'][:]
        vels_in = p0['Velocities'][:]
        source = 'computed_from_cold_gas'

    if has_bh:
        p5 = part['PartType5']
        bh_pos = p5['RotatedCoordinates' if has_rotated else 'Coordinates'][:]
        bh_vel = p5['RotatedVelocities' if has_rotated else 'Velocities'][:]
        bh_m = p5['Masses'][:]
        i_bh = int(np.argmax(bh_m))
        c_pos = bh_pos[i_bh].astype(np.float64)
        c_vel = bh_vel[i_bh].astype(np.float64)
        center_source = 'blackhole'
    else:
        c_pos = (mass[:, None] * coords_in).sum(0) / mass.sum()
        c_vel = (mass[:, None] * vels_in).sum(0) / mass.sum()
        center_source = 'gas_centroid'

    coords = coords_in - c_pos
    vels = vels_in - c_vel

    if has_rotated:
        n_hat = np.array([0.0, 0.0, 1.0])
    else:
        from scipy.spatial.transform import Rotation as R
        T = get_temp(part)
        sel = T < T_max
        if r_max_kpc is not None:
            u = units_from_header(part)
            if is_cutout(part):
                a = float(part['Header'].attrs['Time'])
                kpc_per_code = u.length / _KPC_CM * a / u.h
            else:
                kpc_per_code = u.length / _KPC_CM
            sel &= np.sum(coords * coords, axis=1) < (r_max_kpc / kpc_per_code) ** 2
        L = (mass[sel, None] * np.cross(coords[sel], vels[sel])).sum(0)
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
    }
