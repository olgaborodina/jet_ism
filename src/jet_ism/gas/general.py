import sys    # needed for exit codes\
import numpy as np    # scientific computing package
import pandas as pd
import scipy as scp
import h5py    # hdf5 format
from pathlib import Path
from scipy.interpolate import RegularGridInterpolator

from .. import (PROTONMASS, BOLTZMANN, mu, GAMMA, KEV_IN_ERG,
                 get_time_from_snap, get_center_vec,
                 megayear, TEMP_HOT_MIN, TEMP_WARM_MIN,
                 units_from_header)


def get_molecular_h_fraction(snap_data):
    """
    Fraction of hydrogen nuclei bound in H2, restricted to the neutral hydrogen.
    Input: snap_data (snapshot data)
    Output: array of H2 fractions in [0, 0.5]

    SMUGGLE's MolecularHFrac is the Krumholz-McKee-Tumlinson column density
    prescription (src/SMUGGLE/H2_frac.c), a function of density, metallicity and
    the density gradient only. It carries no temperature or ionization
    dependence and is evaluated for every active gas cell, so it returns large
    values in hot ionized gas where no H2 survives. Multiplying by
    NeutralHydrogenAbundance limits H2 to the hydrogen that can actually host it.
    """
    if 'PartType0/MolecularHFrac' not in snap_data:
        raise KeyError(
            "molecular=True needs PartType0/MolecularHFrac, written by SMUGGLE runs "
            "with SMUGGLE_OUTPUT_MOLECULAR_FRACTION. This snapshot has no molecular "
            "field (TNG runs track no H2), so pass molecular=False.")
    return (snap_data['PartType0/MolecularHFrac'][:]
            * snap_data['PartType0/NeutralHydrogenAbundance'][:])


def get_hydrogen_helium_fractions(snap_data, primordial=True):
    """
    Per-cell hydrogen and helium mass fractions.
    Input: snap_data (snapshot data)
    Output: (X, Y), arrays when the run tracks GFM_Metals, scalars otherwise

    GFM writes the hydrogen and helium mass fractions in the first two columns of
    PartType0/GFM_Metals, so enriched cells can be treated with their actual
    composition instead of the primordial X = 0.76. Runs without GFM fall back to
    the primordial values, which reproduce the fixed-X result exactly.
    """
    if primordial:
        X_primordial = 0.76
        return X_primordial, 1 - X_primordial
    else:
        try:
            metals = snap_data['PartType0/GFM_Metals']
            return metals[:, 0], metals[:, 1]
        except (KeyError, IndexError, ValueError):
            raise ValueError('no GFM_Metals property, use primordial=True')



def get_mean_molecular_weight(snap_data, primordial=True, molecular=False):
    """
    Calculate mean molecular weight for cells in file
    Input: snap_data (snapshot data),
           molecular (include H2 in the mean molecular weight, SMUGGLE only, default is False;
                      H2 is only counted where the atomic temperature is below TEMP_WARM_MIN)
    Output: mean molecular weight in units of the proton mass
    """
    X, Y = get_hydrogen_helium_fractions(snap_data, primordial=primordial)
    n_electrons = snap_data['PartType0/ElectronAbundance'][:]
    # reduces to 4 / (3X + 1 + 4X ne) when Y = 1 - X
    mu_atomic = 1 / (X + Y / 4 + X * n_electrons)
    if not molecular:
        return mu_atomic
    # KMT MolecularHFrac is temperature-blind (density/metallicity/gradient only), so it
    # labels dense warm gas as molecular even where H2 cannot survive — notably the
    # photoionization-clamped cells held at PhotoionizationGasTemp (~1e4-2e4 K). Trust it
    # only in cold gas: gate on the atomic temperature being below TEMP_WARM_MIN.
    u = units_from_header(snap_data)
    T_atomic = ((GAMMA - 1) * snap_data['PartType0/InternalEnergy'][:]
                * PROTONMASS * mu_atomic / BOLTZMANN * u.velocity * u.velocity)
    f_h2 = np.where(T_atomic < TEMP_WARM_MIN, get_molecular_h_fraction(snap_data), 0.0)
    return 1 / (X * (1 - f_h2 / 2) + Y / 4 + X * n_electrons)


def get_temp(snap_data, gamma=GAMMA, approach='local', primordial=True, molecular=False):
    """
    Calculate temperature for cells in file
    Input: snap_data (snapshot data),
           gamma (adiabatic index, unitless, default is GAMMA),
           approach (uniform or local, depending on how we want to estimate mean molecular weight mu, default is local)
           molecular (include H2 in the mean molecular weight, SMUGGLE only, default is False)
    Output: temperature in Kelvin
    """
    u = units_from_header(snap_data)
    utherm = snap_data['PartType0/InternalEnergy'][:]
    if approach == 'uniform':
        if molecular:
            raise ValueError("molecular=True requires approach='local'")
        return (gamma - 1) * utherm  * PROTONMASS * mu / BOLTZMANN * u.velocity * u.velocity
    elif approach == 'local':
        mu_local = get_mean_molecular_weight(snap_data, primordial=primordial, molecular=molecular)
        return (gamma - 1) * utherm  * PROTONMASS * mu_local / BOLTZMANN * u.velocity * u.velocity
    else:
        raise ValueError("Invalid approach option, must be 'uniform' or 'local'")

def get_soundspeed(snap_data, gamma=GAMMA):
    """
    Calculate speed of sound for all cells in file
    Input: snap_data (snapshot data), 
           gamma (adiabatic index, unitless, default is GAMMA), 
    Output: speed of sound in cm/s
    """
    return np.sqrt(gamma * (gamma - 1) * snap_data['PartType0/InternalEnergy'][:]) * units_from_header(snap_data).velocity

def get_kinetic_energy(snap_data):
    """
    Calculate kinetic energy for all cells in file
    Input: snap_data (snapshot data)
    Output: kinetic energy in simulation units
    """
    velocity_sq = (snap_data['PartType0/Velocities'][:][:,0] ** 2 +
               snap_data['PartType0/Velocities'][:][:,1] ** 2 +
               snap_data['PartType0/Velocities'][:][:,2] ** 2)
    return velocity_sq * snap_data['PartType0/Masses'][:] / 2

def get_thermal_energy(snap_data):
    """
    Calculate thermal energy for all cells in file assuming there is no other internal energy source
    Input: snap_data (snapshot data)
    Output: thermal energy in simulation units
    """    
    return snap_data['PartType0/InternalEnergy'][:] * snap_data['PartType0/Masses'][:]

def get_entropy(snap_data, electrons=True):
    """
    Calculate the entropic function K = kT / n^(2/3) for all cells in file
    Input: snap_data (snapshot data),
           electrons (use the electron number density, the X-ray convention, and
                      the total particle number density if False, default is True)
    Output: entropy in keV cm^2

    With electrons=True the result is directly comparable to observed cluster and
    halo entropy profiles, but is infinite where ElectronAbundance is zero (0.7%
    of cells in the SMUGGLE runs, all cold neutral gas). electrons=False stays
    finite everywhere.
    """
    u = units_from_header(snap_data)
    temperatures = get_temp(snap_data)
    density = snap_data['PartType0/Density'][:] * u.density
    if electrons:
        X, _ = get_hydrogen_helium_fractions(snap_data)
        numdensity = snap_data['PartType0/ElectronAbundance'][:] * X * density / PROTONMASS
    else:
        numdensity = density / (get_mean_molecular_weight(snap_data) * PROTONMASS)
    return BOLTZMANN * temperatures / KEV_IN_ERG / numdensity ** (2 / 3)

def get_mass_of_phases(output_directory, onekpc=False):
    """
    Calculate evolution of total mass of cells 
    Input: output_directory (string, location of the output files) 
           onekpc (boolean, controls if we focus on the central 1kpc of the box, default is True)
    Output: numpy array with columns: time in Myr, masses of the cells in cold phase, of warm phase, and hot phase in simulation units.
    """
    i_file = 0  # skip snap 0
    mass_phases = []
    while True:
        i_file += 1
        filename = "snap_%03d.hdf5" % (i_file)
        try:
            snap_data = h5py.File(output_directory + filename, "r")
        except:
            break
    
        time = get_time_from_snap(snap_data) * units_from_header(snap_data).time_in_myr
        temperatures = get_temp(snap_data, GAMMA)
        x,y,z = snap_data['PartType0/Coordinates'][:].T
        masses = snap_data['PartType0/Masses'][:]
        cx, cy, cz = get_center_vec(snap_data)

        if onekpc == True:
            mask_hot = (temperatures > TEMP_HOT_MIN) & ((x - cx) > 500) & ((x - cx) < 1500) & ((y - cy) > 500) & ((y - cy) < 1500) & ((z - cz) > 500) & ((z - cz) < 1500)
            mask_warm = (temperatures < TEMP_HOT_MIN) & (temperatures > TEMP_WARM_MIN) & ((x - cx) > 500) & ((x - cx) < 1500) & ((y - cy) > 500) & ((y - cy) < 1500) & ((z - cz) > 500) & ((z - cz) < 1500)
            mask_cold = (temperatures < TEMP_WARM_MIN) & ((x - cx) > 500) & ((x - cx) < 1500) & ((y - cy) > 500) & ((y - cy) < 1500) & ((z - cz) > 500) & ((z - cz) < 1500)

        elif onekpc == False:
            mask_hot = (temperatures > TEMP_HOT_MIN)
            mask_warm = (temperatures < TEMP_HOT_MIN) & (temperatures > TEMP_WARM_MIN) 
            mask_cold = (temperatures < TEMP_WARM_MIN)
        else:
            raise ValueError("Invalid onekpc option, must be True or False")
        
        mass_phases.append([time, masses[mask_cold].sum(), masses[mask_warm].sum(), masses[mask_hot].sum()])
    return np.array(mass_phases).T


def calculate_ram_pressure(snap_data):
    """
    Calculate ram pressure for all cells in file
    Input: snap_data (snapshot data)
    Output: ram pressure in cgs units
    """
    u = units_from_header(snap_data)
    vx, vy, vz = snap_data['PartType0/Velocities'][:].T
    density = snap_data['PartType0/Density'][:]

    v_total_sq = vx ** 2 + vy ** 2 + vz ** 2

    ram_pressure = density * v_total_sq * u.density * u.velocity * u.velocity
    return ram_pressure
    
    
def calculate_thermal_pressure(snap_data):
    """
    Calculate thermal pressure for all cells in file
    Input: snap_data (snapshot data)
    Output: thermal pressure in cgs units
    """
    density = snap_data['PartType0/Density'][:]
    temperature = get_temp(snap_data, GAMMA)
    number_density = density * units_from_header(snap_data).rho_to_numdensity
    thermal_pressure = temperature * number_density * BOLTZMANN

    return thermal_pressure

def calculate_soundspeed_from_T(T, gamma=GAMMA):
    """
    Calculate speed of sound for all cells in file
    Input: temperature in K, 
           gamma (adiabatic index, unitless, default is GAMMA), 
    Output: speed of sound in cm/s
    """
    return np.sqrt(gamma * T * BOLTZMANN / PROTONMASS/ mu)


def calculate_gas_tcool(T, rho, metallicity, Z_a=0, cap=True, rho_to_numdensity=None):
        """
        u and rho in code unit
        return cooling time in Myr
        checked from snapshot to see if it is consistent with Utherm/coolrate

        rho_to_numdensity: conversion factor from code density to physical
                           number density n (cm^-3, using mean molecular weight mu).
                           Defaults to the module-global rho_to_numdensity (2 kpc
                           convention). Pass units_from_header(snap_data).rho_to_numdensity
                           for cutouts.
        """
        if rho_to_numdensity is None:
            from .. import rho_to_numdensity as _default_rho_to_n
            rho_to_numdensity = _default_rho_to_n
        data = np.load('./Lambda_tab.npz')
        Lambda_tab = data['Lambda_tab']
        redshifts  = data['redshifts']
        Zs         = data['Zs']
        log_Tbins  = data['log_Tbins']
        log_nHbins = data['log_nHbins']
        Lambda      = RegularGridInterpolator((log_nHbins,log_Tbins,Zs,redshifts),
                                            Lambda_tab, bounds_error=False, fill_value=0)
        x_h = 0.76
        muH = 1./x_h
        #-------------------------------------------
        nH = rho * rho_to_numdensity
        lognH = np.log10(nH)

        logT = np.log10(T)

        if cap == True:
            lognH[lognH >max(log_nHbins)]=max(log_nHbins)
            lognH[lognH <min(log_nHbins)]=min(log_nHbins)
            logT[logT>max(log_Tbins)]=max(log_Tbins)
            logT[logT<min(log_Tbins)]=min(log_Tbins)
            metallicity[metallicity>max(Zs)] = max(Zs)
            metallicity[metallicity<min(Zs)] = min(Zs)

        Edotcool = nH * Lambda((lognH,logT,metallicity,Z_a))
        Edotcool[Edotcool == 0] = 1e-20
        tcool = ((muH/mu)**2)* 1.5*(BOLTZMANN*T)/Edotcool

        return tcool/megayear # in Myr

    