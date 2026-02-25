#!/usr/bin/env python3
"""
Analyze ORBv3/ASE extxyz trajectories with MDAnalysis (fast).

Subcommands:
  density  → density vs time
  msd      → water diffusion from MSD (O-only or (optional) COM if residues known)
  rdf      → g(r): water O–O, O–H, sugar O – water O
  hbonds   → hydrogen-bond stats (water–water, optional water→sugar)

Assumptions:
- First N atoms (default 75) are trehalose; the rest are water.
- Trajectory is extended XYZ with Lattice=... (ASE writes this).
- Time per *saved* frame is dt_fs * write_interval, pulled from run.meta.json,
  but can be overridden via CLI.

Dependencies:
  MDAnalysis, chemfiles plugin (MDAnalysis-chemfiles), numpy, matplotlib (optional).
"""

from __future__ import annotations
import argparse, json, math
from pathlib import Path
import numpy as np
import ast
import warnings

# MDAnalysis + chemfiles
import MDAnalysis as mda
from MDAnalysis.topology.guessers import guess_masses
from MDAnalysis.analysis import rdf, msd, hydrogenbonds
#from MDAnalysis.transformations import unwrap
from MDAnalysis.transformations import nojump
from MDAnalysis.lib.distances import distance_array

try:
    from solvation_analysis import solute as sa_solute
    from solvation_analysis.residence import Residence as SAResidence
#    from solvation_analysis.residence import Residence
    from solvation_analysis.coordination import Coordination as SACoord
    from solvation_analysis import rdf_parser as SA_RDF
    HAVE_SA = True
except Exception:
    HAVE_SA = False

from MDAnalysis.coordinates.memory import MemoryReader

AMU_TO_G = 1.66053906660e-24
A3_TO_CM3 = 1e-24
KB = 1.380649e-23  # J/K
A3_TO_M3 = 1e-30   # Å^3 -> m^3
EV_A3_TO_PA = 1.602176634e-19 / 1e-30  # (eV/Å^3) -> Pa = 1.602e11 Pa
GPA_TO_PA = 1e9
BAR_TO_PA = 1e5
ATM_TO_PA = 101325.0


# --- new helper: parse per-frame Lattice from extxyz and build MDAnalysis dimensions ----
import re
import numpy as np

def _autocorr_fft(x: np.ndarray) -> np.ndarray:
    """
    Unbiased autocorrelation via FFT for a 1D signal.
    Returns C[t] for t=0..N-1 with C[0]=var+mean^2 (mean removed upstream).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 2:
        return np.zeros_like(x)

    # zero-pad to 2n for circular-to-linear
    f = np.fft.rfft(x, n=2*n)
    ac = np.fft.irfft(f * np.conjugate(f), n=2*n)[:n]
    # unbiased normalization: divide by (n - t)
    denom = np.arange(n, 0, -1, dtype=float)
    return ac / denom

def autocorr_fft_unbiased(x: np.ndarray) -> np.ndarray:
    """
    Unbiased autocorrelation via FFT for 1D signal x.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    x = x - x.mean()
    f = np.fft.rfft(x, n=2*n)
    ac = np.fft.irfft(f * np.conjugate(f), n=2*n)[:n]
    return ac / np.arange(n, 0, -1, dtype=float)

def _running_trapz(y: np.ndarray, dt: float) -> np.ndarray:
    """
    Running integral I(t) = ∫_0^t y(t') dt' using trapezoid rule.
    dt in seconds, y in (Pa^2).
    """
    y = np.asarray(y, dtype=float)
    if y.size == 0:
        return y
    out = np.zeros_like(y)
    # trapezoid cumulative: out[i] = out[i-1] + 0.5*(y[i-1]+y[i])*dt
    for i in range(1, y.size):
        out[i] = out[i-1] + 0.5 * (y[i-1] + y[i]) * dt
    return out


def _parse_extxyz_kv(comment: str) -> dict:
    """
    Parse extxyz comment line into a dict of key -> raw string.
    Handles formats like: key=value key="..." key={...}
    """
    d = {}
    # split by spaces but keep quoted blocks
    # crude but works well for ASE-ish comment lines
    parts = re.findall(r'''(\w+)=(".*?"|\{.*?\}|\[.*?\]|\(.*?\)|[^ ]+)''', comment)
    for k, v in parts:
        d[k] = v
    return d


def _as_float_list(v: str) -> list[float] | None:
    """
    Try to turn a string like "1 2 3", "[1,2,3]", "(1,2,3)" or "{1 2 3}" into floats.
    """
    if v is None:
        return None
    s = v.strip()
    # strip outer quotes
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        s = s[1:-1].strip()

    # common bracketed forms
    if (s.startswith("[") and s.endswith("]")) or (s.startswith("(") and s.endswith(")")):
        try:
            obj = ast.literal_eval(s)
            if isinstance(obj, (list, tuple)) and all(isinstance(x, (int, float)) for x in obj):
                return [float(x) for x in obj]
        except Exception:
            pass

    # brace form "{...}"
    if s.startswith("{") and s.endswith("}"):
        s = s[1:-1].strip()

    # space / comma separated numbers
    toks = re.split(r"[,\s]+", s.strip())
    toks = [t for t in toks if t]
    try:
        return [float(t) for t in toks]
    except Exception:
        return None

def stress9_from_extxyz(traj_path: Path) -> np.ndarray:
    """
    Parse per-frame 3x3 stress tensor from extxyz comment lines:
      stress="sxx sxy sxz syx syy syz szx szy szz"
    Returns array (n_frames, 3, 3) in raw units.
    """
    out = []
    with open(traj_path, "r", errors="ignore") as fh:
        while True:
            head = fh.readline()
            if not head:
                break
            try:
                nat = int(head.strip())
            except Exception:
                break
            comment = fh.readline() or ""
            m = re.search(r'\bstress="([^"]+)"', comment)
            if m:
                vals = [float(x) for x in m.group(1).split()]
                if len(vals) == 9:
                    out.append(np.array(vals, dtype=float).reshape(3, 3))
            # skip nat coordinate lines
            for _ in range(nat):
                fh.readline()
    if not out:
        raise RuntimeError("No stress=\"...\" field found in extxyz comment lines.")
    return np.asarray(out, dtype=float)

def _stress6_to_mat(st6: np.ndarray) -> np.ndarray:
    """
    Convert 6-vector stress to 3x3 matrix.

    We accept either common conventions:
      (xx, yy, zz, yz, xz, xy)  [ASE stress order]
      (xx, yy, zz, xy, xz, yz)  [less common]

    Heuristic: try ASE first; if symmetry looks odd, swap.
    """
    st6 = np.asarray(st6, dtype=float).ravel()
    if st6.size != 6:
        raise ValueError("stress6 must have length 6")

    # ASE: [xx, yy, zz, yz, xz, xy]
    xx, yy, zz, yz, xz, xy = st6
    M1 = np.array([[xx, xy, xz],
                   [xy, yy, yz],
                   [xz, yz, zz]], dtype=float)

    # Alt: [xx, yy, zz, xy, xz, yz]
    xx, yy, zz, xy2, xz2, yz2 = st6
    M2 = np.array([[xx, xy2, xz2],
                   [xy2, yy, yz2],
                   [xz2, yz2, zz]], dtype=float)

    # Both are symmetric by construction; pick one that matches "typical" magnitudes:
    # off-diagonals usually smaller than diagonals (not always, but good heuristic).
    score1 = np.nanmean(np.abs(np.diag(M1))) / (np.nanmean(np.abs(M1[np.triu_indices(3, 1)])) + 1e-30)
    score2 = np.nanmean(np.abs(np.diag(M2))) / (np.nanmean(np.abs(M2[np.triu_indices(3, 1)])) + 1e-30)
    return M1 if score1 >= score2 else M2


def stress_tensor_from_extxyz(traj_path: Path) -> tuple[np.ndarray, str]:
    """
    Parse per-frame stress / pressure tensor from extxyz comment lines.

    Returns:
      stress: (n_frames, 3, 3) in *raw units* (we detect/convert later)
      unit_hint: string describing what we think the units are (best-effort)

    Looks for keys (in order): stress, Stress, virial, Virial, pressure, Pressure, p_tensor, pressure_tensor.
    Accepts:
      - 9 numbers (row-major 3x3)
      - 6 numbers (xx yy zz yz xz xy) or variant; converted to symmetric 3x3
    """
    keys = ("stress", "Stress", "virial", "Virial", "pressure", "Pressure",
            "p_tensor", "pressure_tensor", "PressureTensor", "ptensor")

    frames = []
    unit_hint = "unknown"
    with open(traj_path, "r", errors="ignore") as fh:
        while True:
            head = fh.readline()
            if not head:
                break
            try:
                nat = int(head.strip())
            except Exception:
                break
            comment = fh.readline() or ""
            kv = _parse_extxyz_kv(comment)

            raw = None
            for k in keys:
                if k in kv:
                    raw = kv[k]
                    break

            if raw is not None:
                vals = _as_float_list(raw)
                if vals is None:
                    pass
                else:
                    arr = np.asarray(vals, dtype=float)
                    if arr.size == 9:
                        M = arr.reshape(3, 3)
                        frames.append(M)
                    elif arr.size == 6:
                        M = _stress6_to_mat(arr)
                        frames.append(M)

            # try to sniff units from comment line
            # very loose: look for "GPa", "bar", "atm", "eV/A^3"
            if unit_hint == "unknown":
                c = comment.lower()
                if "ev" in c and "a^3" in c:
                    unit_hint = "eV/Å^3"
                elif "gpa" in c:
                    unit_hint = "GPa"
                elif "bar" in c:
                    unit_hint = "bar"
                elif "atm" in c:
                    unit_hint = "atm"
                elif "pa" in c and "kpa" not in c and "mpa" not in c and "gpa" not in c:
                    unit_hint = "Pa"

            # skip coordinates
            for _ in range(nat):
                fh.readline()

    if not frames:
        raise RuntimeError(
            "No stress/pressure/virial field found in extxyz comment lines.\n"
            "Your viscosity calculation needs per-frame stress tensor data."
        )
    return np.asarray(frames, dtype=float), unit_hint


#def convert_stress_to_pa(stress_raw: np.ndarray, unit_hint: str) -> tuple[np.ndarray, str]:
#    """
#    Convert stress tensor to Pascals (Pa).
#
#    If unit_hint is unknown, we use a magnitude heuristic:
#      - if typical |diag| ~ 0.1..10: treat as eV/Å^3 (common ASE)
#      - if typical |diag| ~ 0.01..1e3: ambiguous; fallback to eV/Å^3 unless it looks like GPa/bar/atm
#      - if typical |diag| > 1e6: probably already Pa
#    """
#    S = np.asarray(stress_raw, dtype=float)
#    med = float(np.nanmedian(np.abs(S)))
#    hint = (unit_hint or "unknown").lower()
#
#    if "ev" in hint:
#        return S * EV_A3_TO_PA, "eV/Å^3 -> Pa"
#    if "gpa" in hint:
#        return S * GPA_TO_PA, "GPa -> Pa"
#    if "bar" in hint:
#        return S * BAR_TO_PA, "bar -> Pa"
#    if "atm" in hint:
#        return S * ATM_TO_PA, "atm -> Pa"
#    if hint.strip() == "pa":
#        return S, "Pa"
#
#    # heuristic
#    # eV/Å^3 typical liquid stresses are ~0.001–0.1 eV/Å^3 (-> 0.16–16 GPa)
#    if med < 1e3:  # not already Pa-scale
#        return S * EV_A3_TO_PA, "heuristic: assumed eV/Å^3 -> Pa"
#    return S, "heuristic: assumed Pa"

def convert_stress_to_pa(stress_raw: np.ndarray, units: str):
    units_in = units.lower()

    if units_in in ("ev/a3", "ev/ang^3", "ev/a^3", "ev/å^3"):
        return stress_raw * EV_A3_TO_PA, "eV/Å^3 → Pa"
    if units_in == "gpa":
        return stress_raw * 1e9, "GPa → Pa"
    if units_in == "pa":
        return stress_raw, "Pa (no conversion)"

    # auto
    med = float(np.median(np.abs(stress_raw)))
    if med < 1e3:
        return stress_raw * EV_A3_TO_PA, "auto assumed eV/Å^3 → Pa"
    if med > 1e6:
        return stress_raw, "auto assumed Pa"
    return stress_raw * EV_A3_TO_PA, "auto defaulted eV/Å^3 → Pa"


def do_viscosity(traj_path: Path, 
                 stride: int,
                 T_K: float|None,
                 skip_ps: float,
                 tmax_ps: float|None,
                 stress_units: str,
                 csv: str|None, 
                 png: str|None,
                 force_xyz: bool,
                 dt_fs: float|None,
                 write_interval: int|None):
    """
    Green–Kubo viscosity from stress/pressure tensor autocorrelation.

    Requirements:
      - extxyz comment line must include stress/pressure/virial per frame (6 or 9 numbers).
      - temperature provided via --T or run.meta.json (key: temperature_K or T_K or temperature).

    Outputs:
      - prints eta estimate (Pa·s and mPa·s)
      - optional CSV: time_ps, Cxy, Cxz, Cyz, Cavg, eta_xy, eta_xz, eta_yz, eta_avg
      - optional plot: Cavg(t) and eta_avg(t)
    """
    print(f"[debug] do_viscosity received stress_units={stress_units!r}")
    # Universe for volume/time axis (PBC handled like your other commands)
    frame_dt_ps, _, _ = frame_dt_ps_from_meta(traj_path, dt_fs, write_interval)
    u = build_universe(traj_path, frame_dt_ps, force_xyz=force_xyz, add_nojump=False)

    # Temperature
    meta = load_meta(traj_path)
    if T_K is None:
        for k in ("temperature_K", "T_K", "temperature", "T"):
            if k in meta:
                try:
                    T_K = float(meta[k])
                    break
                except Exception:
                    pass
    if T_K is None or not np.isfinite(T_K):
        raise RuntimeError("Temperature not found. Provide --T (Kelvin) or put temperature_K in run.meta.json.")

    # Read stress tensors from extxyz comment lines
    S_raw, unit_hint = stress_tensor_from_extxyz(traj_path)
    #S_pa, conv_note = convert_stress_to_pa(S_raw, unit_hint)
    S_pa, conv_label = convert_stress_to_pa(S_raw, stress_units)
    S_pa = 0.5*(S_pa + np.transpose(S_pa, (0,2,1)))
    print(f"Stress units arg: {stress_units} | conversion: {conv_label}")


    # Match frames between stress parse and Universe trajectory as best-effort:
    # We assume extxyz stress entries are per saved frame and aligned with trajectory frames.
    nS = S_pa.shape[0]

    # Build time axis and volumes with stride + skip
    times_ps = []
    vols_m3 = []

    # Determine which frames we keep (stride + skip)
    # Use MDAnalysis time to filter skip_ps. If MDAnalysis frames mismatch count, we cap to min length.
    for ts in u.trajectory[::stride]:
        times_ps.append(u.trajectory.time)
        vols_m3.append(ts.volume * A3_TO_M3)

    times_ps = np.asarray(times_ps, dtype=float)
    vols_m3 = np.asarray(vols_m3, dtype=float)

    # Cap to the stress length (or vice versa)
    n = min(times_ps.size, nS)
    times_ps = times_ps[:n]
    vols_m3 = vols_m3[:n]
    S_pa = S_pa[:n]

    # Apply skip_ps (equil discard)
    keep = times_ps >= float(skip_ps)
    if keep.sum() < 10:
        raise RuntimeError(f"Not enough frames after --skip-ps {skip_ps}. Have {keep.sum()} frames.")

    times_ps = times_ps[keep]
    vols_m3 = vols_m3[keep]
    S_pa = S_pa[keep]
    n = times_ps.size

    # Effective dt (seconds)
    # Use median step from time axis (ps)
    dt_ps = float(np.nanmedian(np.diff(times_ps)))
    dt_s = dt_ps * 1e-12

    # Optionally limit correlation length
    if tmax_ps is not None and tmax_ps > 0:
        m = int(round(tmax_ps / dt_ps))
        m = max(2, min(m, n))
    else:
        m = n  # full length

    # Extract off-diagonal shear components
    Pxy = S_pa[:, 0, 1].copy()
    Pxz = S_pa[:, 0, 2].copy()
    Pyz = S_pa[:, 1, 2].copy()

    # Remove mean (important)
    Pxy -= np.mean(Pxy)
    Pxz -= np.mean(Pxz)
    Pyz -= np.mean(Pyz)

    # Autocorrelations (Pa^2)
    Cxy = _autocorr_fft(Pxy)[:m]
    Cxz = _autocorr_fft(Pxz)[:m]
    Cyz = _autocorr_fft(Pyz)[:m]
    Cavg = (Cxy + Cxz + Cyz) / 3.0

    # Volume factor: best practice is to use instantaneous V(t) only if doing more advanced formulations.
    # Here we use mean volume over the analyzed region.
    V = float(np.mean(vols_m3))
    pref = V / (KB * float(T_K))  # units: m^3 / (J/K * K) = m^3 / J

    # Running integrals -> eta(t) (Pa*s)
    Ixy = _running_trapz(Cxy, dt_s)
    Ixz = _running_trapz(Cxz, dt_s)
    Iyz = _running_trapz(Cyz, dt_s)
    Iavg = _running_trapz(Cavg, dt_s)

    etaxy = pref * Ixy
    etaxz = pref * Ixz
    etayz = pref * Iyz
    eta = pref * Iavg

    t_corr_ps = np.arange(m, dtype=float) * dt_ps

    # Point estimate: take last point (or you can take plateau average)
    #eta_est = float(eta[-1])
    # plateau average over last 25% of correlation window
#    i0 = int(0.75 * m)
#    eta_est = float(np.mean(eta[i0:]))
#    eta_est_err = float(np.std(eta[i0:]) / np.sqrt(max(1, m - i0)))

    # Endpoint (true t_end)
    eta_end = float(eta[-1])
    etaxy_end = float(etaxy[-1])
    etaxz_end = float(etaxz[-1])
    etayz_end = float(etayz[-1])
    
    # Plateau mean (e.g., last 25% of window)
    i0 = int(0.75 * m)
    eta_pl = float(np.mean(eta[i0:]))
    etaxy_pl = float(np.mean(etaxy[i0:]))
    etaxz_pl = float(np.mean(etaxz[i0:]))
    etayz_pl = float(np.mean(etayz[i0:]))
    
    eta_pl_se = float(np.std(eta[i0:]) / np.sqrt(max(1, m - i0)))


    print("---- viscosity (Green–Kubo) ----")
    print(f"Temperature: {T_K:.2f} K")
    print(f"Stress units: {unit_hint} | conversion: {conv_label}")
    print(f"Frames used: {n} (stride={stride}, skipped < {skip_ps} ps)")
    print(f"dt ≈ {dt_ps:.4f} ps, correlation length = {t_corr_ps[-1]:.2f} ps")
    print(f"Mean volume: {V:.3e} m^3")
#    print(f"eta(t_end) = {eta_est:.4e} Pa·s = {eta_est*1e3:.4f} mPa·s")
#    print("Component-wise eta(t_end) [mPa·s]: "
#          f"xy={etaxy[-1]*1e3:.4f}, xz={etaxz[-1]*1e3:.4f}, yz={etayz[-1]*1e3:.4f}")
    print(f"eta_end = {eta_end:.4e} Pa·s = {eta_end*1e3:.4f} mPa·s")
    print(f"eta_plateau(last25%) = {eta_pl:.4e} ± {eta_pl_se:.1e} Pa·s = {eta_pl*1e3:.4f} mPa·s")
    print("Components plateau [mPa·s]: "
          f"xy={etaxy_pl*1e3:.4f}, xz={etaxz_pl*1e3:.4f}, yz={etayz_pl*1e3:.4f}")
    print("Components end [mPa·s]: "
          f"xy={etaxy_end*1e3:.4f}, xz={etaxz_end*1e3:.4f}, yz={etayz_end*1e3:.4f}")



    if csv:
        out = np.c_[t_corr_ps, Cxy, Cxz, Cyz, Cavg, etaxy, etaxz, etayz, eta]
        hdr = "t_ps,Cxy_Pa2,Cxz_Pa2,Cyz_Pa2,Cavg_Pa2,eta_xy_Pa_s,eta_xz_Pa_s,eta_yz_Pa_s,eta_avg_Pa_s"
        np.savetxt(csv, out, delimiter=",", header=hdr)
        print(f"wrote {csv}")

    if png:
        import matplotlib.pyplot as plt
        # Plot correlation and running viscosity
        plt.figure()
        plt.plot(t_corr_ps, Cavg, lw=1)
        plt.xlabel("time (ps)")
        plt.ylabel(r"$\langle P_{\alpha\beta}(0)P_{\alpha\beta}(t)\rangle$ (Pa$^2$)")
        plt.tight_layout()
        plt.savefig(png.replace(".png", "_C.png"), dpi=200)
        print(f"wrote {png.replace('.png','_C.png')}")

        plt.figure()
        plt.plot(t_corr_ps, eta * 1e3, lw=1)
        plt.xlabel("time (ps)")
        plt.ylabel(r"$\eta(t)$ (mPa·s)")
        plt.tight_layout()
        plt.savefig(png.replace(".png", "_eta.png"), dpi=200)
        print(f"wrote {png.replace('.png','_eta.png')}")


def rebuild_universe_with_residues(u_raw, sugar_atoms: int, water_pair_cutoff=1.30):
    """
    Build a fresh Universe with one sugar residue (SUG) and one residue per water (HOH),
    keeping the whole trajectory in memory (MemoryReader).
    """
    import MDAnalysis as mda
    from MDAnalysis.coordinates.memory import MemoryReader

    n = u_raw.atoms.n_atoms
    sN = min(sugar_atoms, n)
    sugar = u_raw.atoms[:sN]

    # Use robust pairing for waters
    OW, HW = ordered_water_OH(u_raw, sugar_atoms=sugar_atoms, cutoff=water_pair_cutoff)

    # Build per-water 3-atom groups in OHH order
    waters = []
    for i in range(OW.n_atoms):
        o_index = OW.indices[i]
        h_pair = HW.indices[2*i:2*i+2]
        waters.append(u_raw.atoms[[o_index, h_pair[0], h_pair[1]]])

    # Merge into new topology: [SUG] + [HOH, HOH, ...]
    u_new = mda.Merge(sugar, *waters)

    # Add names/resids
    u_new.add_TopologyAttr('resnames', ['SUG'] + ['HOH']*len(waters))
    # residues are created by Merge in the given order; set atom names for clarity
    names = []
    names += [at.type for at in sugar]  # keep original for sugar
    for w in waters:
        # enforce O,H,H
        w_names = ['O', 'H', 'H']
        names += w_names
    u_new.add_TopologyAttr('names', names)

    # Carry over trajectory in-memory (positions + box + dt)
    coords = []
    dims = []
    for ts in u_raw.trajectory:
        coords.append(u_raw.atoms.positions.copy())
        dims.append(ts.dimensions.copy())
    coords = np.asarray(coords)   # shape: (n_frames, n_atoms, 3)
    dims = np.asarray(dims)       # shape: (n_frames, 6)

    # IMPORTANT: pass the numpy array + format=MemoryReader (not a MemoryReader object)
    from MDAnalysis.coordinates.memory import MemoryReader
    u_new.load_new(coords, format=MemoryReader, order='fac',
                   dt=u_raw.trajectory.dt, dimensions=dims)
    return u_new


def do_coord(traj_path: Path,
             sugar_atoms: int,
             rHO: float, rOH: float,
             stride: int,
             csv: str|None, png: str|None,
             force_xyz: bool):
    frame_dt_ps, _, _ = frame_dt_ps_from_meta(traj_path, None, None)
    u0 = build_universe(traj_path, frame_dt_ps, force_xyz=force_xyz, add_nojump=False)
    u = rebuild_universe_with_residues(u0, sugar_atoms)

    SUG_H = u.select_atoms("resname SUG and element H")
    SUG_O = u.select_atoms("resname SUG and element O")
    WAT_O = u.select_atoms("resname HOH and element O")
    WAT_H = u.select_atoms("resname HOH and element H")

    try:
        import solvation_analysis as sa

        # Fix: Use correct class names
        sol_HO = sa.solute.Solute.from_atoms(SUG_H, solvents={'waterO': WAT_O})
        cn_HO = sa.coordination.Coordination.from_solute(sol_HO, cutoffs={'waterO': rHO})
        cn_HO.run(step=stride)

        sol_OH = sa.solute.Solute.from_atoms(SUG_O, solvents={'waterH': WAT_H})
        cn_OH = sa.coordination.Coordination.from_solute(sol_OH, cutoffs={'waterH': rOH})
        cn_OH.run(step=stride)

        def mean_and_sum_over_frames(cnobj, key):
            arr = None
            if hasattr(cnobj, 'results') and isinstance(cnobj.results, dict):
                arr = cnobj.results.get('coordination_numbers', {}).get(key, None)
            if arr is None:
                arr = getattr(cnobj, 'coordination_numbers', {}).get(key, None)
            if arr is None:
                return np.array([]), np.array([])
            arr = np.asarray(arr)
            # shape (n_frames, n_solute_atoms)
            mean_per_frame = np.mean(arr, axis=1)  # average CN per atom per frame
            sum_per_frame = np.sum(arr, axis=1)    # total CN for molecule per frame
            return mean_per_frame, sum_per_frame

        series_HO_mean, series_HO_sum = mean_and_sum_over_frames(cn_HO, 'waterO')
        series_OH_mean, series_OH_sum = mean_and_sum_over_frames(cn_OH, 'waterH')
        # Total CN per frame (sum over all solute sites at that channel)
        arr_HO_full = cn_HO.results.get('coordination_numbers', {}).get('waterO',
                           getattr(cn_HO, 'coordination_numbers', {}).get('waterO'))
        arr_OH_full = cn_OH.results.get('coordination_numbers', {}).get('waterH',
                           getattr(cn_OH, 'coordination_numbers', {}).get('waterH'))
        sum_HO = np.sum(np.asarray(arr_HO_full), axis=1) if arr_HO_full is not None else np.array([])
        sum_OH = np.sum(np.asarray(arr_OH_full), axis=1) if arr_OH_full is not None else np.array([])

    except Exception:
        # Fallback: per-frame neighbor counts
        from MDAnalysis.lib.distances import capped_distance
        def mean_and_sum_cn(A, B, rcut):
            mean_vals = []
            sum_vals = []
            for ts in u.trajectory[::stride]:
                pairs = capped_distance(A.positions, B.positions, max_cutoff=rcut, box=ts.dimensions,
                                        return_distances=False)
                cnt = np.zeros(A.n_atoms, dtype=int)
                if len(pairs) > 0:
                    ai = pairs[:,0]; np.add.at(cnt, ai, 1)
                mean_vals.append(np.mean(cnt))
                sum_vals.append(np.sum(cnt))
            return np.array(mean_vals), np.array(sum_vals)
        
        series_HO_mean, series_HO_sum = mean_and_sum_cn(SUG_H, WAT_O, rHO)
        series_OH_mean, series_OH_sum = mean_and_sum_cn(SUG_O, WAT_H, rOH)

    # Print both average and sum statistics
    print(f"CN (sugar H within {rHO:.2f} Å of water O):")
    print(f"  Average per H atom: {series_HO_mean.mean():.3f} ± {series_HO_mean.std():.3f}")
    print(f"  Total for molecule: {series_HO_sum.mean():.3f} ± {series_HO_sum.std():.3f}")
#    print(f"  Total per frame (sum over all sugar H sites): {sum_HO.mean():.3f} ± {sum_HO.std():.3f}")

    print(f"CN (sugar O within {rOH:.2f} Å of water H):")
    print(f"  Average per O atom: {series_OH_mean.mean():.3f} ± {series_OH_mean.std():.3f}")
    print(f"  Total for molecule: {series_OH_sum.mean():.3f} ± {series_OH_sum.std():.3f}")
#    print(f"  Total per frame (sum over all sugar O sites): {sum_OH.mean():.3f} ± {sum_OH.std():.3f}")

    print(f"  Total per frame (sum over all sugar H sites): {series_HO_sum.mean():.3f} ± {series_HO_sum.std():.3f}")
    print(f"  Total per frame (sum over all sugar O sites): {series_OH_sum.mean():.3f} ± {series_OH_sum.std():.3f}")
    
    if csv:
        times = np.arange(series_HO_mean.size) * (u.trajectory.dt * stride)
        np.savetxt(csv,
                np.c_[times, series_HO_mean, series_HO_sum, series_OH_mean, series_OH_sum],
                   delimiter=",",
                   header="time_ps,CN_HO_mean,CN_HO_sum,CN_OH_mean,CN_OH_sum")
        print(f"wrote {csv}")

        
    if png:
        import matplotlib.pyplot as plt
        times = np.arange(series_HO_mean.size) * (u.trajectory.dt * stride)
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 10))
        
        # Average coordination numbers
        ax1.plot(times, series_HO_mean, label=f"CN H(sugar)···O(water) r={rHO:.2f} Å")
        ax1.plot(times, series_OH_mean, label=f"CN O(sugar)···H(water) r={rOH:.2f} Å")
        ax1.set_xlabel("time (ps)")
        ax1.set_ylabel("Average coordination number per atom")
        ax1.legend()
        ax1.set_title("Average Coordination Numbers")
        
        # Total coordination numbers
        ax2.plot(times, series_HO_sum, label=f"Total CN H(sugar)···O(water) r={rHO:.2f} Å")
        ax2.plot(times, series_OH_sum, label=f"Total CN O(sugar)···H(water) r={rOH:.2f} Å")
        ax2.set_xlabel("time (ps)")
        ax2.set_ylabel("Total coordination number for molecule")
        ax2.legend()
        ax2.set_title("Total Coordination Numbers")
        
        plt.tight_layout()
        plt.savefig(png, dpi=200)
        print(f"wrote {png}")


def dims_from_extxyz(traj_path: Path) -> np.ndarray:
    """
    Return an array of shape (n_frames, 6) with [a,b,c,alpha,beta,gamma] for each frame,
    parsed from Lattice="a11 a12 a13 a21 a22 a23 a31 a32 a33" in the XYZ comment line.
    Angles are degrees. Works for orthorhombic and triclinic cells.
    """
    dims = []
    with open(traj_path, "r", errors="ignore") as fh:
        while True:
            head = fh.readline()
            if not head:
                break
            try:
                nat = int(head.strip())
            except Exception:
                break
            comment = fh.readline() or ""
            m = re.search(r'Lattice="([^"]+)"', comment)
            if m:
                nums = list(map(float, m.group(1).split()))
                if len(nums) >= 9:
                    a_vec = np.array(nums[0:3])
                    b_vec = np.array(nums[3:6])
                    c_vec = np.array(nums[6:9])
                    a = np.linalg.norm(a_vec); b = np.linalg.norm(b_vec); c = np.linalg.norm(c_vec)
                    # angles between vectors
                    def ang(u, v):
                        cos = np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-30)
                        cos = np.clip(cos, -1.0, 1.0)
                        return float(np.degrees(np.arccos(cos)))
                    alpha = ang(b_vec, c_vec)   # angle at a
                    beta  = ang(a_vec, c_vec)  # angle at b
                    gamma = ang(a_vec, b_vec)  # angle at c
                    dims.append([a, b, c, alpha, beta, gamma])
            # skip coordinates
            for _ in range(nat):
                fh.readline()
    if not dims:
        raise RuntimeError("Could not find any Lattice= fields in the extxyz; cannot set PBC.")
    return np.asarray(dims, dtype=float)


# ---------- meta helpers ----------
def load_meta(traj_path: Path):
    meta = traj_path.with_name('run.meta.json')
    if meta.exists():
        try:
            return json.loads(meta.read_text())
        except Exception:
            pass
    return {}

def frame_dt_ps_from_meta(traj_path: Path, dt_fs_cli: float|None, write_interval_cli: int|None) -> tuple[float,float,int]:
    """
    Returns (frame_dt_ps, base_dt_fs, write_interval).
    """
    meta = load_meta(traj_path)
    dt_fs = float(dt_fs_cli if dt_fs_cli is not None else meta.get('dt_fs', 1.0))
    wi    = int(write_interval_cli if write_interval_cli is not None else meta.get('write_interval', 1))
    return (dt_fs * wi * 1e-3, dt_fs, wi)

# add at top with other imports
from MDAnalysis.transformations import nojump
from MDAnalysis.transformations.boxdimensions import set_dimensions

def build_universe(traj_path: Path, frame_dt_ps: float, force_xyz: bool = False, add_nojump: bool = False):
    import MDAnalysis as mda
    from MDAnalysis.transformations.boxdimensions import set_dimensions
    from MDAnalysis.transformations import nojump

    transforms = []

    if not force_xyz:
        try:
            import MDAnalysis.coordinates.chemfiles  # enables CHEMFILES reader if installed
            u = mda.Universe(traj_path.as_posix(), format="CHEMFILES", dt=frame_dt_ps)
            if add_nojump:
                transforms.append(nojump.NoJump(u.atoms))
            if transforms:
                u.trajectory.add_transformations(*transforms)
            return u
        except Exception as e:
            print(f"[warn] CHEMFILES reader unavailable ({e}); falling back to XYZ + set_dimensions")

    # Fallback: plain XYZ + patch PBC from Lattice= per frame
    u = mda.Universe(traj_path.as_posix(), format="XYZ", dt=frame_dt_ps)
    dims = dims_from_extxyz(traj_path)  # (n_frames, 6) → [a,b,c,α,β,γ]
    transforms.append(set_dimensions(dims))
    if add_nojump:
        transforms.append(nojump.NoJump(u.atoms))
    u.trajectory.add_transformations(*transforms)
    return u


def make_groups(u: mda.Universe, sugar_atoms: int):
    """
    Build AtomGroups:
      sugar O within first N atoms; water O,H in the rest.
    """
    n = u.atoms.n_atoms
    sN = min(sugar_atoms, n)
    sugar_sel = f"index 0:{sN}"      # 0-based, half-open
    water_sel = f"index {sN}:{n}"

    O_sugar = u.select_atoms(f"element O and {sugar_sel}")
    O_wat   = u.select_atoms(f"element O and {water_sel}")
    H_wat   = u.select_atoms(f"element H and {water_sel}")
    if O_wat.n_atoms == 0 or H_wat.n_atoms == 0:
        raise RuntimeError("Could not identify water O/H atoms from element labels; check input.")
    return O_sugar, O_wat, H_wat

# ---------- density ----------
def do_density(u: mda.Universe, stride: int, csv: str|None, png: str|None):
    # masses might be missing in XYZ; guess from element names
    masses = u.atoms.masses.copy()
    if np.any(np.isnan(masses)) or np.any(masses == 0.0):
        masses = guess_masses(u.atoms.types)
    mass_g = masses.sum() * AMU_TO_G

    times, rhos = [], []
    for ts in u.trajectory[::stride]:
        vol_cm3 = (u.trajectory.ts.volume) * A3_TO_CM3  # Å^3 → cm^3
        rho = mass_g / vol_cm3
        times.append(u.trajectory.time)  # MDAnalysis .time is in ps
        rhos.append(rho)

    times = np.asarray(times); rhos = np.asarray(rhos)
    print(f"Frames: {len(times)}, frame_dt ≈ {np.diff(times).mean():.3f} ps")
    print(f"Mean density = {rhos.mean():.4f} ± {rhos.std():.4f} g/cm^3")

    if csv:
        np.savetxt(csv, np.c_[times, rhos], header="time_ps,density_g_per_cm3", delimiter=",")
        print(f"wrote {csv}")
    if png:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(times, rhos, lw=1)
        plt.xlabel("time (ps)"); plt.ylabel("density (g/cm³)"); plt.tight_layout()
        plt.savefig(png, dpi=200)
        print(f"wrote {png}")

# ---------- MSD (FFT-accelerated) ----------
def do_msd(u: mda.Universe, sugar_atoms: int, stride: int,
           selection: str, fit_window: tuple[float,float],
           csv: str|None, png: str|None):
    """
    selection: "water-o" (default) or "all" (if you truly want all water atoms).
    We already applied NoJump in build_universe(add_nojump=True).
    """
    # Build selection (first `sugar_atoms` belong to sugar; rest is water)
    n = u.atoms.n_atoms
    sN = min(sugar_atoms, n)
    if selection == "water-o":
        sel = f"element O and index {sN}:{n}"
    else:
        sel = f"index {sN}:{n}"

    E = msd.EinsteinMSD(u, select=sel, msd_type='xyz', fft=True)
    E.run(step=stride)  # sub-sample frames by `stride`

    # Averaged MSD (Å^2) and corresponding time axis (ps)
    msd_A2 = E.results.timeseries            # <-- correct results field
    eff_dt_ps = u.trajectory.dt * stride     # time per point after sub-sampling
    t_ps = np.arange(msd_A2.size) * eff_dt_ps

    # Linear fit in the user window
    t0, t1 = fit_window
    mask = (t_ps >= t0) & (t_ps <= t1)
    if mask.sum() < 2:
        print(f"Not enough points to fit in [{t0},{t1}] ps; available up to {t_ps[-1]:.1f} ps.")
        slope = intercept = np.nan
        D_cm2_s = np.nan
    else:
        A = np.c_[t_ps[mask], np.ones(mask.sum())]
        slope, intercept = np.linalg.lstsq(A, msd_A2[mask], rcond=None)[0]
        D_A2ps = slope / 6.0
        D_cm2_s = D_A2ps * 1e-4
        print(f"Fit [{t0},{t1}] ps: slope={slope:.3f} Å^2/ps → D={D_A2ps:.3f} Å^2/ps = {D_cm2_s:.3e} cm^2/s")

    if csv:
        np.savetxt(csv, np.c_[t_ps, msd_A2], header="time_ps,msd_A2", delimiter=",")
        print(f"wrote {csv}")
    if png:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(t_ps, msd_A2, label="MSD")
        if not np.isnan(slope):
            plt.plot(t_ps[mask], slope*t_ps[mask] + intercept, '--', label="fit")
        plt.xlabel("time (ps)"); plt.ylabel("MSD (Å$^2$)")
        plt.legend(); plt.tight_layout(); plt.savefig(png, dpi=200)
        print(f"wrote {png}")


# ---------- RDF (fast InterRDF) ----------

def ordered_water_OH(u, sugar_atoms: int, cutoff=1.30, max_cutoff=1.80):
    """
    Return (O_ordered, H_ordered) AtomGroups such that for molecule i,
    O_ordered[i] is that water's O and H_ordered[2*i:2*i+2] are its two H.
    Tries fast 'contiguous OHH blocks' first; otherwise does robust matching.
    """
    n = u.atoms.n_atoms
    sN = min(sugar_atoms, n)
    tail = u.atoms[sN:n]

    O = tail.select_atoms("element O")
    H = tail.select_atoms("element H")
    if O.n_atoms == 0 or H.n_atoms == 0:
        raise RuntimeError("No water O/H found in tail region.")

    # Fast path: contiguous blocks of 3 atoms with composition OHH
    if tail.n_atoms % 3 == 0:
        ok = True
        O_idx, H_idx = [], []
        for k in range(0, tail.n_atoms, 3):
            block = tail[k:k+3]
            elems = block.types.tolist()
            if elems.count('O') == 1 and elems.count('H') == 2:
                oi = block.select_atoms("element O").indices[0]
                hi = block.select_atoms("element H").indices
                O_idx.append(oi); H_idx.extend(hi.tolist())
            else:
                ok = False; break
        if ok:
            return (u.atoms[np.array(O_idx)], u.atoms[np.array(H_idx)])

    # Robust matching (one frame geometry, allow widening)
    ts = u.trajectory.ts
    D = distance_array(O.positions, H.positions, box=ts.dimensions)  # shape: (nO, nH)

    # Each H chooses its nearest O under a working cutoff; collect per-O groups
    for thr in (cutoff, 1.50, max_cutoff):
        nearest_O_for_H = np.argmin(D, axis=0)
        min_d_for_H = D[nearest_O_for_H, np.arange(D.shape[1])]
        assigned = {i: [] for i in range(O.n_atoms)}
        for h_idx, (o_idx, d) in enumerate(zip(nearest_O_for_H, min_d_for_H)):
            if d <= thr:
                assigned[o_idx].append(h_idx)

        # Keep the two closest H for any O that got >2; retry if some O got <2
        O_idx, H_idx = [], []
        fail = False
        for oi, his in assigned.items():
            if len(his) < 2:
                fail = True
                break
            # keep two closest by distance
            his_sorted = sorted(his, key=lambda hj: D[oi, hj])[:2]
            O_idx.append(O.indices[oi])
            H_idx.extend(H.indices[his_sorted].tolist())
        if not fail:
            return (u.atoms[np.array(O_idx)], u.atoms[np.array(H_idx)])

    raise RuntimeError("Failed to assign two H to each water O even after widening cutoffs.")


def do_rdf(u, sugar_atoms, rmax, dr, stride, csv, png):
    O_sugar = u.select_atoms(f"element O and index 0:{min(sugar_atoms, u.atoms.n_atoms)}")
    O_wat   = u.select_atoms(f"element O and index {min(sugar_atoms, u.atoms.n_atoms)}:{u.atoms.n_atoms}")
    # Build molecule-ordered O/H for waters
    OW_ord, HW_ord = ordered_water_OH(u, sugar_atoms)

    nbins = max(1, int(round(rmax / dr)))

    # Exclude self-pairs for O–O (block of 1 per water)
    g_OO = rdf.InterRDF(O_wat, O_wat, nbins=nbins, range=(0.0, rmax),
                        exclusion_block=(1, 1))
    # Exclude intramolecular O–H (1 O per water, 2 H per water)
    g_OH = rdf.InterRDF(OW_ord, HW_ord, nbins=nbins, range=(0.0, rmax),
                        exclusion_block=(1, 2))
    # Sugar O – water O: no intramolecular issue across groups
    g_SW = rdf.InterRDF(O_sugar, O_wat, nbins=nbins, range=(0.0, rmax))

    # run all
    for obj in (g_OO, g_OH, g_SW):
        obj.run(step=stride)

    r = g_OO.results.bins
    if csv:
        np.savetxt(csv, np.c_[r, g_OO.results.rdf, g_OH.results.rdf, g_SW.results.rdf],
                   delimiter=",", header="r_A,g_OO,g_OH,g_sugarO_waterO")
        print(f"wrote {csv}")
    if png:
        import matplotlib.pyplot as plt
        plt.figure()
        plt.plot(r, g_OO.results.rdf, label="water O–O")
        plt.plot(r, g_OH.results.rdf, label="water O–H (intermolecular)")
        plt.plot(r, g_SW.results.rdf, label="sugar O – water O")
        plt.xlabel("r (Å)"); plt.ylabel("g(r)"); plt.legend(); plt.tight_layout()
        plt.savefig(png, dpi=200); print(f"wrote {png}")

    def peak_pos(y):
        i = int(np.argmax(y)); return r[i], y[i]
    print("peaks:")
    print(f"  g_OO: r≈{peak_pos(g_OO.results.rdf)[0]:.2f} Å, height≈{peak_pos(g_OO.results.rdf)[1]:.2f}")
    print(f"  g_OH: r≈{peak_pos(g_OH.results.rdf)[0]:.2f} Å, height≈{peak_pos(g_OH.results.rdf)[1]:.2f}")
    print(f"  g_sugarO–waterO: r≈{peak_pos(g_SW.results.rdf)[0]:.2f} Å, height≈{peak_pos(g_SW.results.rdf)[1]:.2f}")

#def do_rdf(u: mda.Universe, sugar_atoms: int, rmax: float, dr: float, stride: int,
#           csv: str|None, png: str|None):
#    O_sugar, O_wat, H_wat = make_groups(u, sugar_atoms)
#    nbins = max(1, int(round(rmax / dr)))
#
#    g_OO = rdf.InterRDF(O_wat, O_wat, nbins=nbins, range=(0.0, rmax))
#    g_OH = rdf.InterRDF(O_wat, H_wat, nbins=nbins, range=(0.0, rmax))
#    g_SW = rdf.InterRDF(O_sugar, O_wat, nbins=nbins, range=(0.0, rmax))
#    # Run all analyses
#    for obj in (g_OO, g_OH, g_SW):
#        obj.run(step=stride)  # uses PBC and vectorised distances internally
#
#    r = g_OO.results.bins
#    if csv:
#        out = np.c_[r, g_OO.results.rdf, g_OH.results.rdf, g_SW.results.rdf]
#        np.savetxt(csv, out, delimiter=",", header="r_A,g_OO,g_OH,g_sugarO_waterO")
#        print(f"wrote {csv}")
#    if png:
#        import matplotlib.pyplot as plt
#        plt.figure()
#        plt.plot(r, g_OO.results.rdf, label="water O–O")
#        plt.plot(r, g_OH.results.rdf, label="water O–H")
#        plt.plot(r, g_SW.results.rdf, label="sugar O – water O")
#        plt.xlabel("r (Å)"); plt.ylabel("g(r)"); plt.legend(); plt.tight_layout()
#        plt.savefig(png, dpi=200); print(f"wrote {png}")
#
#    def peak_pos(y):
#        i = int(np.argmax(y))
#        return r[i], y[i]
#    print("peaks:")
#    print(f"  g_OO: r≈{peak_pos(g_OO.results.rdf)[0]:.2f} Å, height≈{peak_pos(g_OO.results.rdf)[1]:.2f}")
#    print(f"  g_OH: r≈{peak_pos(g_OH.results.rdf)[0]:.2f} Å, height≈{peak_pos(g_OH.results.rdf)[1]:.2f}")
#    print(f"  g_sugarO–waterO: r≈{peak_pos(g_SW.results.rdf)[0]:.2f} Å, height≈{peak_pos(g_SW.results.rdf)[1]:.2f}")

# ---------- HBonds (parallel-capable) ----------
def do_hbonds(u: mda.Universe, sugar_atoms: int, stride: int,
              rOO_cut: float, angle_cut: float,
              include_sugar: bool, csv: str|None, nproc: int|None):
    O_sugar, O_wat, H_wat = make_groups(u, sugar_atoms)

    hb_ww = hydrogenbonds.HydrogenBondAnalysis(
        universe=u,
        donors_sel=O_wat.select_atoms("all").string,      # donors O
        hydrogens_sel=H_wat.select_atoms("all").string,   # hydrogens
        acceptors_sel=O_wat.select_atoms("all").string,   # acceptors O
        distance=rOO_cut, angle=angle_cut,                  # geometry
        update_selections=False
    )
    hb_ww.run(step=stride, nproc=nproc)  # can be parallelised (MDAnalysis 2.8+)

    ww_counts = hb_ww.count_by_time()  # per-frame counts
    print(f"water–water HBonds: mean={ww_counts.mean():.2f} ± {ww_counts.std():.2f} per frame")

    if include_sugar and O_sugar.n_atoms > 0:
        hb_ws = hydrogenbonds.HydrogenBondAnalysis(
            universe=u,
            donors_sel=O_wat.select_atoms("all").string,
            hydrogens_sel=H_wat.select_atoms("all").string,
            acceptors_sel=O_sugar.select_atoms("all").string,
            distance=rOO_cut, angle=angle_cut,
            update_selections=False
        )
        hb_ws.run(step=stride, nproc=nproc)
        ws_counts = hb_ws.count_by_time()
        print(f"water→sugar HBonds: mean={ws_counts.mean():.2f} ± {ws_counts.std():.2f} per frame")
    else:
        ws_counts = None

    if csv:
        if ws_counts is None:
            np.savetxt(csv, ww_counts.reshape(-1,1), delimiter=",", header="HB_ww")
        else:
            np.savetxt(csv, np.c_[ww_counts, ws_counts], delimiter=",", header="HB_ww,HB_wSugar")
        print(f"wrote {csv}")

def _sa_make_solute_with_radii(solute_atoms, solvents_dict, radii_dict, universe=None):
    """
    Construct a solvation_analysis Solute with radii assigned, robust to API changes.
    Tries passing radii in from_atoms; falls back to setting common attribute names.
    """
    # Try the most explicit signature first
    try:
        return sa_solute.Solute.from_atoms(
            solute_atoms=solute_atoms,
            solvents=solvents_dict,
            universe=universe,
            radii={k: float(v) for k, v in radii_dict.items()},
        )
    except TypeError:
        pass
    # Try without universe
    try:
        return sa_solute.Solute.from_atoms(
            solute_atoms=solute_atoms,
            solvents=solvents_dict,
            radii={k: float(v) for k, v in radii_dict.items()},
        )
    except TypeError:
        pass

    # Oldest signature: set radii after construction
    sol = sa_solute.Solute.from_atoms(solute_atoms, solvents_dict)
    applied = False
    for attr in ('radii', 'solvent_radii', 'solvation_radii', 'shell_radii'):
        if hasattr(sol, attr):
            setattr(sol, attr, {k: float(v) for k, v in radii_dict.items()})
            applied = True
            break
    if not applied and hasattr(sol, 'params') and isinstance(sol.params, dict):
        sol.params['radii'] = {k: float(v) for k, v in radii_dict.items()}
        applied = True
    if not applied and hasattr(sol, 'set_radii'):
        try:
            sol.set_radii({k: float(v) for k, v in radii_dict.items()})
            applied = True
        except Exception:
            pass
    return sol


def do_residence(traj_path: Path,
                 sugar_atoms: int,
                 rHO: float, rOH: float, rOO: float | None,
                 method: str,   # 'continuous' or 'intermittent'
                 stride: int,
                 csv: str | None, png: str | None,
                 force_xyz: bool):
    """
    Robust mean-residence-time analysis:
    - Tries solvation_analysis (SA) with multiple radii-injection strategies
    - Falls back to a boolean contact tracker (supports intermittent via gap bridging)
    - Ensures output arrays are 1D so CSV/hist always work (avoids 'len() of unsized object')
    """

    frame_dt_ps, _, _ = frame_dt_ps_from_meta(traj_path, None, None)
    u0 = build_universe(traj_path, frame_dt_ps, force_xyz=force_xyz, add_nojump=False)
    u = rebuild_universe_with_residues(u0, sugar_atoms)

    SUG_H = u.select_atoms("resname SUG and element H")
    SUG_O = u.select_atoms("resname SUG and element O")
    WAT_O = u.select_atoms("resname HOH and element O")
    WAT_H = u.select_atoms("resname HOH and element H")

    # --------------------- helpers ---------------------
    from MDAnalysis.lib.distances import capped_distance
    import importlib

    def as_1d(x):
        y = np.asarray(x, dtype=float)
        if y.ndim == 0:
            y = y.reshape(1)
        return y.ravel()

    def pad_to(x, n):
        y = np.full((n,), np.nan, float)
        m = min(n, x.size)
        if m > 0:
            y[:m] = x[:m]
        return y

    def residence_fallback(A, B, rcut, mode: str, step: int, self_exclude: bool = False):
        """
        Compute residence times for A–B contacts using per-pair boolean series.
        mode: 'continuous' (gap=0) or 'intermittent' (gap=1).
        Returns 1D array of lifetimes in ps.
        """
        gap_frames = 1 if mode.lower() == 'intermittent' else 0
        dt_ps = u.trajectory.dt * step

        # Build per-pair ON frame indices
        on_times = {}  # (ai, bi) -> list of frame indices
        t = -1
        for ts in u.trajectory[::step]:
            t += 1
            pairs = capped_distance(A.positions, B.positions, max_cutoff=rcut,
                                    box=ts.dimensions, return_distances=False)
            if len(pairs) > 0:
                if self_exclude:
                    mask = pairs[:, 0] != pairs[:, 1]
                    pairs = pairs[mask]
                for ai, bi in pairs:
                    on_times.setdefault((int(ai), int(bi)), []).append(t)

        lifetimes = []
        for times in on_times.values():
            times = np.asarray(times, dtype=int)
            if times.size == 0:
                continue
            start = prev = times[0]
            for ti in times[1:]:
                # allow short gaps (<= gap_frames) to be bridged
                if ti - prev <= (gap_frames + 1):
                    prev = ti
                else:
                    lifetimes.append((prev - start + 1) * dt_ps)
                    start = prev = ti
            lifetimes.append((prev - start + 1) * dt_ps)
        return np.asarray(lifetimes, dtype=float)

    def try_solvation_analysis() -> dict:
        """
        Attempt SA-based residence extraction. Returns dict with arrays or raises.
        Keys: 'HO', 'OH', optionally 'OO'.
        Handles wide API differences for radii registration and data access.
        """
        if not HAVE_SA:
            raise RuntimeError("solvation_analysis not available")

        def set_global_sa_radii(label_to_value: dict[str, float]) -> None:
            # Try to find a global radii dict in several SA submodules
            dict_names = ("radii", "RADII", "DEFAULT_RADII", "default_radii",
                          "solvent_radii", "SHELL_RADII")
            module_names = [
                "solvation_analysis",
                "solvation_analysis.rdf_parser",
                "solvation_analysis.solute",
                "solvation_analysis.residence",
                "solvation_analysis.coordination",
            ]
            for mname in module_names:
                try:
                    mod = importlib.import_module(mname)
                except Exception:
                    continue
                for dname in dict_names:
                    d = getattr(mod, dname, None)
                    if isinstance(d, dict):
                        for k, v in label_to_value.items():
                            d[k] = float(v)

        def make_solute_with_radii(solute_atoms, solvents_dict, radii_dict):
            # 1) try passing radii in constructor
            try:
                return sa_solute.Solute.from_atoms(
                    solute_atoms=solute_atoms,
                    solvents=solvents_dict,
                    radii={k: float(v) for k, v in radii_dict.items()},
                )
            except TypeError:
                pass
            # 2) try positional signature with radii kw
            try:
                return sa_solute.Solute.from_atoms(
                    solute_atoms, solvents_dict,
                    radii={k: float(v) for k, v in radii_dict.items()},
                )
            except Exception:
                # 3) construct and attach radii attribute
                sol = sa_solute.Solute.from_atoms(solute_atoms, solvents_dict)
                attached = False
                for attr in ("radii", "solvent_radii", "solvation_radii", "shell_radii"):
                    if hasattr(sol, attr):
                        setattr(sol, attr, {k: float(v) for k, v in radii_dict.items()})
                        attached = True
                        break
                if not attached and hasattr(sol, "params") and isinstance(sol.params, dict):
                    sol.params["radii"] = {k: float(v) for k, v in radii_dict.items()}
                return sol

        # sugar H – water O
        set_global_sa_radii({'waterO': rHO})
        sol_HO = make_solute_with_radii(SUG_H, {'waterO': WAT_O}, {'waterO': rHO})
        sol_HO.run(step=stride)  # many SA versions require running Solute first
        res_HO = SAResidence.from_solute(sol_HO)  # older SA: Residence has no run()

        # sugar O – water H
        set_global_sa_radii({'waterH': rOH})
        sol_OH = make_solute_with_radii(SUG_O, {'waterH': WAT_H}, {'waterH': rOH})
        sol_OH.run(step=stride)
        res_OH = SAResidence.from_solute(sol_OH)

        # optional water O – water O
        if rOO is not None and rOO > 0:
            set_global_sa_radii({'waterO': rOO})
            sol_OO = make_solute_with_radii(WAT_O, {'waterO': WAT_O}, {'waterO': rOO})
            sol_OO.run(step=stride)
            res_OO = SAResidence.from_solute(sol_OO)
        else:
            res_OO = None

        # Extract arrays robustly
        def get_array(res_obj, key):
            if res_obj is None:
                return np.array([])
            arr = None
            if hasattr(res_obj, 'residence_times') and isinstance(res_obj.residence_times, dict):
                arr = res_obj.residence_times.get(key, None)
            if arr is None and hasattr(res_obj, 'residence_times_cutoff') and isinstance(res_obj.residence_times_cutoff, dict):
                arr = res_obj.residence_times_cutoff.get(key, None)
            if arr is None and hasattr(res_obj, 'results') and isinstance(res_obj.results, dict):
                rt = res_obj.results.get('residence_times', None)
                if isinstance(rt, dict):
                    arr = rt.get(key, None)
            # Some SA versions may return a scalar mean; coerce to 1D
            return as_1d([] if arr is None else arr)

        return {
            'HO': get_array(res_HO, 'waterO'),
            'OH': get_array(res_OH, 'waterH'),
            'OO': (get_array(res_OO, 'waterO') if res_OO is not None else np.array([])),
        }

    # --------------------- main logic: SA preferred; fallback otherwise ---------------------
    dist_HO = dist_OH = dist_OO = None
    used_sa = False
    if HAVE_SA:
        try:
            d = try_solvation_analysis()
            dist_HO, dist_OH, dist_OO = d['HO'], d['OH'], d['OO']
            used_sa = True
        except Exception as e:
            print(f"[warn] solvation_analysis path failed ({e}); using fallback calculator.")

    # If SA returned scalars or empty (size <= 1), compute fallback for CSV/hist usefulness
    if not used_sa or dist_HO.size <= 1:
        dist_HO = residence_fallback(SUG_H, WAT_O, rHO, method, stride)
    if not used_sa or dist_OH.size <= 1:
        dist_OH = residence_fallback(SUG_O, WAT_H, rOH, method, stride)
    if rOO is not None and rOO > 0:
        if (dist_OO is None) or (not used_sa) or (dist_OO.size <= 1):
            # self_exclude avoids zero-distance self-pairs when A==B
            dist_OO = residence_fallback(WAT_O, WAT_O, rOO, method, stride, self_exclude=True)
    else:
        dist_OO = np.array([])

    # Ensure 1D arrays (prevents "len() of unsized object")
    dist_HO = as_1d(dist_HO)
    dist_OH = as_1d(dist_OH)
    dist_OO = as_1d(dist_OO)

    # --------------------- reporting and outputs ---------------------
    def stats(arr):
        arr = np.asarray(arr, float)
        if arr.size == 0:
            return np.nan, np.nan, 0
        mu = float(np.nanmean(arr))
        se = float(np.nanstd(arr) / np.sqrt(max(1, arr.size)))
        return mu, se, arr.size

    mu_HO, se_HO, n_HO = stats(dist_HO)
    mu_OH, se_OH, n_OH = stats(dist_OH)
    print(f"Mean residence (sugar H···water O, r={rHO:.2f} Å): {mu_HO:.2f} ± {se_HO:.2f} ps (N={n_HO})")
    print(f"Mean residence (sugar O···water H, r={rOH:.2f} Å): {mu_OH:.2f} ± {se_OH:.2f} ps (N={n_OH})")
    if rOO:
        mu_OO, se_OO, n_OO = stats(dist_OO)
        print(f"Mean residence (water O···water O, r={rOO:.2f} Å): {mu_OO:.2f} ± {se_OO:.2f} ps (N={n_OO})")

    if csv:
        if rOO:
            maxlen = max(dist_HO.size, dist_OH.size, dist_OO.size)
            np.savetxt(csv,
                       np.c_[pad_to(dist_HO, maxlen),
                             pad_to(dist_OH, maxlen),
                             pad_to(dist_OO, maxlen)],
                       delimiter=",",
                       header="residence_ps_HO,residence_ps_OH,residence_ps_OO")
        else:
            maxlen = max(dist_HO.size, dist_OH.size)
            np.savetxt(csv,
                       np.c_[pad_to(dist_HO, maxlen),
                             pad_to(dist_OH, maxlen)],
                       delimiter=",",
                       header="residence_ps_HO,residence_ps_OH")
        print(f"wrote {csv}")

    if png:
        import matplotlib.pyplot as plt
        plt.figure()
        if dist_HO.size:
            plt.hist(dist_HO, bins=50, histtype='step', label=f"HO r={rHO:.2f} Å")
        if dist_OH.size:
            plt.hist(dist_OH, bins=50, histtype='step', label=f"OH r={rOH:.2f} Å")
        if rOO and dist_OO.size:
            plt.hist(dist_OO, bins=50, histtype='step', label=f"OO r={rOO:.2f} Å")
        plt.xlabel("residence time (ps)")
        plt.ylabel("count")
        plt.legend()
        plt.tight_layout()
        plt.savefig(png, dpi=200)
        print(f"wrote {png}")

def do_network(traj_path: Path,
               sugar_atoms: int,
               rOO: float,
               angle_deg: float,
               stride: int,
               include_sugar: bool,
               csv: str | None,
               gexf_prefix: str | None,
               compute_apl: bool,
               force_xyz: bool):
    """
    Hydrogen-bond network analysis for water:
    - Builds water–water HBond network (nodes = waters, edges = HBonds).
    - Optionally includes sugar O atoms as acceptor nodes and water–sugar edges.
    - Computes network metrics per frame and writes a time series CSV.
    - Optionally writes sample graphs as GEXF.

    HBond criterion:
      - O(water donor)···O(acceptor) <= rOO (Å)
      - ∠(O_donor–H_donor···O_acceptor) >= angle_deg (deg), allowing either H of the donor water.

    Assumptions:
      - Universe constructed with rebuild_universe_with_residues: one residue SUG (sugar) and HOH residues for waters.
      - ordered_water_OH(u, sugar_atoms) exists and returns OW_ord (nW O) and HW_ord (2*nW H) in per-water order.
      - Coordinates are Å; timestep stored in u.trajectory.dt (ps).

    Parameters
    ----------
    include_sugar : include sugar O atoms as acceptor nodes (edges water→sugar are added to the inclusive graph)
    gexf_prefix   : if provided, writes GEXF graphs for the first, mid, and last analyzed frames with this prefix.
    compute_apl   : compute average shortest path length on the water LCC (can be slow for large systems).
    """
    # --- Build universe with PBC ---
    frame_dt_ps, _, _ = frame_dt_ps_from_meta(traj_path, None, None)
    u0 = build_universe(traj_path, frame_dt_ps, force_xyz=force_xyz, add_nojump=False)
    u = rebuild_universe_with_residues(u0, sugar_atoms)

    # --- Groups in the rebuilt topology ---
    SUG_O = u.select_atoms("resname SUG and element O")
    OW_ord, HW_ord = ordered_water_OH(u, sugar_atoms)  # molecule-ordered: each water i has H at [2*i:2*i+2]
    nW = OW_ord.n_atoms
    nS = SUG_O.n_atoms

    if nW == 0:
        raise RuntimeError("No water O found; network analysis requires waters (resname HOH, element O).")

    # --- Acceptors set ---
    if include_sugar and nS > 0:
        acc_O = OW_ord + SUG_O
        n_acc_wat = nW  # first nW acceptors are waters
        has_sugar = True
    else:
        acc_O = OW_ord.copy()
        n_acc_wat = nW
        has_sugar = False

    # --- Helpers: triclinic minimum-image vectors and angle calculation ---
    def cell_matrix_from_dims(dim6):
        a, b, c, alpha, beta, gamma = map(float, dim6[:6])
        ar = np.radians(alpha); br = np.radians(beta); gr = np.radians(gamma)
        va = np.array([a, 0.0, 0.0])
        vb = np.array([b * np.cos(gr), b * np.sin(gr), 0.0])
        cx = c * np.cos(br)
        cy = c * (np.cos(ar) - np.cos(br) * np.cos(gr)) / (np.sin(gr) + 1e-16)
        cz_sq = c * c - cx * cx - cy * cy
        cz = np.sqrt(max(0.0, cz_sq))
        vc = np.array([cx, cy, cz])
        M = np.vstack([va, vb, vc])  # rows are the cell vectors
        return M

    def min_image_vec(v_cart, M, Minv):
        # v_cart: (..., 3), M: (3,3) with rows as vectors, Minv: inverse of M.T (for use with row-vector coords)
        # Convert to fractional: s = v_cart @ Minv.T, wrap to [-0.5, 0.5), back: v = s @ M
        s = v_cart @ Minv.T
        s -= np.round(s)
        return s @ M

    def hbond_ok(dO, Hs, aO, M, Minv, ang_deg):
        """
        Donor water O: dO (3,), its two hydrogens Hs (2,3), acceptor O: aO (3,).
        Returns True if either H forms an HB (angle >= ang_deg) using minimum image vectors.
        """
        # Vectors from H -> O_donor and H -> O_acceptor under PBC
        vHO = min_image_vec(dO[None, :] - Hs, M, Minv)   # (2,3)
        vHA = min_image_vec(aO[None, :] - Hs, M, Minv)   # (2,3)
        nHO = np.linalg.norm(vHO, axis=1) + 1e-16
        nHA = np.linalg.norm(vHA, axis=1) + 1e-16
        cang = np.sum(vHO * vHA, axis=1) / (nHO * nHA)
        cang = np.clip(cang, -1.0, 1.0)
        ang = np.degrees(np.arccos(cang))
        return np.any(ang >= ang_deg)

    # --- Try to import networkx for metrics; if unavailable, fall back to minimal metrics ---
    try:
        import networkx as nx
        HAVE_NX = True
    except Exception:
        HAVE_NX = False
        print("[warn] networkx not available; computing minimal metrics only (no clustering or path lengths).")

    # --- Iterate frames and build networks ---
    times_ps = []
    records = []

    # Pre-allocate arrays for speed
    # Positions will be read fresh each frame; store as numpy arrays
    for fi, ts in enumerate(u.trajectory[::stride]):
        times_ps.append(u.trajectory.time)  # MDAnalysis time is in ps

        # Build cell matrices for PBC operations
        M = cell_matrix_from_dims(ts.dimensions)
        # Using row-vector convention above, we want Minv such that s = v @ Minv.T, with v row vectors
        Minv = np.linalg.inv(M.T)

        Opos = OW_ord.positions.copy()                   # (nW,3)
        Hpos = HW_ord.positions.reshape(nW, 2, 3).copy() # (nW,2,3)
        Apos = acc_O.positions.copy()                    # (nW + nS, 3) or (nW,3)

        # Candidate O(water) -- O(acceptor) within rOO using fast PBC search
        from MDAnalysis.lib.distances import capped_distance
        pairs = capped_distance(Opos, Apos, max_cutoff=rOO, box=ts.dimensions, return_distances=False)
        # Build edge sets
        edges_ww = set()
        edges_ws = set()  # only if include_sugar

        # For each candidate pair, check angular criterion with either hydrogen of donor water
        for di, aj in pairs:
            di = int(di); aj = int(aj)
            # Skip self if acceptor is same water O (only possible when acceptors = waters)
            if aj < n_acc_wat and aj == di:
                continue

            dO = Opos[di]
            Hs = Hpos[di]           # (2,3)
            aO = Apos[aj]

            if hbond_ok(dO, Hs, aO, M, Minv, angle_deg):
                if aj < n_acc_wat:
                    i, j = (di, aj) if di < aj else (aj, di)
                    edges_ww.add((i, j))
                elif has_sugar:
                    sj = aj - n_acc_wat  # sugar O index [0..nS-1]
                    edges_ws.add((di, nW + sj))

        # --- Compute metrics ---
        n_edges_ww = len(edges_ww)
        n_edges_ws = len(edges_ws) if has_sugar else 0

        if HAVE_NX:
            # Water-only graph
            Gww = nx.Graph()
            Gww.add_nodes_from(range(nW))
            if n_edges_ww:
                Gww.add_edges_from(edges_ww)

            # Inclusive graph (if requested)
            if has_sugar:
                Gin = nx.Graph()
                Gin.add_nodes_from(range(nW + nS))
                if n_edges_ww:
                    Gin.add_edges_from(edges_ww)
                if n_edges_ws:
                    Gin.add_edges_from(edges_ws)
            else:
                Gin = None

            # Water-only metrics
            # Connected components
            if Gww.number_of_edges() > 0:
                comps = list(nx.connected_components(Gww))
                lcc_nodes = max(comps, key=len) if comps else set()
                lcc_size = len(lcc_nodes)
                n_comp = len(comps)
            else:
                lcc_size = 1 if nW > 0 else 0
                n_comp = nW if nW > 0 else 0

            lcc_frac = (lcc_size / nW) if nW > 0 else np.nan
            avg_deg = (2.0 * n_edges_ww / nW) if nW > 0 else np.nan
            try:
                clustering = nx.average_clustering(Gww) if Gww.number_of_nodes() > 0 else np.nan
            except Exception:
                clustering = np.nan

            if compute_apl and lcc_size > 1:
                try:
                    apl = nx.average_shortest_path_length(Gww.subgraph(lcc_nodes))
                except Exception:
                    apl = np.nan
            else:
                apl = np.nan

            # k-core size (k=3 is typical for water HB network robustness)
            try:
                k = 3
                core = nx.k_core(Gww, k=k)
                kcore_size = core.number_of_nodes()
            except Exception:
                kcore_size = np.nan

            # Inclusive metrics (optional)
            if Gin is not None:
                comps_in = list(nx.connected_components(Gin)) if Gin.number_of_edges() > 0 else []
                if comps_in:
                    lcc_in = max(comps_in, key=len)
                    lcc_in_size = len(lcc_in)
                    # how many water nodes are in inclusive LCC
                    lcc_in_water = sum(1 for n in lcc_in if n < nW)
                    lcc_in_water_frac = (lcc_in_water / nW) if nW > 0 else np.nan
                else:
                    lcc_in_size = 1 if Gin.number_of_nodes() > 0 else 0
                    lcc_in_water = 1 if nW > 0 else 0
                    lcc_in_water_frac = (lcc_in_water / nW) if nW > 0 else np.nan
            else:
                lcc_in_size = np.nan
                lcc_in_water_frac = np.nan

        else:
            # Minimal metrics without networkx (union-find on water-only edges)
            parent = list(range(nW))
            size = [1] * nW

            def find(x):
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(a, b):
                ra, rb = find(a), find(b)
                if ra == rb:
                    return
                if size[ra] < size[rb]:
                    ra, rb = rb, ra
                parent[rb] = ra
                size[ra] += size[rb]

            for i, j in edges_ww:
                union(i, j)
            if nW > 0:
                roots = {find(i) for i in range(nW)}
                n_comp = len(roots)
                lcc_size = max((size[find(i)] for i in range(nW)), default=0)
                lcc_frac = lcc_size / nW
                avg_deg = (2.0 * n_edges_ww / nW)
            else:
                n_comp = 0
                lcc_size = 0
                lcc_frac = np.nan
                avg_deg = np.nan

            clustering = np.nan
            apl = np.nan
            kcore_size = np.nan
            lcc_in_size = np.nan
            lcc_in_water_frac = np.nan

        # Record per-frame metrics
        records.append([
            times_ps[-1], nW, n_edges_ww, n_comp, lcc_size, lcc_frac,
            avg_deg, clustering, apl, kcore_size,
            (nS if has_sugar else 0), n_edges_ws, lcc_in_size, lcc_in_water_frac
        ])

        # Optional GEXF export for a few frames (first, middle, last)
        if HAVE_NX and gexf_prefix:
            export_frames = {0, max(0, (len(u.trajectory[::stride]) - 1) // 2), len(u.trajectory[::stride]) - 1}
            if fi in export_frames:
                # Annotate node attributes
                if has_sugar:
                    Gin2 = Gin.copy()
                    nx.set_node_attributes(Gin2, {i: 'water' for i in range(nW)}, name='type')
                    nx.set_node_attributes(Gin2, {nW + i: 'sugar' for i in range(nS)}, name='type')
                    nx.set_node_attributes(Gin2, {i: i for i in range(nW)}, name='water_id')
                    nx.set_node_attributes(Gin2, {nW + i: i for i in range(nS)}, name='sugar_O_id')
                    path = f"{gexf_prefix}_inclusive_frame{fi}.gexf"
                    try:
                        nx.write_gexf(Gin2, path)
                        print(f"wrote {path}")
                    except Exception as e:
                        print(f"[warn] failed to write {path}: {e}")

                Gww2 = None
                if HAVE_NX:
                    Gww2 = Gww.copy()
                    nx.set_node_attributes(Gww2, {i: 'water' for i in range(nW)}, name='type')
                    nx.set_node_attributes(Gww2, {i: i for i in range(nW)}, name='water_id')
                    path = f"{gexf_prefix}_wateronly_frame{fi}.gexf"
                    try:
                        nx.write_gexf(Gww2, path)
                        print(f"wrote {path}")
                    except Exception as e:
                        print(f"[warn] failed to write {path}: {e}")

    # --- Save CSV ---
    rec = np.asarray(records, dtype=float)
    header = ("time_ps,n_water,edges_ww,ncomp_ww,lcc_ww,lcc_frac_ww,"
              "avg_deg_ww,clustering_ww,apl_ww,kcore3_size_ww,"
              "n_sugarO,edges_ws,lcc_inclusive_size,lcc_inclusive_water_frac")
    print(f"Frames analyzed: {rec.shape[0]}, dt≈{np.mean(np.diff(rec[:,0])) if rec.shape[0] > 1 else u.trajectory.dt:.3f} ps")
    print(f"Water-only: mean LCC frac={np.nanmean(rec[:,5]):.3f}, mean avg_deg={np.nanmean(rec[:,6]):.3f}, mean clustering={np.nanmean(rec[:,7]):.3f}")
    if has_sugar:
        print(f"Inclusive (with sugar): mean edges_ws={np.nanmean(rec[:,11]):.2f}, mean LCC water frac={np.nanmean(rec[:,13]):.3f}")

    if csv:
        np.savetxt(csv, rec, delimiter=",", header=header)
        print(f"wrote {csv}")

# ---------- CLI ----------
def main():
    p = argparse.ArgumentParser(description="Fast analysis of extxyz with MDAnalysis.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_common(sp):
        sp.add_argument("traj", type=Path, help="trajectory.extxyz")
        sp.add_argument("--sugar-atoms", type=int, default=75, help="first N atoms are sugar (default 75)")
        sp.add_argument("--stride", type=int, default=1, help="use every Nth saved frame")
        sp.add_argument("--dt-fs", type=float, default=None, help="fs per integrator step (override meta)")
        sp.add_argument("--write-interval", type=int, default=None, help="steps between saves (override meta)")
        sp.add_argument("--force-xyz", action="store_true", help="Force XYZ reader with PBC patch (ignore Chemfiles).")

    # density
    pd = sub.add_parser("density", help="density vs time")
    add_common(pd)
    pd.add_argument("--csv", default=None)
    pd.add_argument("--plot", default=None)
    pd.set_defaults(func=lambda a: do_density(
        build_universe(a.traj,
                   frame_dt_ps_from_meta(a.traj, a.dt_fs, a.write_interval)[0],
                   force_xyz=a.force_xyz),
        a.stride, a.csv, a.plot))

    # viscosity (Green–Kubo)
    pv = sub.add_parser("viscosity", help="shear viscosity from stress autocorrelation (Green–Kubo)")
    add_common(pv)
    pv.add_argument("--T", type=float, default=None, help="Temperature in K (override run.meta.json)")
    pv.add_argument("--skip-ps", type=float, default=0.0, help="discard frames with time < skip-ps (equilibration)")
    pv.add_argument("--tmax-ps", type=float, default=None, help="max correlation time in ps (default: full length)")
    pv.add_argument("--csv", default=None)
    pv.add_argument("--plot", default=None, help="base filename; writes *_C.png and *_eta.png")
    pv.add_argument("--stress-units", choices=["auto","ev/a3","gpa","pa"], default="auto",
                help="units of extxyz stress field (default auto)")
    pv.set_defaults(func=lambda a: do_viscosity(
    a.traj, a.stride, a.T, a.skip_ps, a.tmax_ps, a.stress_units,
    a.csv, a.plot, a.force_xyz, a.dt_fs, a.write_interval
    ))



    # density
#    pd = sub.add_parser("density", help="density vs time")
#    add_common(pd)
#    pd.add_argument("--csv", default=None)
#    pd.add_argument("--plot", default=None)
#    pd.set_defaults(func=lambda a: do_density(
#        build_universe(a.traj, frame_dt_ps_from_meta(a.traj, a.dt_fs, a.write_interval)[0],force_xyz=a.force_xyz),
#                a.sugar_atoms, a.stride, a.selection, tuple(a.fit_ps), a.csv, a.plot))        
#        build_universe(Path(a.traj),
#                   frame_dt_ps_from_meta(a.traj, a.dt_fs, a.write_interval)[0],
#                   force_xyz=a.force_xyz))

    # msd
    pm = sub.add_parser("msd", help="water diffusion")
    add_common(pm)
    pm.add_argument("--selection", choices=["water-o","all"], default="water-o",
                    help="O-only diffusion (default). 'all' if residues/bonds exist for COM MSD.")
    pm.add_argument("--fit-ps", nargs=2, type=float, default=(100.0, 900.0),
                    help="linear-fit window (ps)")
    pm.add_argument("--csv", default=None); pm.add_argument("--plot", default=None)
    pm.set_defaults(func=lambda a: do_msd(
        build_universe(a.traj,
                   frame_dt_ps_from_meta(a.traj, a.dt_fs, a.write_interval)[0],
                   force_xyz=a.force_xyz,
                   add_nojump=True),          # <-- add this
        a.sugar_atoms, a.stride, a.selection, tuple(a.fit_ps), a.csv, a.plot))

#    pm.set_defaults(func=lambda a: do_msd(
#        build_universe(a.traj, frame_dt_ps_from_meta(a.traj, a.dt_fs, a.write_interval)[0],force_xyz=a.force_xyz),
#        a.sugar_atoms, a.stride, a.selection, tuple(a.fit_ps), a.csv, a.plot))
#        build_universe(Path(a.traj),
 #                  frame_dt_ps_from_meta(a.traj, a.dt_fs, a.write_interval)[0],
  #                 force_xyz=a.force_xyz))

    # rdf
    pr = sub.add_parser("rdf", help="RDFs (water-water, sugar-water)")
    add_common(pr)
    pr.add_argument("--rmax", type=float, default=10.0)
    pr.add_argument("--dr", type=float, default=0.05)
    pr.add_argument("--csv", default=None); pr.add_argument("--plot", default=None)
    pr.set_defaults(func=lambda a: do_rdf(
        build_universe(a.traj, frame_dt_ps_from_meta(a.traj, a.dt_fs, a.write_interval)[0],force_xyz=a.force_xyz),
        a.sugar_atoms, a.rmax, a.dr, a.stride, a.csv, a.plot))
#        build_universe(Path(a.traj),
#                   frame_dt_ps_from_meta(a.traj, a.dt_fs, a.write_interval)[0],
#                   force_xyz=a.force_xyz))

    # hbonds
    ph = sub.add_parser("hbonds", help="hydrogen bonds")
    add_common(ph)
    ph.add_argument("--rOO", type=float, default=3.5, help="O···O cutoff (Å)")
    ph.add_argument("--angle", type=float, default=150.0, help="donor–H···acceptor angle (deg)")
    ph.add_argument("--sugar", action="store_true", help="also count water→sugar")
    ph.add_argument("--csv", default=None)
    ph.add_argument("--nproc", type=int, default=None, help="parallel workers for H-bond analysis")
    ph.set_defaults(func=lambda a: do_hbonds(
        build_universe(a.traj, frame_dt_ps_from_meta(a.traj, a.dt_fs, a.write_interval)[0],force_xyz=a.force_xyz),
        a.sugar_atoms, a.stride, a.rOO, a.angle, a.sugar, a.csv, a.nproc))
 #        build_universe(Path(a.traj),
 #                  frame_dt_ps_from_meta(a.traj, a.dt_fs, a.write_interval)[0],
 #                  force_xyz=a.force_xyz))

    # residence
    pres = sub.add_parser("residence", help="Mean residence times sugar–water")
    add_common(pres)
    pres.add_argument("--rHO", type=float, default=2.6, help="cutoff Å for sugar H···water O")
    pres.add_argument("--rOH", type=float, default=2.6, help="cutoff Å for sugar O···water H")
    pres.add_argument("--rOO", type=float, default=None, help="optional cutoff Å for water O···water O")
    pres.add_argument("--method", choices=["continuous","intermittent"], default="intermittent",
                      help="residence definition (default intermittent)")
    pres.add_argument("--csv", default=None); pres.add_argument("--plot", default=None)
    pres.set_defaults(func=lambda a: do_residence(
        a.traj, a.sugar_atoms, a.rHO, a.rOH, a.rOO, a.method, a.stride, a.csv, a.plot, a.force_xyz))

    # coordination
    pco = sub.add_parser("coord", help="Coordination numbers at sugar H (with water O) and sugar O (with water H)")
    add_common(pco)
    pco.add_argument("--rHO", type=float, default=2.6, help="cutoff Å for sugar H···water O")
    pco.add_argument("--rOH", type=float, default=2.6, help="cutoff Å for sugar O···water H")
    pco.add_argument("--csv", default=None); pco.add_argument("--plot", default=None)
    pco.set_defaults(func=lambda a: do_coord(
        a.traj, a.sugar_atoms, a.rHO, a.rOH, a.stride, a.csv, a.plot, a.force_xyz))

        # network (HBond graph analysis)
    pn = sub.add_parser("network", help="Hydrogen-bond network metrics for water (optionally include sugar)")
    add_common(pn)
    pn.add_argument("--rOO", type=float, default=3.5, help="O···O cutoff for HBonds (Å), default 3.5")
    pn.add_argument("--angle", type=float, default=150.0, help="donor–H···acceptor angle cutoff (deg), default 150")
    pn.add_argument("--include-sugar", action="store_true",
                    help="Include sugar O atoms as acceptor nodes (edges water→sugar).")
    pn.add_argument("--csv", default=None, help="Write per-frame metrics CSV")
    pn.add_argument("--gexf-prefix", default=None,
                    help="If set, export GEXF graphs for first/middle/last frames to files with this prefix")
    pn.add_argument("--apl", action="store_true",
                    help="Compute average shortest path length on water LCC (can be slow)")
    pn.set_defaults(func=lambda a: do_network(
        a.traj, a.sugar_atoms, a.rOO, a.angle, a.stride, a.include_sugar,
        a.csv, a.gexf_prefix, a.apl, a.force_xyz))


    args = p.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()

