"""
Core analysis, NetCDF parser, g-eqdsk reader, and parallel GENRAY runner
for Tokamak ECE simulations.

Features:
- Zero-dependency fallback for NetCDF reading (scipy.io.netcdf_file / netCDF4).
- Correct (nz, nr) eqdsk_psi orientation + automatic g-eqdsk LCFS & vacuum wall loading.
- Clear point filter diagnostics (OK / NG: status / NG: no emission / NG: low tau).
- Accurate peak R, asymmetric FWHM, and multi-modal (harmonic overlap) detection.
- Robust namelist patching, real-time streaming logs, progress tracking,
  progress-based adaptive timeout, abort support, and multi-process parallel frequency sweep.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# Official GENRAY iray_status_nc definitions (from netcdfr3d.f)
RAY_STATUS_DESCRIPTIONS: Dict[int, Tuple[str, str]] = {
    -1: ("初期条件エラー (カットオフ等)", "Bad initial condition"),
    0: ("未設定 / 追跡なし", "Unset / not traced"),
    1: ("追跡距離上限超過", "Poloidal distance > poldist_mx"),
    2: ("正常: 十分に吸収完了", "Normal: ray power absorbed (delpwr < delpwrmn)"),
    3: ("正常: 境界到達・反射上限", "Normal: reached boundary / irefl >= ireflm"),
    4: ("正常: リミタ壁到達", "Normal: reached toroidal limiter boundary"),
    5: ("RKステップ数上限超過", "RK steps > maxsteps_rk"),
    6: ("屈折率発散 (N > 10000)", "Refractive index N > cnmax"),
    7: ("高域混成共鳴(UH)近接停止", "Too close to upper hybrid resonance"),
    8: ("群速度 > 光速 (破綻)", "Group velocity > 1.1 c (numerical breakdown)"),
    9: ("分散関係精度破綻", "D/(N|grad D|) > toll_hamilt"),
    10: ("指数引数オーバーフロー", "prep3d argexp > 0"),
    11: ("負のフラックスエラー", "prep3d fluxn < 0"),
    12: ("出力配列上限到達", "nrayelt == nrelt"),
    13: ("RKステップ幅極小破綻", "RK step size h < 1e-11"),
    14: ("初期パワーゼロ開始", "Ray started with zero power"),
}

DEFAULT_ALLOWED_STATUSES = (2, 3, 4)


@dataclass
class FrequencyPoint:
    ifreq: int
    freq_ghz: float
    iray_status: int
    status_ok: bool
    status_label: str
    r_peak_m: float
    r_peak_genray_m: float
    rho_peak: float
    r_fwhm_lo_m: float
    r_fwhm_hi_m: float
    fwhm_m: float
    err_minus_m: float
    err_plus_m: float
    t_rad_kev: float
    t_rad_wall_kev: float
    t_plasma_kev: float
    tau: float
    multimodal: bool
    secondary_peak_r_m: Optional[float]
    secondary_peak_ratio: float
    r_ray_m: np.ndarray
    z_ray_m: np.ndarray
    s_ray_cm: np.ndarray
    spec_intensity: np.ndarray
    alpha_cm_inv: np.ndarray
    j_emis: np.ndarray
    tau_along_ray: np.ndarray
    te_along_ray_kev: np.ndarray
    trad_along_ray_kev: np.ndarray
    ymax: float


@dataclass
class GEqdskGeometry:
    path: str
    r_axis_m: float
    z_axis_m: float
    psimag: float
    psilim: float
    r_lcfs_m: Optional[np.ndarray] = None
    z_lcfs_m: Optional[np.ndarray] = None
    r_wall_m: Optional[np.ndarray] = None
    z_wall_m: Optional[np.ndarray] = None


@dataclass
class ECECaseResult:
    name: str
    nc_path: str
    freq_ce0_ghz: float
    r_axis_m: float
    z_axis_m: float
    nfreq: int
    freq00: float
    freq01: float
    wallr: float
    points: List[FrequencyPoint]
    eqdsk_r_m: Optional[np.ndarray] = None
    eqdsk_z_m: Optional[np.ndarray] = None
    eqdsk_psi: Optional[np.ndarray] = None  # Always stored in (nz, nr) order
    psimag: Optional[float] = None
    psilim: Optional[float] = None
    r_lcfs_m: Optional[np.ndarray] = None
    z_lcfs_m: Optional[np.ndarray] = None
    r_wall_m: Optional[np.ndarray] = None
    z_wall_m: Optional[np.ndarray] = None
    prof_r_m: Optional[np.ndarray] = None
    prof_te_kev: Optional[np.ndarray] = None
    prof_ne_cm3: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def valid_points(
        self,
        allowed_statuses: Sequence[int] = DEFAULT_ALLOWED_STATUSES,
        min_tau: float = 0.0,
    ) -> List[FrequencyPoint]:
        return [
            p
            for p in self.points
            if point_filter_status(p, allowed_statuses=allowed_statuses, min_tau=min_tau)[0]
        ]


def point_filter_status(
    p: FrequencyPoint,
    allowed_statuses: Sequence[int] = DEFAULT_ALLOWED_STATUSES,
    min_tau: float = 0.0,
) -> Tuple[bool, str]:
    """
    Evaluate whether a frequency point passes quality filtering and return an explicit reason.
    Distinguishes iray_status rejection from zero-emission (no resonance / immediate reflection)
    and low optical depth.
    """
    allowed = set(int(s) for s in allowed_statuses)
    if p.iray_status not in allowed:
        return False, f"NG (st={p.iray_status})"
    if (not np.isfinite(p.r_peak_m)) or (p.ymax <= 0.0):
        return False, "NG (no emission)"
    if p.tau < min_tau:
        return False, f"NG (tau<{min_tau:g})"
    return True, "OK"


def _read_netcdf_dict(nc_path: str | Path) -> Dict[str, np.ndarray]:
    """Read NetCDF variables into numpy arrays using scipy first, then netCDF4."""
    nc_path = str(nc_path)
    data: Dict[str, np.ndarray] = {}
    try:
        from scipy.io import netcdf_file

        with netcdf_file(nc_path, "r", mmap=False) as ds:
            for key, var in ds.variables.items():
                data[key] = np.array(var.data, copy=True)
        return data
    except Exception:
        pass

    from netCDF4 import Dataset  # type: ignore

    with Dataset(nc_path, "r") as ds:
        for key, var in ds.variables.items():
            data[key] = np.array(var[:], copy=True)
    return data


def _scalar(arr: Optional[np.ndarray], default: float = np.nan) -> float:
    if arr is None:
        return default
    a = np.asarray(arr)
    if a.size == 0:
        return default
    return float(a.reshape(-1)[0])


def _decode_char_array(arr: Optional[np.ndarray]) -> str:
    if arr is None:
        return ""
    a = np.asarray(arr)
    if a.dtype.kind in ("S", "U"):
        parts = [x.decode("utf-8", errors="ignore") if isinstance(x, (bytes, bytearray)) else str(x) for x in a.reshape(-1)]
        return "".join(parts).strip().strip("\x00").strip()
    return ""


def _normalize_length_to_m(arr: np.ndarray, ref_max_m: Optional[float] = None) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    finite = a[np.isfinite(a)]
    if finite.size == 0:
        return a
    max_abs = float(np.max(np.abs(finite)))
    if ref_max_m is not None and ref_max_m > 0:
        if max_abs > 20.0 * ref_max_m and max_abs > 30.0:
            return a / 100.0
        return a
    if max_abs > 30.0:
        return a / 100.0
    return a


def _orient_psi_zr(
    eq_r_m: Optional[np.ndarray],
    eq_z_m: Optional[np.ndarray],
    eq_psi: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """
    GENRAY writes eqdsk_psi in (nz, nr) order in NetCDF (matching genray_plots_python3.py:
    R, Z = meshgrid(eqdsk_r, eqdsk_z); contour(R, Z, eqdsk_psi)).
    NEVER transpose when nr == nz (square grids like 129x129)!
    Only transpose when nr != nz AND shape is explicitly (nr, nz).
    """
    if eq_psi is None:
        return None
    psi = np.asarray(eq_psi, dtype=float)
    if eq_r_m is None or eq_z_m is None or psi.ndim != 2:
        return psi
    nr = len(eq_r_m)
    nz = len(eq_z_m)
    if psi.shape == (nz, nr):
        return psi
    if nr != nz and psi.shape == (nr, nz):
        return psi.T
    return psi


def parse_geqdsk(eqdsk_path: str | Path) -> Optional[GEqdskGeometry]:
    """
    Parse standard EFIT / GENRAY g-eqdsk equilibrium file to extract:
    - magnetic axis (raxis, zaxis) and flux values (psimag, psilim)
    - LCFS boundary polygon (rbbbs/rcontr, zbbbs/zcontr)
    - Vacuum vessel / limiter wall polygon (rlim, zlim)
    """
    p = Path(eqdsk_path)
    if not p.exists() or not p.is_file():
        return None
    try:
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(lines) < 10:
            return None

        # Header line: format(6a8, 3i4) -> last two/three integers give (idum, nw/nr, nh/nz)
        header_tail = lines[0][48:] if len(lines[0]) >= 52 else lines[0]
        ints = re.findall(r"-?\d+", header_tail)
        if len(ints) >= 2:
            nr = int(ints[-2])
            nz = int(ints[-1])
        else:
            nr = int(lines[0][52:56])
            nz = int(lines[0][56:60])

        # Stop before any trailing namelist (&...)
        body_lines: List[str] = []
        for ln in lines[1:]:
            if ln.lstrip().startswith("&"):
                break
            body_lines.append(ln)

        # Extract all floating-point numbers robustly (even without spaces before '-')
        float_pat = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][+-]?\d+)?")

        # Line-by-line token stream for standard eqdsk layout
        # First 4 lines: 20 floats (rdim, zdim, rcentr, rleft, zmid, rmaxis, zmaxis, simag, sibry, bcentr, ...)
        tokens: List[str] = []
        idx_line = 0
        # Read fixed 20 header floats + 4*nr (fpol, pres, ffprim, pprime) + nr*nz (psirz) + nr (qpsi)
        needed_floats = 20 + 4 * nr + nr * nz + nr
        while idx_line < len(body_lines) and len(tokens) < needed_floats:
            tokens.extend(float_pat.findall(body_lines[idx_line]))
            idx_line += 1

        if len(tokens) < needed_floats:
            return None

        vals = [float(t.replace("D", "E").replace("d", "e")) for t in tokens[:needed_floats]]
        raxis = vals[5]
        zaxis = vals[6]
        psimag = vals[7]
        psilim = vals[8]

        # Remaining lines start with: nbbbs (ncontr), limitr (nlimiter)
        rest_tokens: List[str] = []
        for ln in body_lines[idx_line:]:
            rest_tokens.extend(float_pat.findall(ln))

        r_lcfs, z_lcfs, r_wall, z_wall = None, None, None, None
        if len(rest_tokens) >= 2:
            nbbbs = int(round(float(rest_tokens[0])))
            nlim = int(round(float(rest_tokens[1])))
            pos = 2
            if nbbbs > 2 and len(rest_tokens) >= pos + 2 * nbbbs:
                bb = np.array([float(x.replace("D", "E").replace("d", "e")) for x in rest_tokens[pos : pos + 2 * nbbbs]])
                r_lcfs = _normalize_length_to_m(bb[0::2])
                z_lcfs = _normalize_length_to_m(bb[1::2], ref_max_m=float(np.max(r_lcfs)))
                pos += 2 * nbbbs
            if nlim > 2 and len(rest_tokens) >= pos + 2 * nlim:
                lm = np.array([float(x.replace("D", "E").replace("d", "e")) for x in rest_tokens[pos : pos + 2 * nlim]])
                r_wall = _normalize_length_to_m(lm[0::2])
                z_wall = _normalize_length_to_m(lm[1::2], ref_max_m=float(np.max(r_wall)))

        return GEqdskGeometry(
            path=str(p.resolve()),
            r_axis_m=float(raxis / 100.0 if abs(raxis) > 30.0 else raxis),
            z_axis_m=float(zaxis / 100.0 if abs(raxis) > 30.0 else zaxis),
            psimag=float(psimag),
            psilim=float(psilim),
            r_lcfs_m=r_lcfs,
            z_lcfs_m=z_lcfs,
            r_wall_m=r_wall,
            z_wall_m=z_wall,
        )
    except Exception:
        return None


def _find_eqdsk_for_nc(nc_path: Path, eqdskin_name: str) -> Optional[Path]:
    """Locate the g-eqdsk file referenced by genray.nc (in same dir or parent dirs)."""
    candidates: List[Path] = []
    if eqdskin_name:
        eq_p = Path(eqdskin_name)
        if eq_p.is_absolute():
            candidates.append(eq_p)
        else:
            candidates.append(nc_path.parent / eqdskin_name)
            candidates.append(nc_path.parent.parent / eqdskin_name)
            candidates.append(nc_path.parent.parent.parent / eqdskin_name)
            # Also check basename only
            candidates.append(nc_path.parent / eq_p.name)
            candidates.append(nc_path.parent.parent / eq_p.name)
    for c in candidates:
        if c.exists() and c.is_file():
            return c
    return None


def _estimate_magnetic_axis(
    eq_r_m: Optional[np.ndarray],
    eq_z_m: Optional[np.ndarray],
    psi_zr: Optional[np.ndarray],
    fallback_r_m: float,
) -> Tuple[float, float]:
    """Find magnetic axis (R_axis, Z_axis) from (nz, nr) eqdsk_psi interior extremum."""
    if eq_r_m is None or eq_z_m is None or psi_zr is None:
        return fallback_r_m, 0.0
    try:
        nz, nr = psi_zr.shape
        r0, r1 = int(0.25 * nr), int(0.75 * nr)
        z0, z1 = int(0.25 * nz), int(0.75 * nz)
        sub = psi_zr[z0:z1, r0:r1]
        if sub.size == 0:
            return fallback_r_m, 0.0
        edge_med = float(np.median(np.concatenate([psi_zr[0, :], psi_zr[-1, :], psi_zr[:, 0], psi_zr[:, -1]])))
        sub_min = float(np.min(sub))
        sub_max = float(np.max(sub))
        if abs(sub_min - edge_med) >= abs(sub_max - edge_med):
            iz, ir = np.unravel_index(int(np.argmin(sub)), sub.shape)
        else:
            iz, ir = np.unravel_index(int(np.argmax(sub)), sub.shape)
        return float(eq_r_m[r0 + ir]), float(eq_z_m[z0 + iz])
    except Exception:
        return fallback_r_m, 0.0


def compute_peak_and_fwhm(
    r_m: np.ndarray,
    intensity: np.ndarray,
    secondary_threshold: float = 0.20,
) -> Tuple[float, float, float, bool, Optional[float], float, float]:
    """
    Compute main peak R, asymmetric half-maximum bounds [r_lo, r_hi], and detect
    secondary local-maximum peaks (e.g., harmonic overlap) along the ray.
    """
    r = np.asarray(r_m, dtype=float)
    y = np.asarray(intensity, dtype=float)
    mask = np.isfinite(r) & np.isfinite(y)
    r = r[mask]
    y = np.maximum(y[mask], 0.0)

    if r.size < 3:
        return np.nan, np.nan, np.nan, False, None, 0.0, 0.0

    imax = int(np.argmax(y))
    ymax = float(y[imax])
    r_peak = float(r[imax])
    if ymax <= 0.0:
        return r_peak, r_peak, r_peak, False, None, 0.0, 0.0

    half = 0.5 * ymax

    r_left_cross = float(r[0])
    i_left_bound = 0
    for j in range(imax, 0, -1):
        if y[j] >= half and y[j - 1] < half:
            denom = y[j] - y[j - 1]
            frac = (half - y[j - 1]) / denom if denom != 0 else 0.5
            r_left_cross = float(r[j - 1] + frac * (r[j] - r[j - 1]))
            i_left_bound = j - 1
            break

    r_right_cross = float(r[-1])
    i_right_bound = len(r) - 1
    for j in range(imax, len(r) - 1):
        if y[j] >= half and y[j + 1] < half:
            denom = y[j] - y[j + 1]
            frac = (y[j] - half) / denom if denom != 0 else 0.5
            r_right_cross = float(r[j] + frac * (r[j + 1] - r[j]))
            i_right_bound = j + 1
            break

    r_lo = min(r_left_cross, r_right_cross)
    r_hi = max(r_left_cross, r_right_cross)

    multimodal = False
    secondary_r: Optional[float] = None
    secondary_ratio = 0.0

    outside_mask = np.ones(len(y), dtype=bool)
    outside_mask[max(0, i_left_bound) : min(len(y), i_right_bound + 1)] = False
    local_max_indices: List[int] = []
    for j in range(1, len(y) - 1):
        if outside_mask[j] and (y[j] > y[j - 1]) and (y[j] >= y[j + 1]):
            lo_idx, hi_idx = (j, imax) if j < imax else (imax, j)
            valley = float(np.min(y[lo_idx : hi_idx + 1]))
            if valley < 0.7 * min(y[j], ymax):
                local_max_indices.append(j)

    if local_max_indices:
        j_sec = max(local_max_indices, key=lambda idx: float(y[idx]))
        ratio = float(y[j_sec] / ymax)
        secondary_ratio = ratio
        if ratio >= secondary_threshold:
            multimodal = True
            secondary_r = float(r[j_sec])

    return r_peak, r_lo, r_hi, multimodal, secondary_r, secondary_ratio, ymax


def load_ece_case(
    nc_path: str | Path,
    name: Optional[str] = None,
    allowed_statuses: Sequence[int] = DEFAULT_ALLOWED_STATUSES,
    eqdsk_override_path: Optional[str | Path] = None,
) -> ECECaseResult:
    """Load a GENRAY NetCDF output file and extract full ECE diagnostics + equilibrium wall/LCFS."""
    p = Path(nc_path)
    if not p.exists():
        raise FileNotFoundError(f"NetCDF file not found: {p}")

    raw = _read_netcdf_dict(p)
    if "wfreq_nc" not in raw or "w_specific_intensity_nc" not in raw:
        raise ValueError(
            f"'{p.name}' does not contain ECE emission arrays (wfreq_nc / w_specific_intensity_nc). "
            "Make sure i_emission=1 in genray.dat."
        )

    case_name = name or (p.parent.name if p.stem == "genray" else p.stem)
    freqs = np.asarray(raw["wfreq_nc"], dtype=float).reshape(-1)
    nfreq = len(freqs)
    nelts = np.asarray(raw["nrayelt_emis_nc"], dtype=int).reshape(-1)

    wr_all = np.asarray(raw["wr_em_nc"], dtype=float)
    wz_all = np.asarray(raw["wz_em_nc"], dtype=float)
    wsn_all = np.asarray(raw.get("wsn_nc", np.zeros_like(wr_all)), dtype=float)
    spec_all = np.asarray(raw["w_specific_intensity_nc"], dtype=float)
    al_all = np.asarray(raw.get("wal_emis_nc", np.zeros_like(wr_all)), dtype=float)
    j_all = np.asarray(raw.get("wj_emis_nc", np.zeros_like(wr_all)), dtype=float)
    taun_all = np.asarray(raw.get("wtaun_em_nc", np.zeros_like(wr_all)), dtype=float)
    te_all = np.asarray(raw.get("wtemp_em_nc", np.zeros_like(wr_all)), dtype=float)
    trad_ray_all = np.asarray(raw.get("wtemp_rad_em_nc", np.zeros_like(wr_all)), dtype=float)

    wr0_all = np.asarray(raw.get("wr0_em_nc", np.full((nfreq, 1), np.nan)), dtype=float)
    wrho0_all = np.asarray(raw.get("wrho0_em_nc", np.full((nfreq, 1), np.nan)), dtype=float)
    trad_fr_all = np.asarray(raw.get("wtemp_rad_fr_nc", np.full((nfreq, 1), np.nan)), dtype=float)
    trad_wall_all = np.asarray(raw.get("wtemp_rad_fr_wall_nc", np.full((nfreq, 1), np.nan)), dtype=float)
    tpl_fr_all = np.asarray(raw.get("wtemp_pl_fr_nc", np.full((nfreq, 1), np.nan)), dtype=float)
    tau_fr_all = np.asarray(raw.get("wtau_em_nc", np.full((nfreq, 1), np.nan)), dtype=float)
    status_all = np.asarray(raw.get("iray_status_nc", np.full((nfreq, 1), 2)), dtype=int)

    # Ensure 2D arrays are indexed (nfreq, ...)
    if status_all.ndim == 2 and status_all.shape[0] != nfreq and status_all.shape[1] == nfreq:
        status_all = status_all.T

    ref_r_m = float(np.nanmax(_normalize_length_to_m(wr_all))) if wr_all.size else 8.0
    wr_all_m = _normalize_length_to_m(wr_all)
    wz_all_m = _normalize_length_to_m(wz_all, ref_max_m=ref_r_m)
    wr0_all_m = _normalize_length_to_m(wr0_all)

    allowed_set = set(int(s) for s in allowed_statuses)
    points: List[FrequencyPoint] = []
    for i in range(nfreq):
        n = int(nelts[i]) if i < len(nelts) else 0
        n = max(0, min(n, wr_all_m.shape[1]))
        r_ray = wr_all_m[i, :n]
        z_ray = wz_all_m[i, :n]
        s_ray = wsn_all[i, :n]
        spec = spec_all[i, :n]
        al = al_all[i, :n]
        je = j_all[i, :n]
        taun = taun_all[i, :n]
        te_ray = te_all[i, :n]
        trad_ray = trad_ray_all[i, :n]

        st = int(status_all[i, 0]) if status_all.ndim == 2 else int(status_all[i])
        st_ja, _ = RAY_STATUS_DESCRIPTIONS.get(st, (f"不明ステータス({st})", f"Unknown ({st})"))

        r_peak, r_lo, r_hi, multimodal, sec_r, sec_ratio, ymax = compute_peak_and_fwhm(r_ray, spec)
        fwhm = (r_hi - r_lo) if (np.isfinite(r_hi) and np.isfinite(r_lo)) else np.nan
        err_minus = (r_peak - r_lo) if (np.isfinite(r_peak) and np.isfinite(r_lo)) else np.nan
        err_plus = (r_hi - r_peak) if (np.isfinite(r_peak) and np.isfinite(r_hi)) else np.nan

        def _get2d(arr: np.ndarray, idx: int) -> float:
            if arr.ndim == 2:
                return float(arr[idx, 0])
            return float(arr[idx])

        points.append(
            FrequencyPoint(
                ifreq=i,
                freq_ghz=float(freqs[i]),
                iray_status=st,
                status_ok=(st in allowed_set),
                status_label=f"{st}: {st_ja}",
                r_peak_m=r_peak,
                r_peak_genray_m=_get2d(wr0_all_m, i),
                rho_peak=_get2d(wrho0_all, i),
                r_fwhm_lo_m=r_lo,
                r_fwhm_hi_m=r_hi,
                fwhm_m=fwhm,
                err_minus_m=err_minus,
                err_plus_m=err_plus,
                t_rad_kev=_get2d(trad_fr_all, i),
                t_rad_wall_kev=_get2d(trad_wall_all, i),
                t_plasma_kev=_get2d(tpl_fr_all, i),
                tau=_get2d(tau_fr_all, i),
                multimodal=multimodal,
                secondary_peak_r_m=sec_r,
                secondary_peak_ratio=sec_ratio,
                r_ray_m=r_ray,
                z_ray_m=z_ray,
                s_ray_cm=s_ray,
                spec_intensity=spec,
                alpha_cm_inv=al,
                j_emis=je,
                tau_along_ray=taun,
                te_along_ray_kev=te_ray,
                trad_along_ray_kev=trad_ray,
                ymax=ymax,
            )
        )

    eq_r_m = _normalize_length_to_m(raw["eqdsk_r"], ref_max_m=ref_r_m) if "eqdsk_r" in raw else None
    eq_z_m = _normalize_length_to_m(raw["eqdsk_z"], ref_max_m=ref_r_m) if "eqdsk_z" in raw else None
    psi_zr = _orient_psi_zr(eq_r_m, eq_z_m, raw.get("eqdsk_psi"))

    # Auto-load g-eqdsk file for exact LCFS, vacuum wall, psimag, psilim
    eqdskin_name = _decode_char_array(raw.get("eqdskin"))
    eq_file = Path(eqdsk_override_path) if eqdsk_override_path else _find_eqdsk_for_nc(p, eqdskin_name)
    geq = parse_geqdsk(eq_file) if eq_file else None

    fallback_r = float(np.nanmedian([pt.r_peak_m for pt in points if np.isfinite(pt.r_peak_m)])) if points else 6.0
    if geq is not None and np.isfinite(geq.r_axis_m):
        r_axis_m, z_axis_m = geq.r_axis_m, geq.z_axis_m
    else:
        r_axis_m, z_axis_m = _estimate_magnetic_axis(eq_r_m, eq_z_m, psi_zr, fallback_r)

    prof_r_m = _normalize_length_to_m(raw["w_r_densprof_nc"], ref_max_m=ref_r_m) if "w_r_densprof_nc" in raw else None
    prof_te = np.asarray(raw["w_temp_vs_r_nc"][0], dtype=float) if "w_temp_vs_r_nc" in raw else None
    prof_ne = np.asarray(raw["w_dens_vs_r_nc"][0], dtype=float) if "w_dens_vs_r_nc" in raw else None

    meta: Dict[str, Any] = {
        "r_starting_m": _scalar(raw.get("r_starting"), np.nan),
        "z_starting_m": _scalar(raw.get("z_starting"), np.nan),
        "eqdskin": eqdskin_name,
        "eqdsk_loaded": geq.path if geq else "",
    }
    if np.isfinite(meta["r_starting_m"]) and abs(meta["r_starting_m"]) > 30.0:
        meta["r_starting_m"] /= 100.0
    if np.isfinite(meta["z_starting_m"]) and abs(meta["z_starting_m"]) > 30.0:
        meta["z_starting_m"] /= 100.0

    # Determine psimag / psilim in the exact sign & offset convention of eqdsk_psi
    psi_mag_val: Optional[float] = None
    psi_lim_val: Optional[float] = None
    if psi_zr is not None and eq_r_m is not None and eq_z_m is not None:
        ir_ax = int(np.argmin(np.abs(eq_r_m - r_axis_m)))
        iz_ax = int(np.argmin(np.abs(eq_z_m - z_axis_m)))
        psi_mag_val = float(psi_zr[iz_ax, ir_ax])
        if geq is not None and geq.r_lcfs_m is not None and geq.z_lcfs_m is not None:
            lcfs_samples = [
                float(psi_zr[int(np.argmin(np.abs(eq_z_m - z))), int(np.argmin(np.abs(eq_r_m - r)))])
                for r, z in zip(geq.r_lcfs_m, geq.z_lcfs_m)
            ]
            if lcfs_samples:
                psi_lim_val = float(np.median(lcfs_samples))
        elif geq is not None:
            # Match sign of eqdsk_psi at axis
            sign = -1.0 if (geq.psimag != 0 and np.sign(psi_mag_val) != np.sign(geq.psimag)) else 1.0
            psi_lim_val = float(sign * geq.psilim)

    return ECECaseResult(
        name=case_name,
        nc_path=str(p.resolve()),
        freq_ce0_ghz=_scalar(raw.get("freqncy0"), np.nan),
        r_axis_m=r_axis_m,
        z_axis_m=z_axis_m,
        nfreq=nfreq,
        freq00=_scalar(raw.get("freq00"), np.nan),
        freq01=_scalar(raw.get("freq01"), np.nan),
        wallr=_scalar(raw.get("wallr"), np.nan),
        points=points,
        eqdsk_r_m=eq_r_m,
        eqdsk_z_m=eq_z_m,
        eqdsk_psi=psi_zr,
        psimag=psi_mag_val,
        psilim=psi_lim_val,
        r_lcfs_m=geq.r_lcfs_m if geq else None,
        z_lcfs_m=geq.z_lcfs_m if geq else None,
        r_wall_m=geq.r_wall_m if geq else None,
        z_wall_m=geq.z_wall_m if geq else None,
        prof_r_m=prof_r_m,
        prof_te_kev=prof_te,
        prof_ne_cm3=prof_ne,
        meta=meta,
    )


def ideal_resonance_r_m(case: ECECaseResult, freq_ghz: np.ndarray, harmonic: int) -> np.ndarray:
    f = np.asarray(freq_ghz, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return harmonic * case.freq_ce0_ghz * case.r_axis_m / f


def ideal_resonance_f_ghz(case: ECECaseResult, r_m: np.ndarray, harmonic: int) -> np.ndarray:
    r = np.asarray(r_m, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return harmonic * case.freq_ce0_ghz * case.r_axis_m / r


def summarize_case(
    case: ECECaseResult,
    allowed_statuses: Sequence[int] = DEFAULT_ALLOWED_STATUSES,
    min_tau: float = 0.0,
) -> Dict[str, Any]:
    valid = case.valid_points(allowed_statuses=allowed_statuses, min_tau=min_tau)
    if not valid:
        return {
            "ケース名": case.name,
            "有効点数 / 全点数": f"0 / {case.nfreq}",
            "計測可能R範囲 [m]": "-",
            "Rカバー幅 [m]": 0.0,
            "周波数範囲 [GHz]": "-",
            "平均半値幅 [cm]": np.nan,
            "最大半値幅 [cm]": np.nan,
            "最小半値幅 [cm]": np.nan,
            "多峰性(重なり)点数": 0,
            "最小光学的厚さ τ": np.nan,
        }
    rs = np.array([p.r_peak_m for p in valid])
    fs = np.array([p.freq_ghz for p in valid])
    fwhms_cm = np.array([p.fwhm_m * 100.0 for p in valid])
    taus = np.array([p.tau for p in valid])
    n_multi = sum(1 for p in valid if p.multimodal)
    return {
        "ケース名": case.name,
        "有効点数 / 全点数": f"{len(valid)} / {case.nfreq}",
        "計測可能R範囲 [m]": f"{np.min(rs):.3f} – {np.max(rs):.3f}",
        "Rカバー幅 [m]": round(float(np.max(rs) - np.min(rs)), 3),
        "周波数範囲 [GHz]": f"{np.min(fs):.1f} – {np.max(fs):.1f}",
        "平均半値幅 [cm]": round(float(np.nanmean(fwhms_cm)), 2),
        "最大半値幅 [cm]": round(float(np.nanmax(fwhms_cm)), 2),
        "最小半値幅 [cm]": round(float(np.nanmin(fwhms_cm)), 2),
        "多峰性(重なり)点数": n_multi,
        "最小光学的厚さ τ": round(float(np.nanmin(taus)), 2),
    }


# =============================================================================
# Robust genray.dat parsing, patching, live streaming execution & parallel sweep
# =============================================================================

def parse_eqdskin_from_dat(dat_text: str) -> Optional[str]:
    m = re.search(r'^\s*eqdskin\s*=\s*["\']([^"\']+)["\']', dat_text, flags=re.IGNORECASE | re.MULTILINE)
    return m.group(1).strip() if m else None


def read_genray_dat_defaults(dat_path: str | Path) -> Dict[str, str]:
    """Read key active (uncommented) parameters from a base genray.dat for GUI display."""
    p = Path(dat_path)
    if not p.exists():
        return {}
    text = p.read_text(encoding="utf-8", errors="ignore")
    result: Dict[str, str] = {}
    targets = [
        ("wave", "ioxm"),
        ("wave", "istart"),
        ("dispers", "id"),
        ("dispers", "iabsorp"),
        ("eccone", "raypatt"),
        ("eccone", "rst(1)"),
        ("eccone", "zst(1)"),
        ("eccone", "alfast(1)"),
        ("eccone", "betast(1)"),
        ("eccone", "rst"),
        ("eccone", "zst"),
        ("eccone", "alfast"),
        ("eccone", "betast"),
        ("emission", "wallr"),
        ("emission", "nfreq"),
        ("emission", "freq00"),
        ("emission", "freq01"),
    ]
    lines = text.splitlines()
    for sec, var in targets:
        sec_pat = re.compile(rf"^\s*&{re.escape(sec)}\b", re.IGNORECASE)
        end_pat = re.compile(r"^\s*(&end|/)\b", re.IGNORECASE)
        in_sec = False
        val_found = None
        var_pat = re.compile(rf"(?:^|[,\s]){re.escape(var)}\s*=\s*([^,!\r\n]+)", re.IGNORECASE)
        for ln in lines:
            if not in_sec:
                if sec_pat.match(ln):
                    in_sec = True
                continue
            if end_pat.match(ln):
                break
            code_part = ln.split("!", 1)[0]
            m = var_pat.search(code_part)
            if m:
                val_found = m.group(1).strip().strip("'\"")
        if val_found is not None:
            result[var] = val_found.replace("d", "e").replace("D", "e")
    return result


def patch_namelist_text(dat_text: str, updates: Dict[str, Dict[str, Any]]) -> str:
    """
    Robustly patch Fortran namelist variables in genray.dat / genray.in.
    Handles:
    - Multiple duplicate assignments inside the same section (comments out ALL old occurrences)
    - Subscripted vs unsubscripted forms (e.g. patching 'zst(1)' also disables old 'zst(1)' or 'zst =')
    - Appends the new assignment cleanly right before `&end` / `/` so Fortran ALWAYS uses the updated value.
    """
    lines = dat_text.splitlines(keepends=True)

    for section, kv in updates.items():
        if not kv:
            continue
        sec_pat = re.compile(rf"^\s*&{re.escape(section)}\b", re.IGNORECASE)
        end_pat = re.compile(r"^\s*(&end|/)\b", re.IGNORECASE)

        start_idx = None
        end_idx = None
        for idx, line in enumerate(lines):
            if start_idx is None:
                if sec_pat.match(line):
                    start_idx = idx
            else:
                if end_pat.match(line):
                    end_idx = idx
                    break

        if start_idx is None or end_idx is None:
            raise ValueError(f"Namelist section '&{section}' not found in genray input file.")

        for var, val in kv.items():
            if val is None:
                continue
            if isinstance(val, str):
                formatted = val if (val.startswith("'") or val.startswith('"')) else f"'{val}'"
            elif isinstance(val, bool):
                formatted = ".true." if val else ".false."
            elif isinstance(val, int):
                formatted = f"{val}"
            else:
                formatted = f"{val:.8g}"

            # Build match patterns for exact var (and base name if var ends with '(1)')
            base_var = var[:-3] if var.endswith("(1)") else var
            pats = [re.compile(rf"^\s*{re.escape(var)}\s*=", re.IGNORECASE)]
            if base_var != var:
                pats.append(re.compile(rf"^\s*{re.escape(base_var)}\s*=", re.IGNORECASE))

            # Comment out EVERY existing occurrence on standalone lines inside this section
            # (and strip inline comma-separated occurrence if needed)
            for j in range(start_idx + 1, end_idx):
                if lines[j].lstrip().startswith("!"):
                    continue
                code_part = lines[j].split("!", 1)[0]
                if any(pt.match(code_part) for pt in pats):
                    # Check if there are multiple assignments on the same comma-separated line
                    if code_part.count("=") == 1:
                        lines[j] = f"! [replaced by ECE tool] {lines[j]}"
                    else:
                        # Remove just this key=val segment on a multi-assignment line
                        seg_pat = re.compile(
                            rf"(?:^|,\s*)(?:{re.escape(var)}|{re.escape(base_var)})\s*=\s*[^,!\r\n]+",
                            re.IGNORECASE,
                        )
                        new_code = seg_pat.sub("", code_part).lstrip(", ")
                        lines[j] = f" {new_code.rstrip()}  ! [trimmed by ECE tool]\n"

            # Insert definitive new value right before &end (Fortran namelist last-wins guarantee)
            lines.insert(end_idx, f" {var}={formatted}  ! patched by ECE tool\n")
            end_idx += 1

    return "".join(lines)


_IFREQ_PROGRESS_PAT = re.compile(r"iray,ifreq,nray,myrank\s*=+\s*\d+\s+(\d+)\s+\d+", re.IGNORECASE)
_IFREQ_DONE_PAT = re.compile(r"ifreq,wi_0\(iray_loc_,ifreq\)\s+(\d+)", re.IGNORECASE)


def run_genray_case(
    base_dat_path: str | Path,
    xgenray_bin: str | Path,
    out_dir: str | Path,
    updates: Dict[str, Dict[str, Any]],
    timeout_sec: int = 1800,
    adaptive_timeout: bool = True,
    stall_timeout_sec: int = 300,
    on_log_line: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[int, int, float, float], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Tuple[Path, str]:
    """
    Execute xgenray with real-time stdout streaming, progress parsing,
    adaptive timeout extension, stall detection, and clean abort support.

    timeout_sec <= 0 means unlimited total runtime (only stall_timeout_sec applies if > 0).
    on_progress(done_count, total_nfreq, elapsed_sec, eta_sec)
    """
    base_dat = Path(base_dat_path).resolve()
    xgenray = Path(xgenray_bin).resolve()
    run_dir = Path(out_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)

    if not base_dat.exists():
        raise FileNotFoundError(f"Base input file not found: {base_dat}")
    if not xgenray.exists():
        raise FileNotFoundError(f"GENRAY executable not found: {xgenray}")

    dat_text = base_dat.read_text(encoding="utf-8", errors="ignore")
    eq_name = parse_eqdskin_from_dat(dat_text)
    if eq_name:
        src_eq = base_dat.parent / eq_name
        dst_eq = run_dir / eq_name
        if src_eq.exists() and not dst_eq.exists():
            shutil.copy2(src_eq, dst_eq)

    patched = patch_namelist_text(dat_text, updates)
    target_name = "genray.in" if base_dat.name == "genray.in" else "genray.dat"
    (run_dir / target_name).write_text(patched, encoding="utf-8")

    nc_out = run_dir / "genray.nc"
    if nc_out.exists():
        nc_out.unlink()

    total_nfreq = int(updates.get("emission", {}).get("nfreq", 1))
    start_t = time.monotonic()
    last_activity_t = start_t
    effective_timeout = float(timeout_sec) if timeout_sec > 0 else float("inf")
    done_ifreqs = 0

    proc = subprocess.Popen(
        [str(xgenray)],
        cwd=str(run_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )

    log_lines: List[str] = []
    timed_out_msg: Optional[str] = None
    aborted = False

    def _watchdog() -> None:
        nonlocal timed_out_msg, aborted
        while proc.poll() is None:
            now = time.monotonic()
            if stop_event is not None and stop_event.is_set():
                aborted = True
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except Exception:
                    proc.kill()
                return
            elapsed = now - start_t
            stalled = now - last_activity_t
            if elapsed > effective_timeout:
                timed_out_msg = f"Total timeout exceeded ({elapsed:.0f}s > {effective_timeout:.0f}s)."
                proc.kill()
                return
            if stall_timeout_sec > 0 and stalled > stall_timeout_sec:
                timed_out_msg = f"No output/progress for {stalled:.0f}s (stall timeout={stall_timeout_sec}s)."
                proc.kill()
                return
            time.sleep(0.5)

    wd_thread = threading.Thread(target=_watchdog, daemon=True)
    wd_thread.start()

    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            now = time.monotonic()
            last_activity_t = now
            log_lines.append(line)

            m_done = _IFREQ_DONE_PAT.search(line)
            m_start = _IFREQ_PROGRESS_PAT.search(line)
            if m_done:
                done_ifreqs = max(done_ifreqs, int(m_done.group(1)))
                elapsed = now - start_t
                avg_per = elapsed / max(1, done_ifreqs)
                eta = avg_per * max(0, total_nfreq - done_ifreqs)
                if adaptive_timeout and timeout_sec > 0:
                    needed = elapsed + eta * 1.6 + 60.0
                    if needed > effective_timeout:
                        effective_timeout = needed
                if on_progress:
                    on_progress(done_ifreqs, total_nfreq, elapsed, eta)
                if on_log_line:
                    on_log_line(f"  [Progress] Completed freq {done_ifreqs}/{total_nfreq} (elapsed {elapsed:.1f}s, ETA {eta:.1f}s)\n")
            elif m_start:
                cur_f = int(m_start.group(1))
                elapsed = now - start_t
                if on_log_line:
                    on_log_line(f"  [GENRAY] Tracing freq {cur_f}/{total_nfreq} (elapsed {elapsed:.1f}s)...\n")
            elif on_log_line and any(kw in line for kw in ("ERROR", "STOP", "CPU TOTAL", "Normal end")) and ("rside1/" not in line):
                on_log_line(line)
    finally:
        proc.wait()
        wd_thread.join(timeout=2.0)

    log_text = "".join(log_lines)
    (run_dir / "run.log").write_text(log_text, encoding="utf-8")

    if aborted:
        raise RuntimeError("Execution aborted by user.")
    if timed_out_msg:
        raise TimeoutError(timed_out_msg)
    if proc.returncode != 0 or not nc_out.exists():
        tail = "\n".join(log_text.splitlines()[-30:])
        raise RuntimeError(f"xgenray failed (code={proc.returncode}). Log tail:\n{tail}")

    if on_progress:
        on_progress(total_nfreq, total_nfreq, time.monotonic() - start_t, 0.0)
    return nc_out, log_text


def merge_genray_nc_chunks(chunk_nc_paths: Sequence[Path], out_nc_path: Path) -> Path:
    """
    Merge multiple GENRAY NetCDF outputs (from parallel frequency-split chunks)
    into a single standard-compatible genray.nc file using scipy.io.netcdf_file.
    """
    from scipy.io import netcdf_file

    dicts = [_read_netcdf_dict(p) for p in chunk_nc_paths]
    if not dicts:
        raise ValueError("No NetCDF chunks to merge.")
    if len(dicts) == 1:
        shutil.copy2(chunk_nc_paths[0], out_nc_path)
        return out_nc_path

    # Gather global dimensions across chunks
    total_nfreq = sum(int(np.asarray(d["wfreq_nc"]).size) for d in dicts)
    max_nelt = max(int(np.asarray(d["wr_em_nc"]).shape[1]) for d in dicts)
    nray_em = int(np.asarray(dicts[0]["wr0_em_nc"]).shape[1]) if np.asarray(dicts[0]["wr0_em_nc"]).ndim == 2 else 1

    def _cat_1d_freq(key: str, dtype: Any = np.float64) -> Optional[np.ndarray]:
        if key not in dicts[0]:
            return None
        return np.concatenate([np.asarray(d[key], dtype=dtype).reshape(-1) for d in dicts], axis=0)

    def _cat_2d_freq_ray(key: str, dtype: Any = np.float64) -> Optional[np.ndarray]:
        if key not in dicts[0]:
            return None
        arrs = []
        for d in dicts:
            a = np.asarray(d[key], dtype=dtype)
            nf_i = int(np.asarray(d["wfreq_nc"]).size)
            if a.ndim == 1:
                a = a.reshape(nf_i, 1)
            elif a.shape[0] != nf_i and a.shape[1] == nf_i:
                a = a.T
            arrs.append(a)
        return np.concatenate(arrs, axis=0)

    def _cat_2d_freq_elt(key: str, dtype: Any = np.float64) -> Optional[np.ndarray]:
        if key not in dicts[0]:
            return None
        padded = []
        for d in dicts:
            a = np.asarray(d[key], dtype=dtype)
            nf_i, n_i = a.shape
            buf = np.zeros((nf_i, max_nelt), dtype=dtype)
            buf[:, :n_i] = a
            padded.append(buf)
        return np.concatenate(padded, axis=0)

    ref = dicts[0]
    out_nc_path.parent.mkdir(parents=True, exist_ok=True)
    with netcdf_file(str(out_nc_path), "w") as ds:
        # Core dimensions
        ds.createDimension("nfreq", total_nfreq)
        ds.createDimension("neltmax_emis", max_nelt)
        ds.createDimension("nray_emission", nray_em)
        ds.createDimension("nrays", nray_em)

        # Equilibrium & profile metadata from first chunk
        if "eqdsk_r" in ref and "eqdsk_z" in ref and "eqdsk_psi" in ref:
            eq_r = np.asarray(ref["eqdsk_r"], dtype=np.float64)
            eq_z = np.asarray(ref["eqdsk_z"], dtype=np.float64)
            eq_psi = np.asarray(ref["eqdsk_psi"], dtype=np.float64)
            ds.createDimension("eq_r", len(eq_r))
            ds.createDimension("eq_z", len(eq_z))
            ds.createVariable("eqdsk_r", "d", ("eq_r",))[:] = eq_r
            ds.createVariable("eqdsk_z", "d", ("eq_z",))[:] = eq_z
            if eq_psi.shape == (len(eq_z), len(eq_r)):
                ds.createVariable("eqdsk_psi", "d", ("eq_z", "eq_r"))[:] = eq_psi
            else:
                ds.createVariable("eqdsk_psi", "d", ("eq_r", "eq_z"))[:] = eq_psi

        if "eqdskin" in ref:
            eqs = np.asarray(ref["eqdskin"])
            ds.createDimension("eqdskin_len", eqs.size)
            ds.createVariable("eqdskin", "c", ("eqdskin_len",))[:] = eqs.reshape(-1)

        if "w_r_densprof_nc" in ref and "w_temp_vs_r_nc" in ref:
            rprof = np.asarray(ref["w_r_densprof_nc"], dtype=np.float64)
            tprof = np.asarray(ref["w_temp_vs_r_nc"], dtype=np.float64)
            dprof = np.asarray(ref["w_dens_vs_r_nc"], dtype=np.float64)
            ds.createDimension("nbulk", tprof.shape[0])
            ds.createDimension("nprof", len(rprof))
            ds.createVariable("w_r_densprof_nc", "d", ("nprof",))[:] = rprof
            ds.createVariable("w_temp_vs_r_nc", "d", ("nbulk", "nprof"))[:] = tprof
            ds.createVariable("w_dens_vs_r_nc", "d", ("nbulk", "nprof"))[:] = dprof

        # Scalar metadata (NumPy 2.x compatible 0-d assignment)
        def _put_scalar(vname: str, tc: str, val: Any) -> None:
            v = ds.createVariable(vname, tc, ())
            v.data[()] = val

        _put_scalar("nfreq", "i", int(total_nfreq))
        _put_scalar("freqncy0", "d", float(_scalar(ref.get("freqncy0"), np.nan)))
        _put_scalar("freq00", "d", float(_scalar(dicts[0].get("freq00"), np.nan)))
        _put_scalar("freq01", "d", float(_scalar(dicts[-1].get("freq01"), np.nan)))
        _put_scalar("wallr", "d", float(_scalar(ref.get("wallr"), np.nan)))
        _put_scalar("i_emission", "i", 1)
        if "r_starting" in ref:
            ds.createVariable("r_starting", "d", ("nrays",))[:] = np.asarray(ref["r_starting"], dtype=np.float64).reshape(-1)[:nray_em]
        if "z_starting" in ref:
            ds.createVariable("z_starting", "d", ("nrays",))[:] = np.asarray(ref["z_starting"], dtype=np.float64).reshape(-1)[:nray_em]

        # 1D (nfreq,) variables
        for k, dt in [
            ("wfreq_nc", np.float64),
            ("nrayelt_emis_nc", np.int32),
            ("waveraged_temp_rad_fr_nc", np.float64),
            ("waveraged_temp_rad_fr_wall_nc", np.float64),
        ]:
            arr = _cat_1d_freq(k, dtype=dt)
            if arr is not None:
                tc = "i" if dt == np.int32 else "d"
                ds.createVariable(k, tc, ("nfreq",))[:] = arr

        # 2D (nfreq, nray_emission) variables
        for k, dt in [
            ("wr0_em_nc", np.float64),
            ("wrho0_em_nc", np.float64),
            ("wtemp_rad_fr_nc", np.float64),
            ("wtemp_rad_fr_wall_nc", np.float64),
            ("wtemp_pl_fr_nc", np.float64),
            ("wtau_em_nc", np.float64),
            ("iray_status_nc", np.int32),
        ]:
            arr = _cat_2d_freq_ray(k, dtype=dt)
            if arr is not None:
                tc = "i" if dt == np.int32 else "d"
                ds.createVariable(k, tc, ("nfreq", "nray_emission"))[:] = arr

        # 2D (nfreq, neltmax_emis) ray profile variables
        for k in [
            "wr_em_nc",
            "wz_em_nc",
            "wsn_nc",
            "w_specific_intensity_nc",
            "win_0_nc",
            "wal_emis_nc",
            "wj_emis_nc",
            "wtaun_em_nc",
            "wtemp_em_nc",
            "wtemp_rad_em_nc",
        ]:
            arr = _cat_2d_freq_elt(k, dtype=np.float64)
            if arr is not None:
                ds.createVariable(k, "d", ("nfreq", "neltmax_emis"))[:] = arr

    return out_nc_path


def run_genray_parallel(
    base_dat_path: str | Path,
    xgenray_bin: str | Path,
    out_dir: str | Path,
    updates: Dict[str, Dict[str, Any]],
    n_workers: int = 1,
    timeout_sec: int = 1800,
    adaptive_timeout: bool = True,
    stall_timeout_sec: int = 300,
    on_log_line: Optional[Callable[[str], None]] = None,
    on_progress: Optional[Callable[[int, int, float, float], None]] = None,
    stop_event: Optional[threading.Event] = None,
) -> Tuple[Path, str]:
    """
    Execute GENRAY in parallel by splitting the frequency grid across `n_workers`
    independent processes, then merging all chunks into a single standard `genray.nc`.
    Falls back automatically to single-process execution when n_workers <= 1 or nfreq < 4.
    """
    em = updates.get("emission", {})
    total_nfreq = int(em.get("nfreq", 1))
    freq00 = em.get("freq00")
    freq01 = em.get("freq01")

    if n_workers <= 1 or total_nfreq < 4 or freq00 is None or freq01 is None:
        return run_genray_case(
            base_dat_path,
            xgenray_bin,
            out_dir,
            updates,
            timeout_sec=timeout_sec,
            adaptive_timeout=adaptive_timeout,
            stall_timeout_sec=stall_timeout_sec,
            on_log_line=on_log_line,
            on_progress=on_progress,
            stop_event=stop_event,
        )

    run_dir = Path(out_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    # Copy eqdsk and patched master genray.dat to run_dir for record keeping & LCFS loading
    base_dat = Path(base_dat_path).resolve()
    dat_text = base_dat.read_text(encoding="utf-8", errors="ignore")
    eq_name = parse_eqdskin_from_dat(dat_text)
    if eq_name:
        src_eq = base_dat.parent / eq_name
        dst_eq = run_dir / eq_name
        if src_eq.exists() and not dst_eq.exists():
            shutil.copy2(src_eq, dst_eq)
    (run_dir / "genray.dat").write_text(patch_namelist_text(dat_text, updates), encoding="utf-8")

    # Split grid into contiguous chunks of >= 2 points each (GENRAY uses nfreq>=2 for freq00..freq01)
    effective_workers = min(int(n_workers), total_nfreq // 2)
    grid = np.linspace(float(freq00), float(freq01), total_nfreq)
    chunks = np.array_split(grid, effective_workers)
    # Guarantee every chunk has at least 2 frequencies
    chunks = [c for c in chunks if len(c) >= 2]
    effective_workers = len(chunks)

    start_t = time.monotonic()
    progress_lock = threading.Lock()
    chunk_done = [0] * effective_workers

    if on_log_line:
        on_log_line(
            f"[Parallel] Splitting {total_nfreq} frequencies across {effective_workers} workers "
            f"({[len(c) for c in chunks]} pts/worker)...\n"
        )

    def _run_chunk(ci: int, f_arr: np.ndarray) -> Tuple[int, Path, str]:
        sub_updates = {sec: dict(kv) for sec, kv in updates.items()}
        sub_updates["emission"]["nfreq"] = len(f_arr)
        sub_updates["emission"]["freq00"] = float(f_arr[0])
        sub_updates["emission"]["freq01"] = float(f_arr[-1])
        sub_dir = run_dir / f"_chunk_{ci}"

        def _cb_prog(done_i: int, _tot_i: int, _el: float, _eta: float) -> None:
            with progress_lock:
                chunk_done[ci] = done_i
                tot_done = sum(chunk_done)
                el = time.monotonic() - start_t
                eta = (el / max(1, tot_done)) * max(0, total_nfreq - tot_done)
            if on_progress:
                on_progress(tot_done, total_nfreq, el, eta)

        def _cb_log(line: str) -> None:
            if on_log_line:
                on_log_line(f"[W{ci + 1}] {line}")

        nc_c, lg_c = run_genray_case(
            base_dat,
            xgenray_bin,
            sub_dir,
            sub_updates,
            timeout_sec=timeout_sec,
            adaptive_timeout=adaptive_timeout,
            stall_timeout_sec=stall_timeout_sec,
            on_log_line=_cb_log,
            on_progress=_cb_prog,
            stop_event=stop_event,
        )
        return ci, nc_c, lg_c

    chunk_results: Dict[int, Path] = {}
    combined_logs: List[str] = []
    with ThreadPoolExecutor(max_workers=effective_workers) as pool:
        futs = [pool.submit(_run_chunk, ci, f_arr) for ci, f_arr in enumerate(chunks)]
        for fut in as_completed(futs):
            ci, nc_c, lg_c = fut.result()
            chunk_results[ci] = nc_c
            combined_logs.append(f"=== Worker {ci + 1} ===\n" + "\n".join(lg_c.splitlines()[-25:]))

    ordered_ncs = [chunk_results[i] for i in range(effective_workers)]
    out_nc = run_dir / "genray.nc"
    merge_genray_nc_chunks(ordered_ncs, out_nc)

    # Clean up temporary chunk folders
    for ci in range(effective_workers):
        shutil.rmtree(run_dir / f"_chunk_{ci}", ignore_errors=True)

    total_el = time.monotonic() - start_t
    summary_log = f"[Parallel] Merged {effective_workers} chunks into {out_nc.name} in {total_el:.1f}s.\n" + "\n".join(combined_logs)
    (run_dir / "run.log").write_text(summary_log, encoding="utf-8")
    if on_log_line:
        on_log_line(f"[Parallel] Done! Merged {total_nfreq} frequencies in {total_el:.1f}s.\n")
    if on_progress:
        on_progress(total_nfreq, total_nfreq, total_el, 0.0)
    return out_nc, summary_log
