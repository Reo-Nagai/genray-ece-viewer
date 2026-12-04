"""
Core analysis, NetCDF parser, g-eqdsk/genray.dat wall reader, cutoff/refractive-index
diagnostics, exact & relativistic f_ce models, and interleaved-parallel GENRAY runner
for Tokamak ECE & reflectometry simulations.

Key protections & features:
- Crash-proof NetCDF loading (handles 0-byte, corrupt, empty nfreq=0, NaN/Inf, negative tau).
- Atomic NetCDF output saving (failed runs never leave corrupt genray.nc behind).
- Interleaved (strided) parallel frequency splitting for balanced load across workers.
- Exact B(R,Z) resonance from wdye_nc + relativistic gamma(Te) theoretical band.
- Automatic detection of GENRAY netcdfr3d.f:5631 typo (cnr=wcnz_em) + analytical N_perp^2 / N_par.
- 4-source vacuum vessel wall loading: genray.nc -> genray.dat (&tokamak) -> g-eqdsk -> CSV.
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


# Physical constants
ME_C2_KEV = 510.99895  # Electron rest energy m_e * c^2 [keV]
FPE_COEFF_GHZ_PER_SQRT_1E19 = 28.3976  # f_pe [GHz] = 8.9787e-3 * sqrt(n_e [m^-3]) = 28.3976 * sqrt(n_e [1e19 m^-3])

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

# Full official GENRAY dispersion (id: 1..15) and absorption (iabsorp: 1..12) tables
GENRAY_ID_OPTIONS: List[Tuple[int, str]] = [
    (1, "1: Cold polynomial (AN^4+BN^2+C=0)"),
    (2, "2: Cold quadratic (Appleton-like, default cold)"),
    (3, "3: Cold Appleton-Hartree"),
    (4, "4: Relativistic Mazzucato (Hermitian)"),
    (5, "5: Relativistic Mazzucato (Total)"),
    (6, "6: Hot non-relativistic (Forest, Hermitian)"),
    (7, "7: Relativistic Shkarofsky"),
    (8, "8: Ono fast-wave dispersion"),
    (9, "9: Hot non-relativistic full tensor (Bernstein-Friedland)"),
    (10, "10: Westerhof-Tokman + Mazzucato relativistic"),
    (11, "11: Nelson-Melby relativistic Re(Det)"),
    (12, "12: Westerhof-Tokman + Nelson-Melby relativistic"),
    (13, "13: Westerhof-Tokman + Hot non-relativistic"),
    (14, "14: Abhay Ram Trubnikov relativistic"),
    (15, "15: Westerhof-Tokman + Abhay Ram relativistic"),
]

GENRAY_IABSORP_OPTIONS: List[Tuple[int, str]] = [
    (1, "1: EC Mazzucato relativistic (ki/kr<<1)"),
    (2, "2: LH wave absorption"),
    (3, "3: FW Chiu thermal correction"),
    (4, "4: Forest hot non-relativistic"),
    (5, "5: EC/EBW Shkarofsky relativistic"),
    (6, "6: Forest Herm + Relativistic Anti-Herm"),
    (7, "7: Cold Herm + Full Relativistic Anti-Herm"),
    (8, "8: Westerhof-Tokman projection (id=10,12,13)"),
    (9, "9: Stix hot dispersion Im(k_perp)"),
    (10, "10: Relativistic anti-Herm (alt)"),
    (11, "11: Nelson-Melby anti-Herm"),
    (12, "12: Nelson-Melby / Abhay Ram self-consistent"),
]

DEFAULT_ALLOWED_STATUSES = (2, 3, 4)


@dataclass
class FrequencyPoint:
    ifreq: int
    freq_ghz: float
    iray_status: int
    status_ok: bool
    status_label: str
    r_peak_m: float
    z_peak_m: float
    r_peak_genray_m: float
    rho_peak: float
    rho_signed_peak: float
    rho_fwhm_lo: float
    rho_fwhm_hi: float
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
    # Ray profile arrays along this frequency's central ray
    r_ray_m: np.ndarray
    z_ray_m: np.ndarray
    phi_ray_rad: np.ndarray
    s_ray_cm: np.ndarray
    spec_intensity: np.ndarray
    alpha_cm_inv: np.ndarray
    j_emis: np.ndarray
    tau_along_ray: np.ndarray
    te_along_ray_kev: np.ndarray
    trad_along_ray_kev: np.ndarray
    wdye_along_ray: np.ndarray       # omega / omega_ce along ray (exact B(R,Z,phi))
    wnray_along_ray: np.ndarray      # ray refractive index N_ray
    wcnpar_raw: np.ndarray           # raw wcnpar_em_nc from genray.nc (may suffer netcdfr3d.f:5631 bug)
    wcnper_raw: np.ndarray           # raw wcnper_em_nc from genray.nc (may suffer netcdfr3d.f:5631 bug)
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
    wall_source: str = ""
    # Plasma profiles (both rho-based and equatorial R-based)
    rho_bin: Optional[np.ndarray] = None
    prof_te_rho_kev: Optional[np.ndarray] = None
    prof_ne_rho_1e19: Optional[np.ndarray] = None
    prof_r_m: Optional[np.ndarray] = None
    prof_te_r_kev: Optional[np.ndarray] = None
    prof_ne_r_1e19: Optional[np.ndarray] = None
    prof_zeff_r: Optional[np.ndarray] = None
    # Diagnostic flags
    cnper_bug_detected: bool = False
    warnings: List[str] = field(default_factory=list)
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
    """Evaluate quality filter with explicit rejection reason."""
    allowed = set(int(s) for s in allowed_statuses)
    if p.iray_status not in allowed:
        return False, f"NG (st={p.iray_status})"
    if (not np.isfinite(p.r_peak_m)) or (not np.isfinite(p.ymax)) or (p.ymax <= 0.0):
        return False, "NG (no emission)"
    if (not np.isfinite(p.tau)) or (p.tau < min_tau):
        return False, f"NG (tau<{min_tau:g})"
    return True, "OK"


def _read_netcdf_dict(nc_path: str | Path) -> Dict[str, np.ndarray]:
    """Read NetCDF variables safely (handles 0-byte/corrupt files cleanly)."""
    p = Path(nc_path)
    if not p.exists() or p.stat().st_size < 32:
        raise ValueError(f"Empty or truncated NetCDF file ({p.stat().st_size if p.exists() else 0} bytes): {p.name}")

    data: Dict[str, np.ndarray] = {}
    last_err: Optional[Exception] = None
    try:
        from scipy.io import netcdf_file

        with netcdf_file(str(p), "r", mmap=False) as ds:
            for key, var in ds.variables.items():
                data[key] = np.array(var.data, copy=True)
        return data
    except Exception as exc:
        last_err = exc

    try:
        from netCDF4 import Dataset  # type: ignore

        with Dataset(str(p), "r") as ds:
            for key, var in ds.variables.items():
                data[key] = np.array(var[:], copy=True)
        return data
    except Exception as exc:
        raise ValueError(f"Failed to read NetCDF '{p.name}': {last_err or exc}") from exc


def _scalar(arr: Optional[np.ndarray], default: float = np.nan) -> float:
    if arr is None:
        return default
    a = np.asarray(arr)
    if a.size == 0:
        return default
    val = float(a.reshape(-1)[0])
    return val if np.isfinite(val) else default


def _decode_char_array(arr: Optional[np.ndarray]) -> str:
    if arr is None:
        return ""
    a = np.asarray(arr)
    if a.dtype.kind in ("S", "U"):
        parts = [x.decode("utf-8", errors="ignore") if isinstance(x, (bytes, bytearray)) else str(x) for x in a.reshape(-1)]
        return "".join(parts).strip().strip("\x00").strip()
    return ""


def _sanitize_array(arr: np.ndarray, non_negative: bool = False) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    a = np.where(np.isfinite(a), a, np.nan)
    if non_negative:
        a = np.where(np.isfinite(a), np.maximum(a, 0.0), 0.0)
    return a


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


def _normalize_ne_to_1e19_m3(arr: np.ndarray) -> np.ndarray:
    """
    Normalize electron density array to [10^19 m^-3].
    - GENRAY `densprof` is in [cm^-3] (typically 1e12 .. 1e15) -> divide by 1e13.
    - GENRAY `w_dens_vs_r_nc` is in [m^-3] (typically 1e18 .. 1e21) -> divide by 1e19.
    """
    a = _sanitize_array(arr, non_negative=True)
    finite = a[np.isfinite(a) & (a > 0)]
    if finite.size == 0:
        return a
    med = float(np.median(finite))
    if med > 1e16:
        return a / 1e19  # m^-3 -> 10^19 m^-3
    if med > 1e10:
        return a / 1e13  # cm^-3 -> 10^19 m^-3
    return a


def _orient_psi_zr(
    eq_r_m: Optional[np.ndarray],
    eq_z_m: Optional[np.ndarray],
    eq_psi: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """Keep GENRAY eqdsk_psi in (nz, nr) order without transposing square grids."""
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


def parse_wall_from_genray_dat(dat_path: str | Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Extract vacuum vessel / chamber wall coordinates (r_wall, z_wall) from `&tokamak`
    section in genray.dat / genray.in if present.
    Supports both array-list form `r_wall = 4.1, 4.2, ...` and indexed form `r_wall(1)=...`.
    """
    p = Path(dat_path)
    if not p.exists() or not p.is_file():
        return None, None
    try:
        text = p.read_text(encoding="utf-8", errors="ignore")
        m_sec = re.search(r"^\s*&tokamak\b(.*?)^\s*(?:&end\b|/)", text, flags=re.IGNORECASE | re.MULTILINE | re.DOTALL)
        if not m_sec:
            return None, None
        sec = m_sec.group(1)
        # Strip Fortran comments
        clean_lines = [ln.split("!", 1)[0] for ln in sec.splitlines()]
        clean = "\n".join(clean_lines)

        float_pat = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][+-]?\d+)?")

        def _extract_array(varname: str) -> Optional[np.ndarray]:
            # 1) Indexed assignments: r_wall(1)=..., r_wall(2)=...
            idx_matches = re.findall(
                rf"\b{varname}\s*\(\s*(\d+)\s*\)\s*=\s*([+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][+-]?\d+)?)",
                clean,
                flags=re.IGNORECASE,
            )
            if len(idx_matches) >= 3:
                pairs = sorted((int(i), float(v.replace("d", "e").replace("D", "e"))) for i, v in idx_matches)
                return np.array([v for _, v in pairs], dtype=float)

            # 2) Contiguous list assignment: r_wall = v1, v2, v3, ... (possibly multi-line until next var=)
            m_list = re.search(
                rf"\b{varname}\s*=\s*(.*?)(?=\b[a-zA-Z_][a-zA-Z0-9_()]*\s*=|\Z)",
                clean,
                flags=re.IGNORECASE | re.DOTALL,
            )
            if m_list:
                nums = float_pat.findall(m_list.group(1))
                if len(nums) >= 3:
                    return np.array([float(x.replace("d", "e").replace("D", "e")) for x in nums], dtype=float)
            return None

        rw = _extract_array("r_wall")
        zw = _extract_array("z_wall")
        if rw is not None and zw is not None and len(rw) >= 3 and len(zw) >= 3:
            n = min(len(rw), len(zw))
            rw_m = _normalize_length_to_m(rw[:n])
            zw_m = _normalize_length_to_m(zw[:n], ref_max_m=float(np.max(rw_m)))
            return rw_m, zw_m
    except Exception:
        return None, None
    return None, None


def parse_wall_csv(csv_path: str | Path) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Parse an external 2-column (R, Z) CSV or whitespace-delimited text file for vessel wall."""
    p = Path(csv_path)
    if not p.exists() or not p.is_file():
        return None, None
    try:
        rs: List[float] = []
        zs: List[float] = []
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = ln.strip()
            if not s or s.startswith("#") or s.startswith("!"):
                continue
            parts = [x for x in re.split(r"[,\s;]+", s) if x]
            if len(parts) < 2:
                continue
            try:
                r_v = float(parts[0].replace("d", "e").replace("D", "e"))
                z_v = float(parts[1].replace("d", "e").replace("D", "e"))
                if np.isfinite(r_v) and np.isfinite(z_v):
                    rs.append(r_v)
                    zs.append(z_v)
            except ValueError:
                continue
        if len(rs) >= 3:
            rw = _normalize_length_to_m(np.array(rs, dtype=float))
            zw = _normalize_length_to_m(np.array(zs, dtype=float), ref_max_m=float(np.max(rw)))
            return rw, zw
    except Exception:
        return None, None
    return None, None


def parse_geqdsk(eqdsk_path: str | Path) -> Optional[GEqdskGeometry]:
    """Parse standard EFIT / GENRAY g-eqdsk file for axis, psi bounds, LCFS, and limiter/wall."""
    p = Path(eqdsk_path)
    if not p.exists() or not p.is_file():
        return None
    try:
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(lines) < 10:
            return None

        header_tail = lines[0][48:] if len(lines[0]) >= 52 else lines[0]
        ints = re.findall(r"-?\d+", header_tail)
        if len(ints) >= 2:
            nr = int(ints[-2])
            nz = int(ints[-1])
        else:
            nr = int(lines[0][52:56])
            nz = int(lines[0][56:60])

        body_lines: List[str] = []
        for ln in lines[1:]:
            if ln.lstrip().startswith("&"):
                break
            body_lines.append(ln)

        float_pat = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eEdD][+-]?\d+)?")
        tokens: List[str] = []
        idx_line = 0
        needed_floats = 20 + 4 * nr + nr * nz + nr
        while idx_line < len(body_lines) and len(tokens) < needed_floats:
            tokens.extend(float_pat.findall(body_lines[idx_line]))
            idx_line += 1

        if len(tokens) < needed_floats:
            return None

        vals = [float(t.replace("D", "E").replace("d", "e")) for t in tokens[:needed_floats]]
        raxis, zaxis, psimag, psilim = vals[5], vals[6], vals[7], vals[8]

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
    candidates: List[Path] = []
    if eqdskin_name:
        eq_p = Path(eqdskin_name)
        if eq_p.is_absolute():
            candidates.append(eq_p)
        else:
            for base in (nc_path.parent, nc_path.parent.parent, nc_path.parent.parent.parent):
                candidates.append(base / eqdskin_name)
                candidates.append(base / eq_p.name)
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
    if eq_r_m is None or eq_z_m is None or psi_zr is None:
        return fallback_r_m, 0.0
    try:
        nz, nr = psi_zr.shape
        r0, r1 = int(0.25 * nr), int(0.75 * nr)
        z0, z1 = int(0.25 * nz), int(0.75 * nz)
        sub = psi_zr[z0:z1, r0:r1]
        if sub.size == 0 or not np.any(np.isfinite(sub)):
            return fallback_r_m, 0.0
        edge_med = float(np.nanmedian(np.concatenate([psi_zr[0, :], psi_zr[-1, :], psi_zr[:, 0], psi_zr[:, -1]])))
        sub_min = float(np.nanmin(sub))
        sub_max = float(np.nanmax(sub))
        if abs(sub_min - edge_med) >= abs(sub_max - edge_med):
            iz, ir = np.unravel_index(int(np.nanargmin(sub)), sub.shape)
        else:
            iz, ir = np.unravel_index(int(np.nanargmax(sub)), sub.shape)
        return float(eq_r_m[r0 + ir]), float(eq_z_m[z0 + iz])
    except Exception:
        return fallback_r_m, 0.0


def compute_peak_and_fwhm(
    r_m: np.ndarray,
    intensity: np.ndarray,
    secondary_threshold: float = 0.20,
) -> Tuple[float, float, float, bool, Optional[float], float, float, int]:
    """Compute main peak R, asymmetric half-max bounds, multimodal flag, and imax index."""
    r = np.asarray(r_m, dtype=float)
    y = np.asarray(intensity, dtype=float)
    if r.size < 3 or y.size != r.size:
        return np.nan, np.nan, np.nan, False, None, 0.0, 0.0, -1

    y_clean = np.where(np.isfinite(r) & np.isfinite(y), np.maximum(y, 0.0), -1.0)
    imax = int(np.argmax(y_clean))
    ymax = float(y_clean[imax])
    if ymax <= 0.0 or not np.isfinite(r[imax]):
        return np.nan, np.nan, np.nan, False, None, 0.0, 0.0, -1

    r_peak = float(r[imax])
    half = 0.5 * ymax
    y_pos = np.maximum(y_clean, 0.0)

    r_left_cross = float(r[0]) if np.isfinite(r[0]) else r_peak
    i_left_bound = 0
    for j in range(imax, 0, -1):
        if y_pos[j] >= half and y_pos[j - 1] < half and np.isfinite(r[j]) and np.isfinite(r[j - 1]):
            denom = y_pos[j] - y_pos[j - 1]
            frac = (half - y_pos[j - 1]) / denom if denom != 0 else 0.5
            r_left_cross = float(r[j - 1] + frac * (r[j] - r[j - 1]))
            i_left_bound = j - 1
            break

    r_right_cross = float(r[-1]) if np.isfinite(r[-1]) else r_peak
    i_right_bound = len(r) - 1
    for j in range(imax, len(r) - 1):
        if y_pos[j] >= half and y_pos[j + 1] < half and np.isfinite(r[j]) and np.isfinite(r[j + 1]):
            denom = y_pos[j] - y_pos[j + 1]
            frac = (y_pos[j] - half) / denom if denom != 0 else 0.5
            r_right_cross = float(r[j] + frac * (r[j + 1] - r[j]))
            i_right_bound = j + 1
            break

    r_lo = min(r_left_cross, r_right_cross)
    r_hi = max(r_left_cross, r_right_cross)

    multimodal = False
    secondary_r: Optional[float] = None
    secondary_ratio = 0.0

    outside_mask = np.ones(len(y_pos), dtype=bool)
    outside_mask[max(0, i_left_bound) : min(len(y_pos), i_right_bound + 1)] = False
    local_max_indices: List[int] = []
    for j in range(1, len(y_pos) - 1):
        if outside_mask[j] and (y_pos[j] > y_pos[j - 1]) and (y_pos[j] >= y_pos[j + 1]):
            lo_idx, hi_idx = (j, imax) if j < imax else (imax, j)
            valley = float(np.min(y_pos[lo_idx : hi_idx + 1]))
            if valley < 0.7 * min(y_pos[j], ymax):
                local_max_indices.append(j)

    if local_max_indices:
        j_sec = max(local_max_indices, key=lambda idx: float(y_pos[idx]))
        ratio = float(y_pos[j_sec] / ymax)
        secondary_ratio = ratio
        if ratio >= secondary_threshold and np.isfinite(r[j_sec]):
            multimodal = True
            secondary_r = float(r[j_sec])

    return r_peak, r_lo, r_hi, multimodal, secondary_r, secondary_ratio, ymax, imax


def _interp_rho_at_rz(
    r_val: float,
    z_val: float,
    eq_r_m: Optional[np.ndarray],
    eq_z_m: Optional[np.ndarray],
    psi_zr: Optional[np.ndarray],
    psimag: Optional[float],
    psilim: Optional[float],
) -> float:
    """Estimate normalized poloidal flux radius sqrt((psi-psimag)/(psilim-psimag)) at (R,Z)."""
    if (
        eq_r_m is None
        or eq_z_m is None
        or psi_zr is None
        or psimag is None
        or psilim is None
        or abs(psilim - psimag) < 1e-12
        or not (np.isfinite(r_val) and np.isfinite(z_val))
    ):
        return np.nan
    ir = int(np.argmin(np.abs(eq_r_m - r_val)))
    iz = int(np.argmin(np.abs(eq_z_m - z_val)))
    psi_val = float(psi_zr[iz, ir])
    psi_norm = (psi_val - psimag) / (psilim - psimag)
    if psi_norm < 0.0:
        return 0.0
    return float(np.sqrt(psi_norm))


def load_ece_case(
    nc_path: str | Path,
    name: Optional[str] = None,
    allowed_statuses: Sequence[int] = DEFAULT_ALLOWED_STATUSES,
    eqdsk_override_path: Optional[str | Path] = None,
    wall_override_path: Optional[str | Path] = None,
) -> ECECaseResult:
    """Load a GENRAY NetCDF output file safely with full ECE, profile, and geometry diagnostics."""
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
    freqs = _sanitize_array(np.asarray(raw["wfreq_nc"], dtype=float).reshape(-1))
    nfreq = len(freqs)
    if nfreq == 0:
        raise ValueError(f"'{p.name}' has nfreq=0 (empty emission output).")

    # GENRAY leaves wfreq_nc[i] = 0.0 for rays that fail at launch (iray_status = -1).
    # Reconstruct those missing frequencies from the uniform sweep grid (freq00..freq01)*freqncy0.
    f_ce0_sc = _scalar(raw.get("freqncy0"), np.nan)
    f00_sc = _scalar(raw.get("freq00"), np.nan)
    f01_sc = _scalar(raw.get("freq01"), np.nan)
    if nfreq >= 1 and np.isfinite(f_ce0_sc) and np.isfinite(f00_sc) and np.isfinite(f01_sc) and f_ce0_sc > 0:
        expected_grid = np.linspace(f00_sc * f_ce0_sc, f01_sc * f_ce0_sc, nfreq)
        bad_f = (~np.isfinite(freqs)) | (freqs <= 0.0)
        if np.any(bad_f):
            freqs = np.where(bad_f, expected_grid, freqs)

    nelts = np.asarray(raw.get("nrayelt_emis_nc", np.zeros(nfreq, dtype=int)), dtype=int).reshape(-1)

    wr_all = _sanitize_array(np.asarray(raw["wr_em_nc"], dtype=float))
    wz_all = _sanitize_array(np.asarray(raw["wz_em_nc"], dtype=float))
    wphi_all = _sanitize_array(np.asarray(raw.get("wphi_em_nc", np.zeros_like(wr_all)), dtype=float))
    wsn_all = _sanitize_array(np.asarray(raw.get("wsn_nc", np.zeros_like(wr_all)), dtype=float))
    spec_all = _sanitize_array(np.asarray(raw["w_specific_intensity_nc"], dtype=float), non_negative=True)
    al_all = _sanitize_array(np.asarray(raw.get("wal_emis_nc", np.zeros_like(wr_all)), dtype=float))
    j_all = _sanitize_array(np.asarray(raw.get("wj_emis_nc", np.zeros_like(wr_all)), dtype=float), non_negative=True)
    taun_all = _sanitize_array(np.asarray(raw.get("wtaun_em_nc", np.zeros_like(wr_all)), dtype=float), non_negative=True)
    te_all = _sanitize_array(np.asarray(raw.get("wtemp_em_nc", np.zeros_like(wr_all)), dtype=float), non_negative=True)
    trad_ray_all = _sanitize_array(np.asarray(raw.get("wtemp_rad_em_nc", np.zeros_like(wr_all)), dtype=float), non_negative=True)
    wdye_all = _sanitize_array(np.asarray(raw.get("wdye_nc", np.full_like(wr_all, np.nan)), dtype=float))
    wnray_all = _sanitize_array(np.asarray(raw.get("wnray_nc", np.full_like(wr_all, np.nan)), dtype=float))
    wcnpar_all = _sanitize_array(np.asarray(raw.get("wcnpar_em_nc", np.full_like(wr_all, np.nan)), dtype=float))
    wcnper_all = _sanitize_array(np.asarray(raw.get("wcnper_em_nc", np.full_like(wr_all, np.nan)), dtype=float))

    wr0_all = _sanitize_array(np.asarray(raw.get("wr0_em_nc", np.full((nfreq, 1), np.nan)), dtype=float))
    wrho0_all = _sanitize_array(np.asarray(raw.get("wrho0_em_nc", np.full((nfreq, 1), np.nan)), dtype=float))
    trad_fr_all = _sanitize_array(np.asarray(raw.get("wtemp_rad_fr_nc", np.full((nfreq, 1), np.nan)), dtype=float), non_negative=True)
    trad_wall_all = _sanitize_array(np.asarray(raw.get("wtemp_rad_fr_wall_nc", np.full((nfreq, 1), np.nan)), dtype=float), non_negative=True)
    tpl_fr_all = _sanitize_array(np.asarray(raw.get("wtemp_pl_fr_nc", np.full((nfreq, 1), np.nan)), dtype=float), non_negative=True)
    tau_fr_all = _sanitize_array(np.asarray(raw.get("wtau_em_nc", np.full((nfreq, 1), np.nan)), dtype=float), non_negative=True)
    status_all = np.asarray(raw.get("iray_status_nc", np.full((nfreq, 1), 2)), dtype=int)

    if status_all.ndim == 2 and status_all.shape[0] != nfreq and status_all.shape[1] == nfreq:
        status_all = status_all.T

    finite_r = wr_all[np.isfinite(wr_all) & (wr_all > 0)]
    ref_r_m = float(np.max(_normalize_length_to_m(finite_r))) if finite_r.size else 8.0
    wr_all_m = _normalize_length_to_m(wr_all)
    wz_all_m = _normalize_length_to_m(wz_all, ref_max_m=ref_r_m)
    wr0_all_m = _normalize_length_to_m(wr0_all)

    # Equilibrium, LCFS, and 4-source vacuum vessel wall loading
    eq_r_m = _normalize_length_to_m(raw["eqdsk_r"], ref_max_m=ref_r_m) if "eqdsk_r" in raw else None
    eq_z_m = _normalize_length_to_m(raw["eqdsk_z"], ref_max_m=ref_r_m) if "eqdsk_z" in raw else None
    psi_zr = _orient_psi_zr(eq_r_m, eq_z_m, raw.get("eqdsk_psi"))

    eqdskin_name = _decode_char_array(raw.get("eqdskin"))
    eq_file = Path(eqdsk_override_path) if eqdsk_override_path else _find_eqdsk_for_nc(p, eqdskin_name)
    geq = parse_geqdsk(eq_file) if eq_file else None

    fallback_r = float(np.nanmedian(wr_all_m[wr_all_m > 0])) if np.any(wr_all_m > 0) else 6.0
    if geq is not None and np.isfinite(geq.r_axis_m):
        r_axis_m, z_axis_m = geq.r_axis_m, geq.z_axis_m
    else:
        r_axis_m, z_axis_m = _estimate_magnetic_axis(eq_r_m, eq_z_m, psi_zr, fallback_r)

    # Match psimag/psilim to eqdsk_psi sign & offset convention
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
            sign = -1.0 if (geq.psimag != 0 and np.sign(psi_mag_val) != np.sign(geq.psimag)) else 1.0
            psi_lim_val = float(sign * geq.psilim)

    # Vacuum vessel wall priority: (0) user override CSV -> (1) genray.nc r_wall/z_wall
    # -> (2) genray.dat &tokamak r_wall/z_wall -> (3) g-eqdsk limiter polygon
    r_wall_m, z_wall_m, wall_source = None, None, ""
    if wall_override_path:
        r_wall_m, z_wall_m = parse_wall_csv(wall_override_path)
        if r_wall_m is not None:
            wall_source = f"CSV ({Path(wall_override_path).name})"
    if r_wall_m is None and "r_wall" in raw and "z_wall" in raw:
        rw_nc = _normalize_length_to_m(np.asarray(raw["r_wall"], dtype=float).reshape(-1))
        zw_nc = _normalize_length_to_m(np.asarray(raw["z_wall"], dtype=float).reshape(-1), ref_max_m=ref_r_m)
        if rw_nc.size >= 3:
            r_wall_m, z_wall_m = rw_nc, zw_nc
            wall_source = "genray.nc (r_wall/z_wall)"
    if r_wall_m is None:
        for cand_dat in (p.parent / "genray.dat", p.parent / "genray.in", p.parent.parent / "genray.dat"):
            if cand_dat.exists():
                rw_d, zw_d = parse_wall_from_genray_dat(cand_dat)
                if rw_d is not None:
                    r_wall_m, z_wall_m = rw_d, zw_d
                    wall_source = f"{cand_dat.name} (&tokamak r_wall)"
                    break
    if r_wall_m is None and geq is not None and geq.r_wall_m is not None:
        r_wall_m, z_wall_m = geq.r_wall_m, geq.z_wall_m
        wall_source = f"eqdsk ({Path(geq.path).name})"

    allowed_set = set(int(s) for s in allowed_statuses)
    points: List[FrequencyPoint] = []
    cnper_samples: List[np.ndarray] = []
    wnray_samples: List[np.ndarray] = []

    for i in range(nfreq):
        n = int(nelts[i]) if i < len(nelts) else 0
        n = max(0, min(n, wr_all_m.shape[1])) if wr_all_m.ndim == 2 else 0

        r_ray = wr_all_m[i, :n] if n > 0 else np.array([], dtype=float)
        z_ray = wz_all_m[i, :n] if n > 0 else np.array([], dtype=float)
        phi_ray = wphi_all[i, :n] if n > 0 else np.array([], dtype=float)
        s_ray = wsn_all[i, :n] if n > 0 else np.array([], dtype=float)
        spec = spec_all[i, :n] if n > 0 else np.array([], dtype=float)
        al = al_all[i, :n] if n > 0 else np.array([], dtype=float)
        je = j_all[i, :n] if n > 0 else np.array([], dtype=float)
        taun = taun_all[i, :n] if n > 0 else np.array([], dtype=float)
        te_ray = te_all[i, :n] if n > 0 else np.array([], dtype=float)
        trad_ray = trad_ray_all[i, :n] if n > 0 else np.array([], dtype=float)
        wdye = wdye_all[i, :n] if n > 0 else np.array([], dtype=float)
        wnray = wnray_all[i, :n] if n > 0 else np.array([], dtype=float)
        wcnpar = wcnpar_all[i, :n] if n > 0 else np.array([], dtype=float)
        wcnper = wcnper_all[i, :n] if n > 0 else np.array([], dtype=float)

        m_cp = np.isfinite(wcnper) & (np.abs(wcnper) > 0)
        if np.any(m_cp):
            cnper_samples.append(np.abs(wcnper[m_cp]))
        m_nr = np.isfinite(wnray) & (np.abs(wnray) > 0)
        if np.any(m_nr):
            wnray_samples.append(np.abs(wnray[m_nr]))

        st = int(status_all[i, 0]) if status_all.ndim == 2 else int(status_all[i])
        st_ja, _ = RAY_STATUS_DESCRIPTIONS.get(st, (f"不明ステータス({st})", f"Unknown ({st})"))

        r_peak, r_lo, r_hi, multimodal, sec_r, sec_ratio, ymax, imax = compute_peak_and_fwhm(r_ray, spec)
        z_peak = float(z_ray[imax]) if (imax >= 0 and imax < len(z_ray)) else np.nan
        fwhm = (r_hi - r_lo) if (np.isfinite(r_hi) and np.isfinite(r_lo)) else np.nan
        err_minus = (r_peak - r_lo) if (np.isfinite(r_peak) and np.isfinite(r_lo)) else np.nan
        err_plus = (r_hi - r_peak) if (np.isfinite(r_peak) and np.isfinite(r_hi)) else np.nan

        def _get2d(arr: np.ndarray, idx: int) -> float:
            if arr.ndim == 2 and idx < arr.shape[0]:
                v = float(arr[idx, 0])
            elif arr.ndim == 1 and idx < arr.shape[0]:
                v = float(arr[idx])
            else:
                v = np.nan
            return v if np.isfinite(v) else np.nan

        rho_pk = _get2d(wrho0_all, i)
        if not np.isfinite(rho_pk) and np.isfinite(r_peak) and np.isfinite(z_peak):
            rho_pk = _interp_rho_at_rz(r_peak, z_peak, eq_r_m, eq_z_m, psi_zr, psi_mag_val, psi_lim_val)
        sign_r = -1.0 if (np.isfinite(r_peak) and r_peak < r_axis_m) else 1.0
        rho_signed_pk = sign_r * abs(rho_pk) if np.isfinite(rho_pk) else np.nan

        # Estimate rho FWHM bounds from r_lo / r_hi at z_peak
        rho_lo_est = _interp_rho_at_rz(r_lo, z_peak, eq_r_m, eq_z_m, psi_zr, psi_mag_val, psi_lim_val)
        rho_hi_est = _interp_rho_at_rz(r_hi, z_peak, eq_r_m, eq_z_m, psi_zr, psi_mag_val, psi_lim_val)

        points.append(
            FrequencyPoint(
                ifreq=i,
                freq_ghz=float(freqs[i]) if np.isfinite(freqs[i]) else 0.0,
                iray_status=st,
                status_ok=(st in allowed_set),
                status_label=f"{st}: {st_ja}",
                r_peak_m=r_peak,
                z_peak_m=z_peak,
                r_peak_genray_m=_get2d(wr0_all_m, i),
                rho_peak=rho_pk,
                rho_signed_peak=rho_signed_pk,
                rho_fwhm_lo=rho_lo_est,
                rho_fwhm_hi=rho_hi_est,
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
                phi_ray_rad=phi_ray,
                s_ray_cm=s_ray,
                spec_intensity=spec,
                alpha_cm_inv=al,
                j_emis=je,
                tau_along_ray=taun,
                te_along_ray_kev=te_ray,
                trad_along_ray_kev=trad_ray,
                wdye_along_ray=wdye,
                wnray_along_ray=wnray,
                wcnpar_raw=wcnpar,
                wcnper_raw=wcnper,
                ymax=ymax,
            )
        )

    # Detect GENRAY netcdfr3d.f:5631 typo bug via median ratio:
    # when cnr = wcnz_em, median |wcnper_em_nc| is tiny (~0.01-0.05) compared to median wnray_nc (~0.9-1.0).
    med_cp = float(np.median(np.concatenate(cnper_samples))) if cnper_samples else 0.0
    med_nr = float(np.median(np.concatenate(wnray_samples))) if wnray_samples else 0.0
    cnper_bug = (med_nr > 0.3) and (med_cp < 0.20 * med_nr)
    warnings_list: List[str] = []
    if cnper_bug:
        warnings_list.append(
            "GENRAY netcdfr3d.f:5631 bug detected (wcnper_em_nc/wcnpar_em_nc corrupted by cnr=wcnz_em typo). "
            "Using analytical dispersion N_perp^2 & N_par + wnray_nc."
        )

    # Plasma profiles (rho-based & equatorial R-based)
    rho_bin = _sanitize_array(raw["rho_bin"].reshape(-1)) if "rho_bin" in raw else None
    prof_te_rho = _sanitize_array(raw["temprof"][0].reshape(-1), non_negative=True) if "temprof" in raw else None
    prof_ne_rho = _normalize_ne_to_1e19_m3(raw["densprof"][0].reshape(-1)) if "densprof" in raw else None

    prof_r_m = _normalize_length_to_m(raw["w_r_densprof_nc"].reshape(-1), ref_max_m=ref_r_m) if "w_r_densprof_nc" in raw else None
    prof_te_r = _sanitize_array(raw["w_temp_vs_r_nc"][0].reshape(-1), non_negative=True) if "w_temp_vs_r_nc" in raw else None
    prof_ne_r = _normalize_ne_to_1e19_m3(raw["w_dens_vs_r_nc"][0].reshape(-1)) if "w_dens_vs_r_nc" in raw else None
    prof_zeff_r = _sanitize_array(raw["w_zeff_vs_r_nc"].reshape(-1), non_negative=True) if "w_zeff_vs_r_nc" in raw else None

    # Read antenna defaults from sibling genray.dat if available (for exact initial N_par0 & mode)
    dat_defaults: Dict[str, str] = {}
    for cand_dat in (p.parent / "genray.dat", p.parent / "genray.in"):
        if cand_dat.exists():
            dat_defaults = read_genray_dat_defaults(cand_dat)
            break

    meta: Dict[str, Any] = {
        "r_starting_m": _scalar(raw.get("r_starting"), np.nan),
        "z_starting_m": _scalar(raw.get("z_starting"), np.nan),
        "eqdskin": eqdskin_name,
        "eqdsk_loaded": geq.path if geq else "",
        "wall_source": wall_source,
        "dat_defaults": dat_defaults,
    }
    if np.isfinite(meta["r_starting_m"]) and abs(meta["r_starting_m"]) > 30.0:
        meta["r_starting_m"] /= 100.0
    if np.isfinite(meta["z_starting_m"]) and abs(meta["z_starting_m"]) > 30.0:
        meta["z_starting_m"] /= 100.0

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
        r_wall_m=r_wall_m,
        z_wall_m=z_wall_m,
        wall_source=wall_source,
        rho_bin=rho_bin,
        prof_te_rho_kev=prof_te_rho,
        prof_ne_rho_1e19=prof_ne_rho,
        prof_r_m=prof_r_m,
        prof_te_r_kev=prof_te_r,
        prof_ne_r_1e19=prof_ne_r,
        prof_zeff_r=prof_zeff_r,
        cnper_bug_detected=cnper_bug,
        warnings=warnings_list,
        meta=meta,
    )


# =============================================================================
# Exact B(R,Z) Resonance, Relativistic gamma(Te) Band, & Cutoff / N_perp^2 Physics
# =============================================================================

def ideal_resonance_r_m(case: ECECaseResult, freq_ghz: np.ndarray, harmonic: int) -> np.ndarray:
    """Simple 1/R cold approximation: R = n * f_ce0 * R_axis / f."""
    f = np.asarray(freq_ghz, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return harmonic * case.freq_ce0_ghz * case.r_axis_m / f


def ideal_resonance_f_ghz(case: ECECaseResult, r_m: np.ndarray, harmonic: int) -> np.ndarray:
    """Simple 1/R cold approximation: f(R) = n * f_ce0 * R_axis / R."""
    r = np.asarray(r_m, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return harmonic * case.freq_ce0_ghz * case.r_axis_m / r


def extract_los_exact_fce_and_te(case: ECECaseResult) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Reconstruct the EXACT fundamental cyclotron frequency f_ce(R) [GHz] and electron
    temperature T_e(R) [keV] along the actual line of sight using GENRAY's `wdye_nc`
    (= omega / omega_ce = f / f_ce at every point along the ray, including full B_phi + B_p).
    Returns sorted (R_grid [m], f_ce_exact [GHz], T_e_exact [keV]).
    """
    r_list: List[np.ndarray] = []
    fce_list: List[np.ndarray] = []
    te_list: List[np.ndarray] = []

    for p in case.points:
        if p.freq_ghz <= 0 or len(p.r_ray_m) < 3:
            continue
        m = np.isfinite(p.r_ray_m) & np.isfinite(p.wdye_along_ray) & (p.wdye_along_ray > 1e-4)
        if not np.any(m):
            continue
        r_m = p.r_ray_m[m]
        fce_m = p.freq_ghz / p.wdye_along_ray[m]
        te_m = np.where(np.isfinite(p.te_along_ray_kev[m]), p.te_along_ray_kev[m], 0.0)
        r_list.append(r_m)
        fce_list.append(fce_m)
        te_list.append(te_m)

    if not r_list:
        # Fallback to equatorial profile + 1/R if wdye_nc unavailable
        if case.prof_r_m is not None and case.prof_te_r_kev is not None:
            r_g = case.prof_r_m
            return r_g, ideal_resonance_f_ghz(case, r_g, 1), case.prof_te_r_kev
        return np.array([]), np.array([]), np.array([])

    r_all = np.concatenate(r_list)
    fce_all = np.concatenate(fce_list)
    te_all = np.concatenate(te_list)

    # Bin onto a smooth 200-point R grid spanning the traced LOS
    r_min, r_max = float(np.nanmin(r_all)), float(np.nanmax(r_all))
    if r_max - r_min < 1e-4:
        return np.array([]), np.array([]), np.array([])
    edges = np.linspace(r_min, r_max, 181)
    r_out, fce_out, te_out = [], [], []
    for j in range(len(edges) - 1):
        mask = (r_all >= edges[j]) & (r_all < edges[j + 1])
        if np.any(mask):
            r_out.append(0.5 * (edges[j] + edges[j + 1]))
            fce_out.append(float(np.median(fce_all[mask])))
            te_out.append(float(np.median(te_all[mask])))
    r_arr = np.array(r_out)
    fce_arr = np.array(fce_out)
    te_arr = np.array(te_out)

    # Seamlessly extend across full equatorial plasma profile R-grid if rays didn't traverse all the way to HFS
    if case.prof_r_m is not None and case.prof_te_r_kev is not None and len(r_arr) >= 3:
        r_prof = case.prof_r_m
        te_prof = case.prof_te_r_kev
        # Match 1/R scale smoothly at inner/outer ray edges
        k_in = float(fce_arr[0] * r_arr[0])
        k_out = float(fce_arr[-1] * r_arr[-1])
        m_left = r_prof < (r_arr[0] - 0.02)
        m_right = r_prof > (r_arr[-1] + 0.02)
        parts_r, parts_f, parts_t = [], [], []
        if np.any(m_left):
            parts_r.append(r_prof[m_left])
            parts_f.append(k_in / np.maximum(r_prof[m_left], 0.1))
            parts_t.append(te_prof[m_left])
        parts_r.append(r_arr)
        parts_f.append(fce_arr)
        parts_t.append(te_arr)
        if np.any(m_right):
            parts_r.append(r_prof[m_right])
            parts_f.append(k_out / np.maximum(r_prof[m_right], 0.1))
            parts_t.append(te_prof[m_right])
        return np.concatenate(parts_r), np.concatenate(parts_f), np.concatenate(parts_t)

    return r_arr, fce_arr, te_arr


def relativistic_resonance_band(
    fce_ghz: np.ndarray,
    te_kev: np.ndarray,
    harmonic: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute cold & finite-temperature (relativistic) theoretical resonance frequencies:
      - f_cold = n * f_ce
      - f_rel_avg = n * f_ce / gamma_avg,      gamma_avg = 1 + 1.5 * Te / (m_e c^2)
      - f_rel_peak = n * f_ce / gamma_peak_n,  gamma_peak_n = 1 + (n + 0.5) * Te / (m_e c^2)
    Returns (f_cold, f_rel_avg, f_rel_peak).
    """
    f_cold = harmonic * np.asarray(fce_ghz, dtype=float)
    t_norm = np.maximum(np.asarray(te_kev, dtype=float), 0.0) / ME_C2_KEV
    gamma_avg = 1.0 + 1.5 * t_norm
    gamma_peak = 1.0 + (harmonic + 0.5) * t_norm
    return f_cold, f_cold / gamma_avg, f_cold / gamma_peak


def compute_characteristic_frequencies(case: ECECaseResult) -> Dict[str, np.ndarray]:
    """
    Compute characteristic frequencies vs equatorial R [m]:
    f_ce, 2f_ce, 3f_ce, f_pe (O-cutoff), f_R (X right cutoff), f_L (X left cutoff), f_UH.
    Uses exact LOS f_ce(R) interpolated onto prof_r_m when available, else 1/R.
    """
    if case.prof_r_m is None or case.prof_ne_r_1e19 is None:
        return {}
    r_g = case.prof_r_m
    ne19 = np.maximum(case.prof_ne_r_1e19, 0.0)

    r_los, fce_los, _ = extract_los_exact_fce_and_te(case)
    if len(r_los) >= 5:
        # Interpolate inside LOS, extrapolate with 1/R outside
        fce_1r = ideal_resonance_f_ghz(case, r_g, 1)
        fce = np.interp(r_g, r_los, fce_los)
        outside = (r_g < r_los[0]) | (r_g > r_los[-1])
        if np.any(outside):
            # Scale 1/R smoothly to match edges
            fce[outside] = fce_1r[outside]
    else:
        fce = ideal_resonance_f_ghz(case, r_g, 1)

    f_pe = FPE_COEFF_GHZ_PER_SQRT_1E19 * np.sqrt(ne19)
    half_fce = 0.5 * fce
    rad = np.sqrt(half_fce**2 + f_pe**2)
    f_R = half_fce + rad
    f_L = np.maximum(rad - half_fce, 0.0)
    f_UH = np.sqrt(f_pe**2 + fce**2)
    return {
        "r_m": r_g,
        "f_ce": fce,
        "f_2ce": 2.0 * fce,
        "f_3ce": 3.0 * fce,
        "f_pe": f_pe,
        "f_R": f_R,
        "f_L": f_L,
        "f_UH": f_UH,
    }


def compute_analytical_dispersion_along_ray(
    case: ECECaseResult,
    p: FrequencyPoint,
    mode: str = "auto",  # "auto", "O", or "X"
) -> Dict[str, np.ndarray]:
    """
    Compute cold-plasma analytical N_par(R) and N_perp^2(R) along the ray for cutoff
    diagnostics (also serves as clean fallback when GENRAY's netcdfr3d.f:5631 typo
    corrupts wcnpar_em_nc / wcnper_em_nc).
    """
    if len(p.r_ray_m) < 2 or p.freq_ghz <= 0:
        return {}

    r_ray = p.r_ray_m
    # Determine wave mode from genray.dat ioxm or case name
    if mode == "auto":
        ioxm_str = case.meta.get("dat_defaults", {}).get("ioxm", "")
        if "1" in ioxm_str and "-" not in ioxm_str:
            wave_mode = "O"
        elif "-" in ioxm_str:
            wave_mode = "X"
        elif "omode" in case.name.lower() or case.name.lower().startswith("o_"):
            wave_mode = "O"
        else:
            wave_mode = "X"
    else:
        wave_mode = mode.upper()

    # Initial N_par0 from alfast & betast (assuming vacuum launch at r_ray[0])
    dat_def = case.meta.get("dat_defaults", {})
    alf_deg = float(dat_def.get("alfast(1)") or dat_def.get("alfast") or 180.0)
    bet_deg = float(dat_def.get("betast(1)") or dat_def.get("betast") or 0.0)
    raypatt = str(dat_def.get("raypatt", "genray")).lower()
    if "toray" in raypatt:
        # In toray convention, betast is polar angle from +Z axis (90 deg = horizontal)
        n_par0 = np.sin(np.radians(bet_deg)) * np.sin(np.radians(alf_deg))
    else:
        n_par0 = np.cos(np.radians(bet_deg)) * np.sin(np.radians(alf_deg))

    # Conservation of toroidal canonical momentum: R * N_phi = const => N_par(R) ~ N_par0 * R0 / R
    if abs(n_par0) < 1e-12:
        n_par0 = 0.0
    r0 = float(r_ray[0]) if np.isfinite(r_ray[0]) and r_ray[0] > 0 else case.r_axis_m
    with np.errstate(divide="ignore", invalid="ignore"):
        n_par_an = n_par0 * (r0 / r_ray)

    # Local f_ce along ray from wdye_nc
    with np.errstate(divide="ignore", invalid="ignore"):
        f_ce_ray = np.where(
            np.isfinite(p.wdye_along_ray) & (p.wdye_along_ray > 1e-4),
            p.freq_ghz / p.wdye_along_ray,
            ideal_resonance_f_ghz(case, r_ray, 1),
        )
        Y = f_ce_ray / p.freq_ghz

    # Local n_e along ray (prefer rho mapping -> densprof(rho), fallback to equatorial prof_r_m)
    if case.prof_r_m is not None and case.prof_ne_r_1e19 is not None:
        if (
            case.rho_bin is not None
            and case.prof_ne_rho_1e19 is not None
            and case.eqdsk_psi is not None
            and case.psimag is not None
            and case.psilim is not None
        ):
            rhos = np.array(
                [
                    _interp_rho_at_rz(rv, zv, case.eqdsk_r_m, case.eqdsk_z_m, case.eqdsk_psi, case.psimag, case.psilim)
                    for rv, zv in zip(r_ray, p.z_ray_m)
                ]
            )
            ne19_ray = np.interp(np.clip(rhos, 0.0, 1.0), case.rho_bin, case.prof_ne_rho_1e19, left=case.prof_ne_rho_1e19[0], right=0.0)
        else:
            ne19_ray = np.interp(r_ray, case.prof_r_m, case.prof_ne_r_1e19, left=0.0, right=0.0)
    else:
        ne19_ray = np.zeros_like(r_ray)

    f_pe_ray = FPE_COEFF_GHZ_PER_SQRT_1E19 * np.sqrt(np.maximum(ne19_ray, 0.0))
    X = (f_pe_ray / p.freq_ghz) ** 2

    # Stix cold-plasma tensor elements: S, D, P -> quadratic for N_perp^2(N_par)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = np.where(np.abs(1.0 - Y**2) > 1e-5, 1.0 - Y**2, np.nan)
        S = 1.0 - X / denom
        D = -X * Y / denom
        P = 1.0 - X
        n2 = n_par_an**2
        A = S
        B = -(S * (S - n2) - D**2 + P * (S - n2))
        C = P * ((S - n2) ** 2 - D**2)
        disc = np.maximum(B**2 - 4.0 * A * C, 0.0)
        sqrt_disc = np.sqrt(disc)
        # For X < 1 & Y < 1, O-mode root has + sign or matches P - n2 at n2=0; select cleanly:
        root_plus = (-B + sqrt_disc) / (2.0 * A)
        root_minus = (-B - sqrt_disc) / (2.0 * A)
        # Identify O-mode root (at N_par=0, O-mode has N_perp^2 = P = 1 - X; X-mode has (S^2 - D^2)/S)
        o_ref = P - n2
        x_ref = ((S - n2) ** 2 - D**2) / S
        pick_o_plus = np.abs(root_plus - o_ref) <= np.abs(root_minus - o_ref)
        n_perp2_O = np.where(pick_o_plus, root_plus, root_minus)
        n_perp2_X = np.where(pick_o_plus, root_minus, root_plus)
        n_perp2 = n_perp2_O if wave_mode == "O" else n_perp2_X

    return {
        "r_m": r_ray,
        "mode": wave_mode,
        "X": X,
        "Y": Y,
        "n_par_analytical": n_par_an,
        "n_perp2_analytical": n_perp2,
        "n_perp2_O": n_perp2_O,
        "n_perp2_X": n_perp2_X,
        "n_ray_genray": p.wnray_along_ray,
        "n_par_raw": p.wcnpar_raw,
        "n_per_raw": p.wcnper_raw,
    }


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
        "計測可能R範囲 [m]": f"{np.nanmin(rs):.3f} – {np.nanmax(rs):.3f}",
        "Rカバー幅 [m]": round(float(np.nanmax(rs) - np.nanmin(rs)), 3),
        "周波数範囲 [GHz]": f"{np.nanmin(fs):.1f} – {np.nanmax(fs):.1f}",
        "平均半値幅 [cm]": round(float(np.nanmean(fwhms_cm)), 2) if np.any(np.isfinite(fwhms_cm)) else np.nan,
        "最大半値幅 [cm]": round(float(np.nanmax(fwhms_cm)), 2) if np.any(np.isfinite(fwhms_cm)) else np.nan,
        "最小半値幅 [cm]": round(float(np.nanmin(fwhms_cm)), 2) if np.any(np.isfinite(fwhms_cm)) else np.nan,
        "多峰性(重なり)点数": n_multi,
        "最小光学的厚さ τ": round(float(np.nanmin(taus)), 2) if np.any(np.isfinite(taus)) else np.nan,
    }


def compute_te_rho_error_metrics(
    case: ECECaseResult,
    allowed_statuses: Sequence[int] = DEFAULT_ALLOWED_STATUSES,
    min_tau: float = 0.0,
    use_wall_refl: bool = False,
) -> Dict[str, Any]:
    """Compute Te(rho) reconstruction error metrics against input temprof(rho)."""
    pts = case.valid_points(allowed_statuses=allowed_statuses, min_tau=min_tau)
    if not pts or case.rho_bin is None or case.prof_te_rho_kev is None:
        return {"case": case.name, "n": 0, "rmse_kev": np.nan, "mae_kev": np.nan, "mean_rel_pct": np.nan, "max_rel_pct": np.nan}

    abs_errs, rel_errs = [], []
    for p in pts:
        if not np.isfinite(p.rho_peak):
            continue
        te_true = float(np.interp(abs(p.rho_peak), case.rho_bin, case.prof_te_rho_kev))
        t_est = p.t_rad_wall_kev if use_wall_refl else p.t_rad_kev
        if np.isfinite(te_true) and np.isfinite(t_est) and te_true > 0.05:
            diff = t_est - te_true
            abs_errs.append(diff)
            rel_errs.append(100.0 * diff / te_true)

    if not abs_errs:
        return {"case": case.name, "n": 0, "rmse_kev": np.nan, "mae_kev": np.nan, "mean_rel_pct": np.nan, "max_rel_pct": np.nan}
    ae = np.array(abs_errs)
    re_arr = np.array(rel_errs)
    return {
        "case": case.name,
        "n": len(ae),
        "rmse_kev": round(float(np.sqrt(np.mean(ae**2))), 3),
        "mae_kev": round(float(np.mean(np.abs(ae))), 3),
        "mean_rel_pct": round(float(np.mean(np.abs(re_arr))), 2),
        "max_rel_pct": round(float(np.max(np.abs(re_arr))), 2),
    }


# =============================================================================
# Robust genray.dat parsing, patching, live streaming & INTERLEAVED parallel sweep
# =============================================================================

def parse_eqdskin_from_dat(dat_text: str) -> Optional[str]:
    m = re.search(r'^\s*eqdskin\s*=\s*["\']([^"\']+)["\']', dat_text, flags=re.IGNORECASE | re.MULTILINE)
    return m.group(1).strip() if m else None


def read_genray_dat_defaults(dat_path: str | Path) -> Dict[str, str]:
    """Read active (uncommented) parameters from a base genray.dat."""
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
        end_pat = re.compile(r"^\s*(?:&end\b|/)", re.IGNORECASE)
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
    """Robustly patch Fortran namelist variables in genray.dat / genray.in."""
    lines = dat_text.splitlines(keepends=True)

    for section, kv in updates.items():
        if not kv:
            continue
        sec_pat = re.compile(rf"^\s*&{re.escape(section)}\b", re.IGNORECASE)
        end_pat = re.compile(r"^\s*(?:&end\b|/)", re.IGNORECASE)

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

            base_var = var[:-3] if var.endswith("(1)") else var
            pats = [re.compile(rf"^\s*{re.escape(var)}\s*=", re.IGNORECASE)]
            if base_var != var:
                pats.append(re.compile(rf"^\s*{re.escape(base_var)}\s*=", re.IGNORECASE))

            for j in range(start_idx + 1, end_idx):
                if lines[j].lstrip().startswith("!"):
                    continue
                code_part = lines[j].split("!", 1)[0]
                if any(pt.match(code_part) for pt in pats):
                    if code_part.count("=") == 1:
                        lines[j] = f"! [replaced by ECE tool] {lines[j]}"
                    else:
                        seg_pat = re.compile(
                            rf"(?:^|,\s*)(?:{re.escape(var)}|{re.escape(base_var)})\s*=\s*[^,!\r\n]+",
                            re.IGNORECASE,
                        )
                        new_code = seg_pat.sub("", code_part).lstrip(", ")
                        lines[j] = f" {new_code.rstrip()}  ! [trimmed by ECE tool]\n"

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
    """Execute xgenray with live streaming, adaptive timeout, stall guard, and atomic cleanup."""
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

    # Quarantine incomplete/corrupt genray.nc on failure so GUI startup never breaks!
    def _quarantine_partial() -> None:
        if nc_out.exists():
            try:
                nc_out.rename(run_dir / "genray_failed.nc")
            except Exception:
                nc_out.unlink(missing_ok=True)

    if aborted:
        _quarantine_partial()
        raise RuntimeError("Execution aborted by user.")
    if timed_out_msg:
        _quarantine_partial()
        raise TimeoutError(timed_out_msg)
    if proc.returncode != 0 or not nc_out.exists() or nc_out.stat().st_size < 128:
        _quarantine_partial()
        tail = "\n".join(log_text.splitlines()[-30:])
        raise RuntimeError(f"xgenray failed (code={proc.returncode}). Log tail:\n{tail}")

    if on_progress:
        on_progress(total_nfreq, total_nfreq, time.monotonic() - start_t, 0.0)
    return nc_out, log_text


def merge_genray_nc_chunks(chunk_nc_paths: Sequence[Path], out_nc_path: Path) -> Path:
    """
    Merge multiple GENRAY NetCDF outputs (from interleaved-parallel frequency chunks),
    sort all arrays by ascending wfreq_nc, and write atomically into standard genray.nc.
    """
    from scipy.io import netcdf_file

    dicts = [_read_netcdf_dict(p) for p in chunk_nc_paths]
    if not dicts:
        raise ValueError("No NetCDF chunks to merge.")
    if len(dicts) == 1:
        shutil.copy2(chunk_nc_paths[0], out_nc_path)
        return out_nc_path

    # Reconstruct any missing wfreq_nc == 0.0 entries (caused by iray_status == -1 launch cutoff)
    # per chunk BEFORE concatenating and sorting!
    fixed_freq_chunks = []
    for d in dicts:
        wf = np.asarray(d["wfreq_nc"], dtype=np.float64).reshape(-1).copy()
        nf_i = len(wf)
        fce0_i = _scalar(d.get("freqncy0"), np.nan)
        f00_i = _scalar(d.get("freq00"), np.nan)
        f01_i = _scalar(d.get("freq01"), np.nan)
        if nf_i >= 1 and np.isfinite(fce0_i) and np.isfinite(f00_i) and np.isfinite(f01_i) and fce0_i > 0:
            exp_i = np.linspace(f00_i * fce0_i, f01_i * fce0_i, nf_i)
            bad_i = (~np.isfinite(wf)) | (wf <= 0.0)
            if np.any(bad_i):
                wf[bad_i] = exp_i[bad_i]
        d["wfreq_nc"] = wf
        fixed_freq_chunks.append(wf)

    # Compute frequency sort permutation across all interleaved chunks!
    all_freqs = np.concatenate(fixed_freq_chunks, axis=0)
    sort_order = np.argsort(all_freqs, kind="stable")
    total_nfreq = len(all_freqs)
    max_nelt = max(int(np.asarray(d["wr_em_nc"]).shape[1]) for d in dicts)
    nray_em = int(np.asarray(dicts[0]["wr0_em_nc"]).shape[1]) if np.asarray(dicts[0]["wr0_em_nc"]).ndim == 2 else 1

    def _cat_1d_freq(key: str, dtype: Any = np.float64) -> Optional[np.ndarray]:
        if key not in dicts[0]:
            return None
        arr = np.concatenate([np.asarray(d[key], dtype=dtype).reshape(-1) for d in dicts], axis=0)
        return arr[sort_order]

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
        cat = np.concatenate(arrs, axis=0)
        return cat[sort_order, :]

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
        cat = np.concatenate(padded, axis=0)
        return cat[sort_order, :]

    ref = dicts[0]
    out_nc_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_nc = out_nc_path.with_suffix(".nc.tmp")

    with netcdf_file(str(tmp_nc), "w") as ds:
        ds.createDimension("nfreq", total_nfreq)
        ds.createDimension("neltmax_emis", max_nelt)
        ds.createDimension("nray_emission", nray_em)
        ds.createDimension("nrays", nray_em)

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

        if "r_wall" in ref and "z_wall" in ref:
            rw = np.asarray(ref["r_wall"], dtype=np.float64).reshape(-1)
            zw = np.asarray(ref["z_wall"], dtype=np.float64).reshape(-1)
            ds.createDimension("n_wall", len(rw))
            ds.createVariable("r_wall", "d", ("n_wall",))[:] = rw
            ds.createVariable("z_wall", "d", ("n_wall",))[:] = zw

        # Preserve rho-based and R-based plasma profiles for Tab 4!
        if "rho_bin" in ref and "temprof" in ref and "densprof" in ref:
            rb = np.asarray(ref["rho_bin"], dtype=np.float64).reshape(-1)
            tp = np.asarray(ref["temprof"], dtype=np.float64)
            dp = np.asarray(ref["densprof"], dtype=np.float64)
            ds.createDimension("nrho", len(rb))
            ds.createDimension("nbulk_rho", tp.shape[0])
            ds.createVariable("rho_bin", "d", ("nrho",))[:] = rb
            ds.createVariable("temprof", "d", ("nbulk_rho", "nrho"))[:] = tp
            ds.createVariable("densprof", "d", ("nbulk_rho", "nrho"))[:] = dp

        if "w_r_densprof_nc" in ref and "w_temp_vs_r_nc" in ref:
            rprof = np.asarray(ref["w_r_densprof_nc"], dtype=np.float64)
            tprof = np.asarray(ref["w_temp_vs_r_nc"], dtype=np.float64)
            dprof = np.asarray(ref["w_dens_vs_r_nc"], dtype=np.float64)
            ds.createDimension("nbulk", tprof.shape[0])
            ds.createDimension("nprof", len(rprof))
            ds.createVariable("w_r_densprof_nc", "d", ("nprof",))[:] = rprof
            ds.createVariable("w_temp_vs_r_nc", "d", ("nbulk", "nprof"))[:] = tprof
            ds.createVariable("w_dens_vs_r_nc", "d", ("nbulk", "nprof"))[:] = dprof
            if "w_zeff_vs_r_nc" in ref:
                ds.createVariable("w_zeff_vs_r_nc", "d", ("nprof",))[:] = np.asarray(ref["w_zeff_vs_r_nc"], dtype=np.float64)

        def _put_scalar(vname: str, tc: str, val: Any) -> None:
            v = ds.createVariable(vname, tc, ())
            v.data[()] = val

        f_ce0 = float(_scalar(ref.get("freqncy0"), np.nan))
        sorted_f = all_freqs[sort_order]
        _put_scalar("nfreq", "i", int(total_nfreq))
        _put_scalar("freqncy0", "d", f_ce0)
        _put_scalar("freq00", "d", float(sorted_f[0] / f_ce0) if (np.isfinite(f_ce0) and f_ce0 > 0) else float(_scalar(ref.get("freq00"), np.nan)))
        _put_scalar("freq01", "d", float(sorted_f[-1] / f_ce0) if (np.isfinite(f_ce0) and f_ce0 > 0) else float(_scalar(ref.get("freq01"), np.nan)))
        _put_scalar("wallr", "d", float(_scalar(ref.get("wallr"), np.nan)))
        _put_scalar("i_emission", "i", 1)

        if "r_starting" in ref:
            ds.createVariable("r_starting", "d", ("nrays",))[:] = np.asarray(ref["r_starting"], dtype=np.float64).reshape(-1)[:nray_em]
        if "z_starting" in ref:
            ds.createVariable("z_starting", "d", ("nrays",))[:] = np.asarray(ref["z_starting"], dtype=np.float64).reshape(-1)[:nray_em]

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

        # Preserve ALL ray arrays including wphi_em_nc, wdye_nc, wnray_nc, wcnpar_em_nc, wcnper_em_nc!
        for k in [
            "wr_em_nc",
            "wz_em_nc",
            "wphi_em_nc",
            "wsn_nc",
            "w_specific_intensity_nc",
            "win_0_nc",
            "wal_emis_nc",
            "wj_emis_nc",
            "wtaun_em_nc",
            "wtemp_em_nc",
            "wtemp_rad_em_nc",
            "wdye_nc",
            "wnray_nc",
            "wcnpar_em_nc",
            "wcnper_em_nc",
        ]:
            arr = _cat_2d_freq_elt(k, dtype=np.float64)
            if arr is not None:
                ds.createVariable(k, "d", ("nfreq", "neltmax_emis"))[:] = arr

    # Atomic rename so genray.nc is never half-written
    tmp_nc.replace(out_nc_path)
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
    Execute GENRAY in parallel using INTERLEAVED (strided) frequency splitting!
    Each worker k receives grid[k::K], which is ALSO strictly uniform (step K*df),
    so every worker balances low-freq (fast) & high-freq (slow relativistic) points
    equally while running GENRAY only once per worker.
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
    base_dat = Path(base_dat_path).resolve()
    dat_text = base_dat.read_text(encoding="utf-8", errors="ignore")
    eq_name = parse_eqdskin_from_dat(dat_text)
    if eq_name:
        src_eq = base_dat.parent / eq_name
        dst_eq = run_dir / eq_name
        if src_eq.exists() and not dst_eq.exists():
            shutil.copy2(src_eq, dst_eq)
    (run_dir / "genray.dat").write_text(patch_namelist_text(dat_text, updates), encoding="utf-8")

    # Interleaved (strided) splitting: every slice grid[k::K] is guaranteed uniform!
    effective_workers = min(int(n_workers), total_nfreq // 2)
    grid = np.linspace(float(freq00), float(freq01), total_nfreq)
    chunks = [grid[k::effective_workers] for k in range(effective_workers)]
    chunks = [c for c in chunks if len(c) >= 2]
    effective_workers = len(chunks)

    start_t = time.monotonic()
    progress_lock = threading.Lock()
    chunk_done = [0] * effective_workers

    if on_log_line:
        on_log_line(
            f"[Interleaved Parallel] Balancing {total_nfreq} freqs across {effective_workers} workers "
            f"(stride={effective_workers}, {[len(c) for c in chunks]} pts/worker)...\n"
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
    try:
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            futs = [pool.submit(_run_chunk, ci, f_arr) for ci, f_arr in enumerate(chunks)]
            for fut in as_completed(futs):
                ci, nc_c, lg_c = fut.result()
                chunk_results[ci] = nc_c
                combined_logs.append(f"=== Worker {ci + 1} ===\n" + "\n".join(lg_c.splitlines()[-25:]))
    except Exception:
        for ci in range(effective_workers):
            shutil.rmtree(run_dir / f"_chunk_{ci}", ignore_errors=True)
        raise

    ordered_ncs = [chunk_results[i] for i in range(effective_workers)]
    out_nc = run_dir / "genray.nc"
    merge_genray_nc_chunks(ordered_ncs, out_nc)

    for ci in range(effective_workers):
        shutil.rmtree(run_dir / f"_chunk_{ci}", ignore_errors=True)

    total_el = time.monotonic() - start_t
    summary_log = f"[Interleaved Parallel] Merged & sorted {total_nfreq} frequencies in {total_el:.1f}s.\n" + "\n".join(combined_logs)
    (run_dir / "run.log").write_text(summary_log, encoding="utf-8")
    if on_log_line:
        on_log_line(f"[Interleaved Parallel] Done! Merged {total_nfreq} frequencies in {total_el:.1f}s.\n")
    if on_progress:
        on_progress(total_nfreq, total_nfreq, total_el, 0.0)
    return out_nc, summary_log
