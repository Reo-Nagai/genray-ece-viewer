#!/usr/bin/env python3
"""
Standalone CLI & HTML/PNG/CSV Report Generator for GENRAY ECE Analysis.

Works even WITHOUT Streamlit or a web server!
Usage examples:
  python3 ece_cli.py path/to/genray.nc --out report_dir
  python3 ece_cli.py case1/genray.nc case2/genray.nc --labels "X-mode Hot" "O-mode Hot" --out compare_dir
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ece_core import (
    DEFAULT_ALLOWED_STATUSES,
    ECECaseResult,
    ideal_resonance_f_ghz,
    ideal_resonance_r_m,
    load_ece_case,
    summarize_case,
)

# Colorblind-friendly palette
PALETTE = [
    "#1f77b4",  # blue
    "#d62728",  # red
    "#2ca02c",  # green
    "#9467bd",  # purple
    "#ff7f0e",  # orange
    "#17becf",  # cyan
    "#8c564b",  # brown
]


def _setup_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 12,
            "legend.fontsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "figure.dpi": 150,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def plot_rf_comparison_png(
    cases: Sequence[ECECaseResult],
    out_path: Path,
    allowed_statuses: Sequence[int] = DEFAULT_ALLOWED_STATUSES,
    min_tau: float = 0.0,
    x_axis: str = "R",  # "R" (R on x, f on y) or "f" (f on x, R on y)
    show_harmonics: Sequence[int] = (1, 2, 3),
) -> Path:
    """Generate publication-quality R-f plot with asymmetric FWHM error bars (legend outside)."""
    _setup_matplotlib_style()
    fig, ax = plt.subplots(figsize=(10.5, 6.2))

    all_r: List[float] = []
    all_f: List[float] = []
    any_multi_labeled = False

    for idx, case in enumerate(cases):
        color = PALETTE[idx % len(PALETTE)]
        pts = case.valid_points(allowed_statuses=allowed_statuses, min_tau=min_tau)
        if not pts:
            continue
        r = np.array([p.r_peak_m for p in pts])
        f = np.array([p.freq_ghz for p in pts])
        err_lo = np.array([p.err_minus_m for p in pts])
        err_hi = np.array([p.err_plus_m for p in pts])
        multi = np.array([p.multimodal for p in pts])

        all_r.extend(r.tolist())
        all_f.extend(f.tolist())

        if x_axis.upper() == "R":
            ax.errorbar(
                r,
                f,
                xerr=[err_lo, err_hi],
                fmt="o-",
                color=color,
                capsize=3.5,
                elinewidth=1.4,
                markersize=5.5,
                label=f"{case.name} (n={len(pts)})",
                zorder=4,
            )
            if np.any(multi):
                ax.scatter(
                    r[multi],
                    f[multi],
                    s=105,
                    facecolors="none",
                    edgecolors="#e67e22",
                    linewidths=2.0,
                    zorder=6,
                    label="Multi-peak (overlap)" if not any_multi_labeled else None,
                )
                any_multi_labeled = True
        else:
            ax.errorbar(
                f,
                r,
                yerr=[err_lo, err_hi],
                fmt="o-",
                color=color,
                capsize=3.5,
                elinewidth=1.4,
                markersize=5.5,
                label=f"{case.name} (n={len(pts)})",
                zorder=4,
            )
            if np.any(multi):
                ax.scatter(
                    f[multi],
                    r[multi],
                    s=105,
                    facecolors="none",
                    edgecolors="#e67e22",
                    linewidths=2.0,
                    zorder=6,
                    label="Multi-peak (overlap)" if not any_multi_labeled else None,
                )
                any_multi_labeled = True

    # Overlay ideal cold-plasma resonance curves using the first case as reference equilibrium
    if cases and show_harmonics and all_r and all_f:
        ref = cases[0]
        r_min = max(0.5, min(all_r) - 0.6)
        r_max = max(all_r) + 0.6
        r_grid = np.linspace(r_min, r_max, 300)
        f_min_lim = max(0.0, min(all_f) - 25.0)
        f_max_lim = max(all_f) + 35.0
        for h in show_harmonics:
            f_ideal = ideal_resonance_f_ghz(ref, r_grid, h)
            mask = (f_ideal >= f_min_lim) & (f_ideal <= f_max_lim)
            if np.any(mask):
                if x_axis.upper() == "R":
                    ax.plot(
                        r_grid[mask],
                        f_ideal[mask],
                        linestyle="--",
                        linewidth=1.1,
                        color="#666666",
                        alpha=0.75,
                        label="Cold n*f_ce (1/R)" if h == show_harmonics[0] else None,
                        zorder=2,
                    )
                    ax.text(
                        r_grid[mask][0],
                        f_ideal[mask][0],
                        f" {h}fce",
                        fontsize=8.5,
                        color="#555555",
                        va="bottom",
                    )
                else:
                    ax.plot(
                        f_ideal[mask],
                        r_grid[mask],
                        linestyle="--",
                        linewidth=1.1,
                        color="#666666",
                        alpha=0.75,
                        label="Cold n*f_ce (1/R)" if h == show_harmonics[0] else None,
                        zorder=2,
                    )
        # Magnetic axis line
        if x_axis.upper() == "R":
            ax.axvline(ref.r_axis_m, color="#888888", linestyle=":", linewidth=1.2, label=f"R_axis = {ref.r_axis_m:.2f} m")
            ax.set_xlabel("Major Radius R [m]  (Peak +/- Asymmetric FWHM)")
            ax.set_ylabel("ECE Frequency f [GHz]")
        else:
            ax.axhline(ref.r_axis_m, color="#888888", linestyle=":", linewidth=1.2, label=f"R_axis = {ref.r_axis_m:.2f} m")
            ax.set_xlabel("ECE Frequency f [GHz]")
            ax.set_ylabel("Major Radius R [m]  (Peak +/- Asymmetric FWHM)")

    status_str = ",".join(str(s) for s in allowed_statuses)
    ax.set_title(f"GENRAY ECE R-f Mapping Comparison  (iray_status in {{{status_str}}}, tau >= {min_tau:g})")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0, frameon=True, framealpha=0.95)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_4panel_overview_png(
    cases: Sequence[ECECaseResult],
    out_path: Path,
    allowed_statuses: Sequence[int] = DEFAULT_ALLOWED_STATUSES,
    min_tau: float = 0.0,
) -> Path:
    """4-panel engineering overview: (1) R-f, (2) FWHM vs f, (3) Trad vs Te, (4) Optical depth tau."""
    _setup_matplotlib_style()
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    ax_rf, ax_fwhm, ax_tr, ax_tau = axes.ravel()

    for idx, case in enumerate(cases):
        color = PALETTE[idx % len(PALETTE)]
        pts = case.valid_points(allowed_statuses=allowed_statuses, min_tau=min_tau)
        if not pts:
            continue
        r = np.array([p.r_peak_m for p in pts])
        f = np.array([p.freq_ghz for p in pts])
        err_lo = np.array([p.err_minus_m for p in pts])
        err_hi = np.array([p.err_plus_m for p in pts])
        fwhm_cm = np.array([p.fwhm_m * 100.0 for p in pts])
        trad = np.array([p.t_rad_kev for p in pts])
        te = np.array([p.t_plasma_kev for p in pts])
        tau = np.array([p.tau for p in pts])

        ax_rf.errorbar(r, f, xerr=[err_lo, err_hi], fmt="o-", color=color, capsize=3, markersize=4.5, label=case.name)
        ax_fwhm.plot(f, fwhm_cm, "o-", color=color, markersize=4.5, label=case.name)
        ax_tr.plot(f, trad, "o-", color=color, markersize=4.5, label=f"{case.name} T_rad")
        ax_tr.plot(f, te, "--", color=color, alpha=0.55, linewidth=1.2, label=f"{case.name} T_e(peak)")
        ax_tau.plot(f, np.maximum(tau, 1e-3), "o-", color=color, markersize=4.5, label=case.name)

    if cases:
        ax_rf.axvline(cases[0].r_axis_m, color="#888888", linestyle=":", linewidth=1.1, label=f"R_axis={cases[0].r_axis_m:.2f}m")
    ax_rf.set_xlabel("Major Radius R [m]")
    ax_rf.set_ylabel("Frequency f [GHz]")
    ax_rf.set_title("(a) R-f Map (Peak +/- FWHM)")
    ax_rf.legend(fontsize=8.5)

    ax_fwhm.set_xlabel("Frequency f [GHz]")
    ax_fwhm.set_ylabel("Spatial Resolution FWHM [cm]")
    ax_fwhm.set_title("(b) Spatial Resolution (FWHM) vs Frequency")
    ax_fwhm.legend(fontsize=8.5)

    ax_tr.set_xlabel("Frequency f [GHz]")
    ax_tr.set_ylabel("Temperature [keV]")
    ax_tr.set_title("(c) Radiation Temp T_rad vs Local Plasma T_e")
    ax_tr.legend(fontsize=8.0, ncol=2)

    ax_tau.axhline(2.0, color="#d62728", linestyle="--", linewidth=1.1, label="tau = 2 (Optically thick ref)")
    ax_tau.set_yscale("log")
    ax_tau.set_xlabel("Frequency f [GHz]")
    ax_tau.set_ylabel("Optical Depth tau (log scale)")
    ax_tau.set_title("(d) Optical Depth tau vs Frequency")
    ax_tau.legend(fontsize=8.5)

    fig.suptitle("GENRAY ECE Multi-Case Diagnostic Overview", fontsize=15, fontweight="bold", y=0.995)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_emission_profiles_png(
    case: ECECaseResult,
    out_path: Path,
    allowed_statuses: Sequence[int] = DEFAULT_ALLOWED_STATUSES,
    max_curves: int = 6,
) -> Path:
    """Plot emission spatial profiles (dI/ds vs R) and poloidal ray trajectories for representative frequencies."""
    _setup_matplotlib_style()
    fig, (ax_prof, ax_rz) = plt.subplots(1, 2, figsize=(13.2, 5.4))

    pts = case.valid_points(allowed_statuses=allowed_statuses)
    if not pts:
        pts = case.points
    pick_idx = np.linspace(0, len(pts) - 1, min(max_curves, len(pts)), dtype=int) if pts else []

    if case.eqdsk_r_m is not None and case.eqdsk_z_m is not None and case.eqdsk_psi is not None:
        psi = case.eqdsk_psi
        if case.psimag is not None and case.psilim is not None and case.psimag != case.psilim:
            lo, hi = min(case.psimag, case.psilim), max(case.psimag, case.psilim)
            levels = np.linspace(lo, hi, 18)
            ax_rz.contour(case.eqdsk_r_m, case.eqdsk_z_m, psi, levels=levels, colors="#cccccc", linewidths=0.7, zorder=1)
        else:
            ax_rz.contour(case.eqdsk_r_m, case.eqdsk_z_m, psi, levels=22, colors="#cccccc", linewidths=0.7, zorder=1)
    if case.r_lcfs_m is not None and case.z_lcfs_m is not None:
        ax_rz.plot(case.r_lcfs_m, case.z_lcfs_m, color="#2ca02c", linewidth=1.6, label="LCFS", zorder=2)
    if case.r_wall_m is not None and case.z_wall_m is not None:
        ax_rz.plot(case.r_wall_m, case.z_wall_m, color="#222222", linewidth=1.8, label="Vessel/Limiter", zorder=2)

    for k, i in enumerate(pick_idx):
        p = pts[int(i)]
        color = PALETTE[k % len(PALETTE)]
        if p.ymax > 0:
            ynorm = p.spec_intensity / p.ymax
            ax_prof.plot(p.r_ray_m, ynorm, color=color, linewidth=1.6, label=f"{p.freq_ghz:.1f} GHz (FWHM={p.fwhm_m*100:.1f}cm)")
            ax_prof.hlines(0.5, p.r_fwhm_lo_m, p.r_fwhm_hi_m, colors=color, linestyles="--", linewidth=1.2)
            ax_prof.scatter([p.r_peak_m], [1.0], color=color, s=30, zorder=5)

        ax_rz.plot(p.r_ray_m, p.z_ray_m, color=color, linewidth=1.4, label=f"{p.freq_ghz:.1f} GHz")
        if np.isfinite(p.r_peak_m) and len(p.r_ray_m) > 0:
            j_pk = int(np.argmax(p.spec_intensity))
            ax_rz.scatter([p.r_ray_m[j_pk]], [p.z_ray_m[j_pk]], color=color, edgecolor="black", s=45, zorder=6)

    ax_prof.axhline(0.5, color="#888888", linestyle=":", linewidth=1.0)
    ax_prof.set_xlabel("Major Radius R [m]")
    ax_prof.set_ylabel("Normalized Specific Intensity (dI/ds) / max")
    ax_prof.set_title(f"{case.name}: Emission Profiles & FWHM")
    ax_prof.legend(fontsize=8.5, loc="best")

    ax_rz.scatter([case.r_axis_m], [case.z_axis_m], marker="+", color="black", s=90, label="Mag. Axis", zorder=7)
    ax_rz.set_aspect("equal", adjustable="box")
    ax_rz.set_xlabel("R [m]")
    ax_rz.set_ylabel("Z [m]")
    ax_rz.set_title(f"{case.name}: Poloidal Ray Trajectories & Peaks")
    ax_rz.legend(fontsize=8.5, loc="best")

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def export_csvs(
    cases: Sequence[ECECaseResult],
    out_dir: Path,
    allowed_statuses: Sequence[int] = DEFAULT_ALLOWED_STATUSES,
    min_tau: float = 0.0,
) -> List[Path]:
    """Export summary.csv and per-case points CSV files."""
    written: List[Path] = []
    summary_rows = [summarize_case(c, allowed_statuses=allowed_statuses, min_tau=min_tau) for c in cases]
    summary_csv = out_dir / "summary.csv"
    if summary_rows:
        with summary_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            writer.writeheader()
            writer.writerows(summary_rows)
        written.append(summary_csv)

    for c in cases:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in c.name)
        pts_csv = out_dir / f"points_{safe}.csv"
        with pts_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "ifreq",
                    "freq_GHz",
                    "iray_status",
                    "status_ok",
                    "status_label",
                    "R_peak_m",
                    "R_peak_genray_m",
                    "rho_peak",
                    "R_fwhm_lo_m",
                    "R_fwhm_hi_m",
                    "FWHM_cm",
                    "err_minus_cm",
                    "err_plus_cm",
                    "T_rad_keV",
                    "T_rad_wall_keV",
                    "T_plasma_keV",
                    "tau",
                    "multimodal",
                    "secondary_peak_R_m",
                    "secondary_peak_ratio",
                ]
            )
            for p in c.points:
                writer.writerow(
                    [
                        p.ifreq,
                        f"{p.freq_ghz:.4f}",
                        p.iray_status,
                        int(p.status_ok),
                        p.status_label,
                        f"{p.r_peak_m:.6f}",
                        f"{p.r_peak_genray_m:.6f}",
                        f"{p.rho_peak:.6f}",
                        f"{p.r_fwhm_lo_m:.6f}",
                        f"{p.r_fwhm_hi_m:.6f}",
                        f"{p.fwhm_m * 100.0:.4f}",
                        f"{p.err_minus_m * 100.0:.4f}",
                        f"{p.err_plus_m * 100.0:.4f}",
                        f"{p.t_rad_kev:.4f}",
                        f"{p.t_rad_wall_kev:.4f}",
                        f"{p.t_plasma_kev:.4f}",
                        f"{p.tau:.4f}",
                        int(p.multimodal),
                        "" if p.secondary_peak_r_m is None else f"{p.secondary_peak_r_m:.6f}",
                        f"{p.secondary_peak_ratio:.4f}",
                    ]
                )
        written.append(pts_csv)
    return written


def export_standalone_html(
    cases: Sequence[ECECaseResult],
    out_path: Path,
    allowed_statuses: Sequence[int] = DEFAULT_ALLOWED_STATUSES,
    min_tau: float = 0.0,
) -> Optional[Path]:
    """Generate a single self-contained interactive Plotly HTML report (works offline in any browser)."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        return None

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "R-f Map (Peak +/- Asymmetric FWHM)",
            "Spatial Resolution FWHM [cm] vs f",
            "Radiation Temp T_rad vs Plasma T_e [keV]",
            "Optical Depth tau (log) vs f",
        ),
    )

    for idx, case in enumerate(cases):
        color = PALETTE[idx % len(PALETTE)]
        pts = case.valid_points(allowed_statuses=allowed_statuses, min_tau=min_tau)
        if not pts:
            continue
        r = [p.r_peak_m for p in pts]
        f = [p.freq_ghz for p in pts]
        err_hi = [p.err_plus_m for p in pts]
        err_lo = [p.err_minus_m for p in pts]
        fwhm_cm = [p.fwhm_m * 100.0 for p in pts]
        trad = [p.t_rad_kev for p in pts]
        te = [p.t_plasma_kev for p in pts]
        tau = [max(p.tau, 1e-3) for p in pts]
        hover = [
            f"{case.name}<br>f={p.freq_ghz:.1f} GHz<br>R={p.r_peak_m:.4f} m<br>"
            f"FWHM={p.fwhm_m*100:.2f} cm<br>T_rad={p.t_rad_kev:.2f} keV<br>"
            f"tau={p.tau:.2f}<br>status={p.status_label}"
            + ("<br><b>WARNING: Multi-peak</b>" if p.multimodal else "")
            for p in pts
        ]

        fig.add_trace(
            go.Scatter(
                x=r,
                y=f,
                error_x=dict(type="data", symmetric=False, array=err_hi, arrayminus=err_lo),
                mode="lines+markers",
                name=case.name,
                line=dict(color=color),
                text=hover,
                hoverinfo="text",
                legendgroup=case.name,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=f,
                y=fwhm_cm,
                mode="lines+markers",
                name=f"{case.name} FWHM",
                line=dict(color=color),
                legendgroup=case.name,
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=f,
                y=trad,
                mode="lines+markers",
                name=f"{case.name} T_rad",
                line=dict(color=color),
                legendgroup=case.name,
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=f,
                y=te,
                mode="lines",
                name=f"{case.name} T_e",
                line=dict(color=color, dash="dash"),
                opacity=0.6,
                legendgroup=case.name,
                showlegend=False,
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=f,
                y=tau,
                mode="lines+markers",
                name=f"{case.name} tau",
                line=dict(color=color),
                legendgroup=case.name,
                showlegend=False,
            ),
            row=2,
            col=2,
        )

    fig.update_xaxes(title_text="Major Radius R [m]", row=1, col=1)
    fig.update_yaxes(title_text="Frequency f [GHz]", row=1, col=1)
    fig.update_xaxes(title_text="Frequency f [GHz]", row=1, col=2)
    fig.update_yaxes(title_text="FWHM [cm]", row=1, col=2)
    fig.update_xaxes(title_text="Frequency f [GHz]", row=2, col=1)
    fig.update_yaxes(title_text="Temperature [keV]", row=2, col=1)
    fig.update_xaxes(title_text="Frequency f [GHz]", row=2, col=2)
    fig.update_yaxes(title_text="Optical Depth tau", type="log", row=2, col=2)
    fig.update_layout(
        title="GENRAY ECE Interactive Report (Offline Standalone)",
        height=820,
        template="plotly_white",
    )
    fig.write_html(str(out_path), include_plotlyjs=True)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="GENRAY ECE CLI analyzer & report generator")
    parser.add_argument("nc_files", nargs="+", help="One or more genray.nc files to analyze/compare")
    parser.add_argument("--labels", nargs="*", help="Optional display labels matching nc_files")
    parser.add_argument("--out", default="ece_report", help="Output directory")
    parser.add_argument("--allowed-status", nargs="+", type=int, default=list(DEFAULT_ALLOWED_STATUSES))
    parser.add_argument("--min-tau", type=float, default=0.0, help="Minimum optical depth filter")
    parser.add_argument("--xaxis", choices=["R", "f"], default="R", help="X-axis for R-f plot")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases: List[ECECaseResult] = []
    for i, nc in enumerate(args.nc_files):
        lbl = args.labels[i] if (args.labels and i < len(args.labels)) else None
        cases.append(load_ece_case(nc, name=lbl, allowed_statuses=args.allowed_status))

    rf_png = plot_rf_comparison_png(
        cases,
        out_dir / "rf_plot.png",
        allowed_statuses=args.allowed_status,
        min_tau=args.min_tau,
        x_axis=args.xaxis,
    )
    ov_png = plot_4panel_overview_png(
        cases,
        out_dir / "overview_4panel.png",
        allowed_statuses=args.allowed_status,
        min_tau=args.min_tau,
    )
    prof_pngs = []
    for c in cases:
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in c.name)
        prof_pngs.append(plot_emission_profiles_png(c, out_dir / f"profiles_{safe}.png", allowed_statuses=args.allowed_status))

    csvs = export_csvs(cases, out_dir, allowed_statuses=args.allowed_status, min_tau=args.min_tau)
    html = export_standalone_html(cases, out_dir / "interactive_report.html", allowed_statuses=args.allowed_status, min_tau=args.min_tau)

    print("=== GENRAY ECE CLI Report Generated ===")
    print(f"  Output dir : {out_dir.resolve()}")
    print(f"  R-f plot   : {rf_png.name}")
    print(f"  Overview   : {ov_png.name}")
    print(f"  Profiles   : {', '.join(p.name for p in prof_pngs)}")
    print(f"  CSVs       : {', '.join(p.name for p in csvs)}")
    if html:
        print(f"  HTML report: {html.name}")
    print("\n--- Summary ---")
    for row in [summarize_case(c, args.allowed_status, args.min_tau) for c in cases]:
        print(" ", row)


if __name__ == "__main__":
    main()
