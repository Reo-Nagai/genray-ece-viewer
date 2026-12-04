#!/usr/bin/env python3
"""
GENRAY ECE & Reflectometry Desktop Workbench (v2 — tkinter + matplotlib)

Clean, publication-grade native desktop GUI for Tokamak ECE analysis:
- Zero extra dependencies: Python stdlib (tkinter) + numpy, scipy, matplotlib.
- Persistent workspace paths via ece_settings.json (survives code updates).
- Full 7-tab architecture:
    1. R-f Map (exact LOS cold f_ce + relativistic gamma(Te) theoretical band)
    2. Emission Profile (scrollable multi-frequency overlay + FWHM)
    3. Ray Geometry (Poloidal R-Z + Toroidal Top-Down X-Y + Multi-Case same-freq
       overlay + Vacuum Vessel Wall + interactive Antenna/Reflectometer LOS designer)
    4. Te(rho) & Plasma Profiles (signed/unsigned rho accuracy + error metrics +
       2x2 input plasma profile overview)
    5. Cutoff & Spectra (accessibility map, Stix N_perp^2 & N_par, GENRAY
       netcdfr3d.f:5631 bug warning, plus T_rad / tau / FWHM spectra)
    6. Status & Data (filter diagnostics + CSV export)
    7. Run GENRAY (full id=1..15 & iabsorp=1..12, auto folder naming + overwrite
       guard, interleaved-parallel workers, live streaming log & ETA)

Launch:
    python3 ece_gui.py
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np

from ece_cli import (
    PALETTE,
    export_csvs,
    plot_4panel_overview_png,
    plot_emission_profiles_png,
    plot_rf_comparison_png,
)
from ece_core import (
    DEFAULT_ALLOWED_STATUSES,
    ECECaseResult,
    GENRAY_IABSORP_OPTIONS,
    GENRAY_ID_OPTIONS,
    RAY_STATUS_DESCRIPTIONS,
    compute_analytical_dispersion_along_ray,
    compute_characteristic_frequencies,
    compute_te_rho_error_metrics,
    extract_los_exact_fce_and_te,
    ideal_resonance_f_ghz,
    load_ece_case,
    parse_geqdsk,
    parse_wall_csv,
    point_filter_status,
    read_genray_dat_defaults,
    relativistic_resonance_band,
    run_genray_parallel,
    summarize_case,
)


def _apply_mpl_scientific_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#cccccc",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.6,
            "font.size": 10.0,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 8.8,
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def _freq_color_hex(idx: int, total: int) -> str:
    cmap = plt.get_cmap("turbo" if total > 8 else "tab10")
    if total <= 8:
        rgba = cmap(idx % 10)
    else:
        rgba = cmap(0.08 + 0.84 * (idx / max(1, total - 1)))
    return "#{:02x}{:02x}{:02x}".format(int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))


def _format_num_compact(val: float, decimals: int = 2) -> str:
    s = f"{val:.{decimals}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s


class ScrollableFrame(tk.Frame):
    """Reusable vertically & horizontally scrollable container with cross-platform wheel support."""

    def __init__(self, parent: tk.Widget, bg: str = "#ffffff", height: Optional[int] = None) -> None:
        super().__init__(parent, bg=bg)
        self.bg = bg
        canvas_kw: Dict[str, Any] = {"bg": bg, "highlightthickness": 0}
        if height is not None:
            canvas_kw["height"] = height
        self.canvas = tk.Canvas(self, **canvas_kw)
        self.vsb = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.hsb = ttk.Scrollbar(self, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.inner = tk.Frame(self.canvas, bg=bg)

        self._win_id = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=self.vsb.set, xscrollcommand=self.hsb.set)

        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.vsb.grid(row=0, column=1, sticky="ns")
        self.hsb.grid(row=1, column=0, sticky="ew")
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

        self.inner.bind("<Configure>", self._on_inner_configure)
        self.canvas.bind("<Enter>", self._bind_wheel)
        self.canvas.bind("<Leave>", self._unbind_wheel)
        self.inner.bind("<Enter>", self._bind_wheel)
        self.inner.bind("<Leave>", self._unbind_wheel)

    def _on_inner_configure(self, _event: Any = None) -> None:
        bbox = self.canvas.bbox("all")
        if bbox is not None:
            self.canvas.configure(scrollregion=bbox)

    def _on_mousewheel(self, event: Any) -> None:
        shift_held = bool(getattr(event, "state", 0) & 0x0001)
        if sys.platform == "darwin":
            delta = -int(event.delta)
            if delta == 0:
                delta = -1 if event.delta > 0 else 1
        else:
            delta = int(-1 * (event.delta / 120)) if event.delta else 0
        if delta != 0:
            if shift_held:
                self.canvas.xview_scroll(delta, "units")
            else:
                self.canvas.yview_scroll(delta, "units")

    def _on_linux_up(self, event: Any) -> None:
        if bool(getattr(event, "state", 0) & 0x0001):
            self.canvas.xview_scroll(-3, "units")
        else:
            self.canvas.yview_scroll(-3, "units")

    def _on_linux_down(self, event: Any) -> None:
        if bool(getattr(event, "state", 0) & 0x0001):
            self.canvas.xview_scroll(3, "units")
        else:
            self.canvas.yview_scroll(3, "units")

    def _bind_wheel(self, _event: Any = None) -> None:
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind_all("<Button-4>", self._on_linux_up)
        self.canvas.bind_all("<Button-5>", self._on_linux_down)

    def _unbind_wheel(self, _event: Any = None) -> None:
        self.canvas.unbind_all("<MouseWheel>")
        self.canvas.unbind_all("<Button-4>")
        self.canvas.unbind_all("<Button-5>")

    def clear(self) -> None:
        for child in self.inner.winfo_children():
            child.destroy()
        self.canvas.yview_moveto(0.0)
        self.canvas.xview_moveto(0.0)


class ECEDesktopApp(tk.Tk):
    def __init__(self, initial_dir: Optional[Path] = None) -> None:
        super().__init__()
        _apply_mpl_scientific_style()

        self.title("GENRAY ECE Workbench (v2)")
        self.geometry("1460x900")
        self.minsize(1140, 720)
        self.configure(bg="#f4f5f7")

        self._configure_ttk_theme()

        self.script_dir = Path(__file__).resolve().parent
        self.settings_path = self.script_dir / "ece_settings.json"
        saved = self._load_settings()

        default_dir = initial_dir or Path(saved.get("scan_dir", str(self.script_dir.parent / "demo_runs")))
        if not default_dir.exists():
            default_dir = self.script_dir.parent

        # Application state
        self.scan_dir_var = tk.StringVar(value=str(default_dir))
        self.eqdsk_override_path: Optional[str] = saved.get("eqdsk_override") or None
        self.wall_override_path: Optional[str] = saved.get("wall_override") or None
        self.cases_map: Dict[str, ECECaseResult] = {}
        self.case_vars: Dict[str, tk.BooleanVar] = {}
        self.manual_nc_paths: List[Path] = []
        self.skipped_nc_errors: List[Tuple[str, str]] = []
        self._saved_settings = saved
        self._stop_event: Optional[threading.Event] = None
        self._updating_auto_name = False

        # Global filter & display state
        self.status_vars: Dict[int, tk.BooleanVar] = {
            2: tk.BooleanVar(value=True),
            3: tk.BooleanVar(value=True),
            4: tk.BooleanVar(value=True),
        }
        self.allow_other_status_var = tk.BooleanVar(value=False)
        self.min_tau_var = tk.DoubleVar(value=0.0)
        self.axis_mode_var = tk.StringVar(value="R")
        self.show_wall_var = tk.BooleanVar(value=False)
        self.panel_visible = True

        # Tab 1 (R-f Map) overlay options
        self.harm_vars: Dict[int, tk.BooleanVar] = {
            1: tk.BooleanVar(value=True),
            2: tk.BooleanVar(value=True),
            3: tk.BooleanVar(value=True),
        }
        self.show_cold_exact_var = tk.BooleanVar(value=True)
        self.show_rel_band_var = tk.BooleanVar(value=True)
        self.show_simple_1r_var = tk.BooleanVar(value=False)
        self.show_axis_line_var = tk.BooleanVar(value=True)
        self.show_multi_var = tk.BooleanVar(value=True)

        # Shared active inspection case
        self.inspect_case_var = tk.StringVar(value="")

        # Tab 2 (Emission Profile) state
        self.prof_freq_vars: List[tk.BooleanVar] = []
        self.prof_show_fwhm_var = tk.BooleanVar(value=True)

        # Tab 3 (Ray Geometry R-Z / X-Y + LOS Designer) state
        self.rz_freq_vars: List[tk.BooleanVar] = []
        self.rz_view_mode_var = tk.StringVar(value="rz")        # "rz", "xy", "both"
        self.rz_compare_mode_var = tk.StringVar(value="single")  # "single", "multi"
        self.rz_target_freq_var = tk.DoubleVar(value=170.0)
        self.rz_aspect_var = tk.StringVar(value="stretch")
        self.rz_z_margin_var = tk.DoubleVar(value=0.35)
        self.rz_show_fwhm_var = tk.BooleanVar(value=True)
        self.rz_show_peaks_var = tk.BooleanVar(value=True)
        self.rz_show_lcfs_var = tk.BooleanVar(value=True)
        self.rz_show_wall_var = tk.BooleanVar(value=True)
        # Interactive Antenna / Reflectometer LOS Designer
        self.los_design_var = tk.BooleanVar(value=False)
        self.los_snap_wall_var = tk.BooleanVar(value=True)
        self.los_rst_var = tk.DoubleVar(value=8.704)
        self.los_zst_var = tk.DoubleVar(value=0.7625)
        self.los_betast_var = tk.DoubleVar(value=0.0)
        self.los_alfast_var = tk.DoubleVar(value=180.0)
        self._rz_poloidal_axes: List[Any] = []

        # Tab 4 (Te(rho) & Plasma Profiles) state
        self.tab4_subview_var = tk.StringVar(value="terho")       # "terho", "profiles"
        self.terho_signed_var = tk.BooleanVar(value=True)
        self.terho_err_unit_var = tk.StringVar(value="pct")       # "pct", "kev"
        self.terho_show_fwhm_var = tk.BooleanVar(value=True)
        self.terho_show_cold_var = tk.BooleanVar(value=False)

        # Tab 5 (Cutoff & Spectra) state
        self.tab5_subview_var = tk.StringVar(value="cutoff")      # "cutoff", "spectra"
        self.cutoff_plot_mode_var = tk.StringVar(value="all")     # "all", "map", "nperp", "npar"
        self.cutoff_wave_mode_var = tk.StringVar(value="auto")    # "auto", "O", "X"
        self.cutoff_show_raw_var = tk.BooleanVar(value=False)
        self.cutoff_freq_vars: List[tk.BooleanVar] = []
        self.spectra_mode_var = tk.StringVar(value="all")

        # Tab 6 (Status & Data) state
        self.status_case_var = tk.StringVar(value="")

        # Build UI layout
        self._build_top_bar()
        self._build_main_body()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Load initial cases and defaults
        self.reload_cases()
        self._load_base_dat_defaults(silent=True)

    # =========================================================================
    # Settings Persistence (survives code updates on office PC!)
    # =========================================================================
    def _load_settings(self) -> Dict[str, Any]:
        if self.settings_path.exists():
            try:
                data = json.loads(self.settings_path.read_text(encoding="utf-8"))
                return data if isinstance(data, dict) else {}
            except Exception:
                return {}
        return {}

    def _save_settings(self) -> None:
        data = {
            "scan_dir": self.scan_dir_var.get(),
            "eqdsk_override": self.eqdsk_override_path or "",
            "wall_override": self.wall_override_path or "",
            "xgenray_bin": self.run_xgenray_var.get() if hasattr(self, "run_xgenray_var") else "",
            "base_dat": self.run_base_dat_var.get() if hasattr(self, "run_base_dat_var") else "",
            "out_root": self.run_out_root_var.get() if hasattr(self, "run_out_root_var") else "",
            "n_workers": self.run_workers_var.get() if hasattr(self, "run_workers_var") else "4",
            "timeout_sec": self.run_timeout_var.get() if hasattr(self, "run_timeout_var") else "1800",
            "stall_sec": self.run_stall_var.get() if hasattr(self, "run_stall_var") else "300",
            "adaptive_timeout": bool(self.run_adaptive_var.get()) if hasattr(self, "run_adaptive_var") else True,
        }
        try:
            self.settings_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass

    def _on_close(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
        self._save_settings()
        self.destroy()

    def _configure_ttk_theme(self) -> None:
        style = ttk.Style(self)
        for theme in ("clam", "alt", "default"):
            if theme in style.theme_names():
                style.theme_use(theme)
                break
        style.configure("TFrame", background="#f4f5f7")
        style.configure("White.TFrame", background="#ffffff")
        style.configure("TLabel", background="#f4f5f7", foreground="#1a1a1a", font=("Helvetica", 10))
        style.configure("White.TLabel", background="#ffffff", foreground="#1a1a1a", font=("Helvetica", 9))
        style.configure("Header.TLabel", background="#f4f5f7", foreground="#111111", font=("Helvetica", 10, "bold"))
        style.configure("Warn.TLabel", background="#fff3cd", foreground="#7a4f01", font=("Helvetica", 9, "bold"))
        style.configure("TCheckbutton", background="#f4f5f7", foreground="#1a1a1a", font=("Helvetica", 9))
        style.configure("White.TCheckbutton", background="#ffffff", foreground="#1a1a1a", font=("Helvetica", 9))
        style.configure("WhiteNG.TCheckbutton", background="#ffffff", foreground="#b3261e", font=("Helvetica", 9))
        style.configure("TRadiobutton", background="#f4f5f7", foreground="#1a1a1a", font=("Helvetica", 9))
        style.configure("TLabelframe", background="#f4f5f7", foreground="#222222")
        style.configure("TLabelframe.Label", background="#f4f5f7", foreground="#111111", font=("Helvetica", 9, "bold"))
        style.configure("TNotebook", background="#f4f5f7", borderwidth=0)
        style.configure("TNotebook.Tab", padding=[10, 5], font=("Helvetica", 9))
        style.configure("Treeview", font=("Helvetica", 9), rowheight=22)
        style.configure("Treeview.Heading", font=("Helvetica", 9, "bold"))

    # =========================================================================
    # Top Bar & Main Split
    # =========================================================================
    def _build_top_bar(self) -> None:
        top = ttk.Frame(self, padding=(10, 6))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="GENRAY ECE Workbench", font=("Helvetica", 12, "bold")).pack(side=tk.LEFT)
        self.status_bar_lbl = ttk.Label(top, text="  |  Ready", foreground="#555555")
        self.status_bar_lbl.pack(side=tk.LEFT, padx=(6, 0))

        self.skipped_btn = ttk.Button(top, text="Skipped Files", command=self._show_skipped_files)

        self.toggle_panel_btn = ttk.Button(top, text="Hide Panel >>", width=14, command=self.toggle_right_panel)
        self.toggle_panel_btn.pack(side=tk.RIGHT)
        ttk.Button(top, text="Export Report...", width=15, command=self.export_full_report).pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Button(top, text="Reload Data", width=12, command=self.reload_cases).pack(side=tk.RIGHT, padx=(0, 6))

    def _show_skipped_files(self) -> None:
        if not self.skipped_nc_errors:
            messagebox.showinfo("Skipped NetCDF Files", "All scanned .nc files loaded cleanly.")
            return
        lines = [f"- {name}: {err}" for name, err in self.skipped_nc_errors[:25]]
        if len(self.skipped_nc_errors) > 25:
            lines.append(f"... and {len(self.skipped_nc_errors) - 25} more.")
        messagebox.showwarning("Skipped Invalid / Non-ECE NetCDF Files", "\n".join(lines))

    def _build_main_body(self) -> None:
        self.body = ttk.Frame(self, padding=(8, 0, 8, 8))
        self.body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(self.body)
        self.notebook.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.right_panel = ttk.Frame(self.body, width=238, padding=(8, 0, 0, 0))
        self.right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        self.right_panel.pack_propagate(False)

        self._build_right_panel()
        self._build_tab_rf()
        self._build_tab_profile()
        self._build_tab_rz()
        self._build_tab_terho_profiles()
        self._build_tab_cutoff_spectra()
        self._build_tab_status()
        self._build_tab_launcher()

        self.notebook.bind("<<NotebookTabChanged>>", lambda _e: self.refresh_current_tab())

    def toggle_right_panel(self) -> None:
        if self.panel_visible:
            self.right_panel.pack_forget()
            self.toggle_panel_btn.configure(text="<< Show Panel")
            self.panel_visible = False
        else:
            self.right_panel.pack(side=tk.RIGHT, fill=tk.Y)
            self.toggle_panel_btn.configure(text="Hide Panel >>")
            self.panel_visible = True

    def _build_right_panel(self) -> None:
        f_data = ttk.LabelFrame(self.right_panel, text="Data Source", padding=6)
        f_data.pack(fill=tk.X, pady=(0, 6))

        ttk.Entry(f_data, textvariable=self.scan_dir_var, font=("Helvetica", 9)).pack(fill=tk.X, pady=(0, 4))
        btn_row = ttk.Frame(f_data)
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="Folder...", command=self.browse_folder).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3))
        ttk.Button(btn_row, text="Add .nc...", command=self.add_nc_file).pack(side=tk.LEFT, fill=tk.X, expand=True)

        f_cases = ttk.LabelFrame(self.right_panel, text="Loaded Cases", padding=6)
        f_cases.pack(fill=tk.BOTH, expand=True, pady=(0, 6))

        sel_row = ttk.Frame(f_cases)
        sel_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Button(sel_row, text="All", width=6, command=lambda: self._set_all_cases(True)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(sel_row, text="None", width=6, command=lambda: self._set_all_cases(False)).pack(side=tk.LEFT)

        self.cases_scroll = ScrollableFrame(f_cases, bg="#f4f5f7", height=130)
        self.cases_scroll.pack(fill=tk.BOTH, expand=True)

        f_filt = ttk.LabelFrame(self.right_panel, text="Quality Filter", padding=6)
        f_filt.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(f_filt, text="Allowed iray_status_nc:", font=("Helvetica", 9)).pack(anchor="w")
        st_row = ttk.Frame(f_filt)
        st_row.pack(fill=tk.X, pady=(2, 4))
        for code in (2, 3, 4):
            ttk.Checkbutton(
                st_row, text=str(code), variable=self.status_vars[code], command=self._on_quality_filter_changed
            ).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Checkbutton(
            st_row, text="Other", variable=self.allow_other_status_var, command=self._on_quality_filter_changed
        ).pack(side=tk.LEFT)

        tau_row = ttk.Frame(f_filt)
        tau_row.pack(fill=tk.X)
        ttk.Label(tau_row, text="Min tau:", font=("Helvetica", 9)).pack(side=tk.LEFT)
        tau_spin = ttk.Spinbox(
            tau_row,
            from_=0.0,
            to=20.0,
            increment=0.5,
            textvariable=self.min_tau_var,
            width=7,
            command=self._on_quality_filter_changed,
        )
        tau_spin.pack(side=tk.RIGHT)
        tau_spin.bind("<Return>", lambda _e: self._on_quality_filter_changed())

        f_opt = ttk.LabelFrame(self.right_panel, text="Display Options", padding=6)
        f_opt.pack(fill=tk.X)

        ax_row = ttk.Frame(f_opt)
        ax_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Radiobutton(ax_row, text="X=R, Y=f", value="R", variable=self.axis_mode_var, command=self.refresh_all_views).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(ax_row, text="X=f, Y=R", value="f", variable=self.axis_mode_var, command=self.refresh_all_views).pack(side=tk.LEFT)

        ttk.Checkbutton(
            f_opt, text="Show wall-reflected T_rad", variable=self.show_wall_var, command=self.refresh_all_views
        ).pack(anchor="w")

    # =========================================================================
    # Helpers: Matplotlib Canvas, Swatches, Safe Draw Wrapper
    # =========================================================================
    def _create_mpl_canvas(self, parent: ttk.Frame) -> Tuple[Figure, FigureCanvasTkAgg, NavigationToolbar2Tk]:
        fig = Figure(figsize=(9.0, 5.7), dpi=100, facecolor="#ffffff")
        canvas = FigureCanvasTkAgg(fig, master=parent)
        toolbar_frame = ttk.Frame(parent)
        toolbar_frame.pack(side=tk.TOP, fill=tk.X)
        toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
        toolbar.update()
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        return fig, canvas, toolbar

    @staticmethod
    def _make_swatch(parent: tk.Widget, color: str, style: str = "solid") -> tk.Canvas:
        cv = tk.Canvas(parent, width=22, height=14, bg="#ffffff", highlightthickness=0)
        if style == "solid":
            cv.create_line(2, 7, 20, 7, fill=color, width=2.2)
            cv.create_oval(8, 4, 14, 10, fill=color, outline=color)
        elif style == "dashed":
            cv.create_line(2, 7, 20, 7, fill=color, width=1.6, dash=(4, 2))
        elif style == "dotted":
            cv.create_line(2, 7, 20, 7, fill=color, width=1.6, dash=(2, 2))
        elif style == "band":
            cv.create_rectangle(2, 3, 20, 11, fill=color, outline=color)
        elif style == "circle":
            cv.create_oval(6, 2, 16, 12, outline=color, width=2.0)
        return cv

    @staticmethod
    def _draw_canvas_error(fig: Figure, canvas: FigureCanvasTkAgg, title: str, exc: Exception) -> None:
        fig.clear()
        ax = fig.add_subplot(111)
        ax.axis("off")
        ax.text(
            0.5,
            0.5,
            f"Plot error ({title}):\n{exc}",
            ha="center",
            va="center",
            color="#a51d2d",
            fontsize=10,
            transform=ax.transAxes,
        )
        canvas.draw_idle()

    # =========================================================================
    # TAB 1: R-f Map + Cold & Relativistic Theory Overlays
    # =========================================================================
    def _build_tab_rf(self) -> None:
        tab = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(tab, text="1. R-f Map")

        upper = ttk.Frame(tab)
        upper.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        plot_frame = ttk.Frame(upper)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig_rf, self.canvas_rf, _ = self._create_mpl_canvas(plot_frame)

        legend_outer = tk.Frame(upper, bg="#ffffff", highlightbackground="#bbbbbb", highlightthickness=1, width=242)
        legend_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0), pady=(32, 4))
        legend_outer.pack_propagate(False)

        tk.Label(
            legend_outer,
            text="Legend / Series Toggle",
            bg="#f0f2f5",
            fg="#111111",
            font=("Helvetica", 10, "bold"),
            anchor="w",
            padx=8,
            pady=5,
        ).pack(fill=tk.X)

        leg_btns = tk.Frame(legend_outer, bg="#ffffff", padx=6, pady=4)
        leg_btns.pack(fill=tk.X)
        ttk.Button(leg_btns, text="All Cases", width=9, command=lambda: self._set_all_cases(True)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(leg_btns, text="None", width=6, command=lambda: self._set_all_cases(False)).pack(side=tk.LEFT)

        self.rf_legend_scroll = ScrollableFrame(legend_outer, bg="#ffffff")
        self.rf_legend_scroll.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=4)

        tk.Frame(legend_outer, bg="#dddddd", height=1).pack(fill=tk.X, padx=6, pady=4)
        tk.Label(
            legend_outer, text="Theory & Reference Overlays", bg="#ffffff", fg="#333333", font=("Helvetica", 9, "bold"), anchor="w", padx=8
        ).pack(fill=tk.X)

        ref_box = tk.Frame(legend_outer, bg="#ffffff", padx=6, pady=4)
        ref_box.pack(fill=tk.X)

        # Harmonics selector row
        h_row = tk.Frame(ref_box, bg="#ffffff")
        h_row.pack(fill=tk.X, pady=(0, 3))
        tk.Label(h_row, text="n:", bg="#ffffff", fg="#333333", font=("Helvetica", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        for h in (1, 2, 3):
            ttk.Checkbutton(
                h_row, text=f"{h}fce", variable=self.harm_vars[h], style="White.TCheckbutton", command=self.draw_rf_tab
            ).pack(side=tk.LEFT, padx=(0, 4))

        row_ce = tk.Frame(ref_box, bg="#ffffff")
        row_ce.pack(fill=tk.X, pady=1)
        self._make_swatch(row_ce, "#444444", "dashed").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Checkbutton(
            row_ce, text="Cold n*f_ce (exact B_LOS)", variable=self.show_cold_exact_var, style="White.TCheckbutton", command=self.draw_rf_tab
        ).pack(side=tk.LEFT)

        row_rel = tk.Frame(ref_box, bg="#ffffff")
        row_rel.pack(fill=tk.X, pady=1)
        self._make_swatch(row_rel, "#a9cce3", "band").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Checkbutton(
            row_rel, text="Relativistic n*f_ce/gamma(Te)", variable=self.show_rel_band_var, style="White.TCheckbutton", command=self.draw_rf_tab
        ).pack(side=tk.LEFT)

        row_1r = tk.Frame(ref_box, bg="#ffffff")
        row_1r.pack(fill=tk.X, pady=1)
        self._make_swatch(row_1r, "#999999", "dotted").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Checkbutton(
            row_1r, text="Simple 1/R approx", variable=self.show_simple_1r_var, style="White.TCheckbutton", command=self.draw_rf_tab
        ).pack(side=tk.LEFT)

        row_ax = tk.Frame(ref_box, bg="#ffffff")
        row_ax.pack(fill=tk.X, pady=1)
        self._make_swatch(row_ax, "#777777", "dotted").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Checkbutton(
            row_ax, text="Magnetic Axis R_axis", variable=self.show_axis_line_var, style="White.TCheckbutton", command=self.draw_rf_tab
        ).pack(side=tk.LEFT)

        row_mp = tk.Frame(ref_box, bg="#ffffff")
        row_mp.pack(fill=tk.X, pady=1)
        self._make_swatch(row_mp, "#e67e22", "circle").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Checkbutton(
            row_mp, text="Multi-peak (overlap)", variable=self.show_multi_var, style="White.TCheckbutton", command=self.draw_rf_tab
        ).pack(side=tk.LEFT)

        bottom = ttk.Frame(tab, padding=(0, 4, 0, 0))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)

        cols = ("case", "valid", "r_range", "r_span", "f_range", "fwhm_avg", "fwhm_max", "multi", "tau_min")
        self.rf_tree = ttk.Treeview(bottom, columns=cols, show="headings", height=4)
        headers = {
            "case": ("Case", 160),
            "valid": ("Valid / Total", 85),
            "r_range": ("R Range [m]", 125),
            "r_span": ("R Span [m]", 80),
            "f_range": ("Freq [GHz]", 110),
            "fwhm_avg": ("Avg FWHM [cm]", 100),
            "fwhm_max": ("Max FWHM [cm]", 100),
            "multi": ("Multi-peak", 75),
            "tau_min": ("Min tau", 70),
        }
        for c, (label, w) in headers.items():
            self.rf_tree.heading(c, text=label)
            self.rf_tree.column(c, width=w, anchor="center" if c != "case" else "w")
        self.rf_tree.pack(side=tk.LEFT, fill=tk.X, expand=True)

        ttk.Button(bottom, text="Save R-f PNG...", command=self.save_rf_png).pack(side=tk.RIGHT, padx=(6, 0), anchor="n")

    def _rebuild_rf_legend_panel(self) -> None:
        self.rf_legend_scroll.clear()
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        for idx, (name, case) in enumerate(self.cases_map.items()):
            color = PALETTE[idx % len(PALETTE)]
            n_ok = len(case.valid_points(allowed_statuses=allowed, min_tau=min_tau))
            row = tk.Frame(self.rf_legend_scroll.inner, bg="#ffffff")
            row.pack(fill=tk.X, pady=2)
            self._make_swatch(row, color, "solid").pack(side=tk.LEFT, padx=(0, 4))
            ttk.Checkbutton(
                row,
                text=f"{name} ({n_ok}/{case.nfreq})",
                variable=self.case_vars[name],
                style="White.TCheckbutton",
                command=self.refresh_all_views,
            ).pack(side=tk.LEFT, anchor="w")

    # =========================================================================
    # TAB 2: Emission Profile (Scrollable Multi-Frequency Overlay)
    # =========================================================================
    def _build_tab_profile(self) -> None:
        tab = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(tab, text="2. Emission Profile")

        ctrl = ttk.Frame(tab, padding=(4, 2, 4, 4))
        ctrl.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(ctrl, text="Case:").pack(side=tk.LEFT, padx=(0, 4))
        self.prof_case_cb = ttk.Combobox(ctrl, textvariable=self.inspect_case_var, state="readonly", width=24)
        self.prof_case_cb.pack(side=tk.LEFT, padx=(0, 12))
        self.prof_case_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_inspect_case_changed())

        ttk.Checkbutton(
            ctrl, text="Show FWHM markers/shade", variable=self.prof_show_fwhm_var, command=self.draw_profile_tab
        ).pack(side=tk.LEFT, padx=(0, 14))

        self.prof_info_lbl = ttk.Label(ctrl, text="", font=("Helvetica", 10, "bold"), foreground="#222222")
        self.prof_info_lbl.pack(side=tk.LEFT)

        body = ttk.Frame(tab)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        plot_frame = ttk.Frame(body)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig_prof, self.canvas_prof, _ = self._create_mpl_canvas(plot_frame)

        freq_outer = tk.Frame(body, bg="#ffffff", highlightbackground="#bbbbbb", highlightthickness=1, width=255)
        freq_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0), pady=(32, 4))
        freq_outer.pack_propagate(False)

        tk.Label(
            freq_outer,
            text="Frequency Channels (Scrollable)",
            bg="#f0f2f5",
            fg="#111111",
            font=("Helvetica", 9, "bold"),
            anchor="w",
            padx=8,
            pady=5,
        ).pack(fill=tk.X)

        leg_info = tk.Frame(freq_outer, bg="#ffffff", padx=8, pady=4)
        leg_info.pack(fill=tk.X)
        r_h = tk.Frame(leg_info, bg="#ffffff")
        r_h.pack(fill=tk.X)
        self._make_swatch(r_h, "#d62728", "dashed").pack(side=tk.LEFT, padx=(0, 4))
        tk.Label(r_h, text="Half-max (0.5) / FWHM", bg="#ffffff", fg="#333333", font=("Helvetica", 9)).pack(side=tk.LEFT)

        f_btns = tk.Frame(freq_outer, bg="#ffffff", padx=6, pady=4)
        f_btns.pack(fill=tk.X)
        ttk.Button(f_btns, text="All OK", width=6, command=lambda: self._pick_freqs(self.prof_freq_vars, "ok", self.draw_profile_tab)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(f_btns, text="Pick 5", width=6, command=lambda: self._pick_freqs(self.prof_freq_vars, "pick5", self.draw_profile_tab)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(f_btns, text="Pick 10", width=6, command=lambda: self._pick_freqs(self.prof_freq_vars, "pick10", self.draw_profile_tab)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(f_btns, text="None", width=5, command=lambda: self._pick_freqs(self.prof_freq_vars, "none", self.draw_profile_tab)).pack(side=tk.LEFT)

        tk.Frame(freq_outer, bg="#dddddd", height=1).pack(fill=tk.X, padx=6, pady=2)

        self.prof_freq_scroll = ScrollableFrame(freq_outer, bg="#ffffff")
        self.prof_freq_scroll.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _populate_freq_checklist(
        self,
        scroll_widget: ScrollableFrame,
        prev_vars: List[tk.BooleanVar],
        on_toggle: Any,
        reset_mode: str = "ok",
    ) -> List[tk.BooleanVar]:
        scroll_widget.clear()
        case = self.cases_map.get(self.inspect_case_var.get())
        if not case or not case.points:
            return []

        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        n_total = len(case.points)

        prev_vals = [v.get() for v in prev_vars] if (reset_mode == "keep" and len(prev_vars) == n_total) else None
        new_vars: List[tk.BooleanVar] = []

        # Default pick indices if reset_mode == "pick5_any"
        pick5_set: set[int] = set()
        if reset_mode == "pick5_any" and n_total > 0:
            picks = np.linspace(0, n_total - 1, min(5, n_total), dtype=int)
            pick5_set = set(int(k) for k in picks)

        for i, p in enumerate(case.points):
            is_ok, reason = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
            if prev_vals is not None:
                default_on = prev_vals[i]
            elif reset_mode == "pick5_any":
                default_on = (i in pick5_set)
            else:
                default_on = is_ok

            var = tk.BooleanVar(value=default_on)
            new_vars.append(var)

            col = _freq_color_hex(i, n_total)
            row = tk.Frame(scroll_widget.inner, bg="#ffffff")
            row.pack(fill=tk.X, pady=1)

            self._make_swatch(row, col, "solid").pack(side=tk.LEFT, padx=(2, 4))
            txt = f"{p.freq_ghz:5.1f} GHz  [{reason}]"
            style_name = "White.TCheckbutton" if is_ok else "WhiteNG.TCheckbutton"
            ttk.Checkbutton(
                row,
                text=txt,
                variable=var,
                style=style_name,
                command=on_toggle,
            ).pack(side=tk.LEFT, anchor="w")

        return new_vars

    def _pick_freqs(self, freq_vars: List[tk.BooleanVar], mode: str, redraw_cb: Any) -> None:
        case = self.cases_map.get(self.inspect_case_var.get())
        if not case or not freq_vars:
            return
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        if mode == "none":
            for v in freq_vars:
                v.set(False)
        elif mode == "all":
            for v in freq_vars:
                v.set(True)
        elif mode == "ok":
            for i, p in enumerate(case.points):
                if i < len(freq_vars):
                    freq_vars[i].set(point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)[0])
        elif mode == "ng":
            for i, p in enumerate(case.points):
                if i < len(freq_vars):
                    freq_vars[i].set(not point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)[0])
        elif mode in ("pick5", "pick10"):
            k_pick = 5 if mode == "pick5" else 10
            ok_idx = [
                i for i, p in enumerate(case.points)
                if point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)[0]
            ]
            pool = ok_idx if ok_idx else list(range(len(case.points)))
            for v in freq_vars:
                v.set(False)
            if pool:
                picks = np.linspace(0, len(pool) - 1, min(k_pick, len(pool)), dtype=int)
                for k in picks:
                    freq_vars[pool[int(k)]].set(True)
        redraw_cb()

    # =========================================================================
    # TAB 3: Ray Geometry (Poloidal R-Z / Toroidal X-Y / Multi-Case Same Freq + LOS Designer)
    # =========================================================================
    def _build_tab_rz(self) -> None:
        tab = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(tab, text="3. Ray Geometry (R-Z / X-Y)")

        # Row 1: View & Compare Controls
        ctrl1 = ttk.Frame(tab, padding=(4, 2, 4, 2))
        ctrl1.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(ctrl1, text="View:", font=("Helvetica", 9, "bold")).pack(side=tk.LEFT, padx=(0, 3))
        for txt, val in [("Poloidal (R-Z)", "rz"), ("Toroidal Top-Down (X-Y)", "xy"), ("Both (R-Z & X-Y)", "both")]:
            ttk.Radiobutton(ctrl1, text=txt, value=val, variable=self.rz_view_mode_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Separator(ctrl1, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        ttk.Label(ctrl1, text="Mode:", font=("Helvetica", 9, "bold")).pack(side=tk.LEFT, padx=(0, 3))
        ttk.Radiobutton(
            ctrl1, text="Single Case / Multi-Freq", value="single", variable=self.rz_compare_mode_var, command=self._on_rz_compare_mode_changed
        ).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Radiobutton(
            ctrl1, text="Multi-Case / Same Freq", value="multi", variable=self.rz_compare_mode_var, command=self._on_rz_compare_mode_changed
        ).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Label(ctrl1, text="Target f [GHz]:").pack(side=tk.LEFT, padx=(2, 2))
        self.rz_target_freq_spin = ttk.Spinbox(
            ctrl1, from_=10.0, to=600.0, increment=5.0, textvariable=self.rz_target_freq_var, width=6, command=self.draw_rz_tab
        )
        self.rz_target_freq_spin.pack(side=tk.LEFT, padx=(0, 6))
        self.rz_target_freq_spin.bind("<Return>", lambda _e: self.draw_rz_tab())

        self.rz_info_lbl = ttk.Label(ctrl1, text="", font=("Helvetica", 9, "bold"), foreground="#333333")
        self.rz_info_lbl.pack(side=tk.RIGHT)

        # Row 2: Case, Aspect, Vessel/Wall Overlays
        ctrl2 = ttk.Frame(tab, padding=(4, 1, 4, 3))
        ctrl2.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(ctrl2, text="Case:").pack(side=tk.LEFT, padx=(0, 4))
        self.rz_case_cb = ttk.Combobox(ctrl2, textvariable=self.inspect_case_var, state="readonly", width=21)
        self.rz_case_cb.pack(side=tk.LEFT, padx=(0, 8))
        self.rz_case_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_inspect_case_changed())

        ttk.Radiobutton(ctrl2, text="Stretch Z", value="stretch", variable=self.rz_aspect_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Radiobutton(ctrl2, text="1:1", value="equal", variable=self.rz_aspect_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Label(ctrl2, text="Z±[m]:").pack(side=tk.LEFT, padx=(0, 2))
        zm_spin = ttk.Spinbox(
            ctrl2, from_=0.05, to=3.0, increment=0.1, textvariable=self.rz_z_margin_var, width=4, command=self.draw_rz_tab
        )
        zm_spin.pack(side=tk.LEFT, padx=(0, 6))
        zm_spin.bind("<Return>", lambda _e: self.draw_rz_tab())

        ttk.Checkbutton(ctrl2, text="FWHM", variable=self.rz_show_fwhm_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Checkbutton(ctrl2, text="Peaks", variable=self.rz_show_peaks_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Checkbutton(ctrl2, text="LCFS", variable=self.rz_show_lcfs_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Checkbutton(ctrl2, text="Vessel Wall", variable=self.rz_show_wall_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 6))

        ttk.Button(ctrl2, text="eqdsk...", width=8, command=self.browse_eqdsk_override).pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(ctrl2, text="Wall CSV...", width=10, command=self.browse_wall_override).pack(side=tk.LEFT, padx=(0, 6))

        self.rz_wall_lbl = ttk.Label(ctrl2, text="", font=("Helvetica", 8), foreground="#555555")
        self.rz_wall_lbl.pack(side=tk.LEFT)

        # Bottom slim bar: Interactive Antenna / Reflectometer LOS Designer
        los_bar = ttk.LabelFrame(tab, text="Antenna / Reflectometer LOS Designer (Poloidal R-Z Click + Numerical Fine-Tune)", padding=(6, 3))
        los_bar.pack(side=tk.BOTTOM, fill=tk.X, pady=(4, 0))

        ttk.Checkbutton(
            los_bar, text="Enable LOS Designer", variable=self.los_design_var, command=self.draw_rz_tab
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Checkbutton(
            los_bar, text="Snap to Wall", variable=self.los_snap_wall_var
        ).pack(side=tk.LEFT, padx=(0, 8))

        for lbl, var, lo, hi, inc in [
            ("rst [m]:", self.los_rst_var, 0.5, 20.0, 0.05),
            ("zst [m]:", self.los_zst_var, -8.0, 8.0, 0.05),
            ("betast [deg]:", self.los_betast_var, -89.0, 89.0, 1.0),
            ("alfast [deg]:", self.los_alfast_var, 0.0, 360.0, 2.0),
        ]:
            ttk.Label(los_bar, text=lbl, font=("Helvetica", 9)).pack(side=tk.LEFT, padx=(2, 2))
            sp = ttk.Spinbox(los_bar, from_=lo, to=hi, increment=inc, textvariable=var, width=6, command=self.draw_rz_tab)
            sp.pack(side=tk.LEFT, padx=(0, 6))
            sp.bind("<Return>", lambda _e: self.draw_rz_tab())

        ttk.Button(los_bar, text="Sync Case", width=9, command=self._sync_los_from_case).pack(side=tk.LEFT, padx=(2, 4))
        ttk.Button(los_bar, text="Apply to Tab 7 (Run)", width=17, command=self._apply_los_to_launcher).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(
            los_bar, text="Click R-Z: set (rst,zst) | Shift+Click: aim betast", font=("Helvetica", 8), foreground="#555555"
        ).pack(side=tk.RIGHT)

        # Main plot + right scrollable frequency list
        body = ttk.Frame(tab)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        plot_frame = ttk.Frame(body)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig_rz, self.canvas_rz, self.toolbar_rz = self._create_mpl_canvas(plot_frame)
        self.canvas_rz.mpl_connect("button_press_event", self._on_rz_canvas_click)

        self.rz_side_outer = tk.Frame(body, bg="#ffffff", highlightbackground="#bbbbbb", highlightthickness=1, width=250)
        self.rz_side_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0), pady=(32, 4))
        self.rz_side_outer.pack_propagate(False)

        tk.Label(
            self.rz_side_outer,
            text="Rays / Frequencies (Scrollable)",
            bg="#f0f2f5",
            fg="#111111",
            font=("Helvetica", 9, "bold"),
            anchor="w",
            padx=8,
            pady=5,
        ).pack(fill=tk.X)

        leg_note = tk.Frame(self.rz_side_outer, bg="#ffffff", padx=8, pady=4)
        leg_note.pack(fill=tk.X)
        tk.Label(leg_note, text="Thin: ray path | Thick: FWHM zone", bg="#ffffff", fg="#444444", font=("Helvetica", 8), anchor="w").pack(fill=tk.X)
        tk.Label(leg_note, text="Green: LCFS | Black: Vessel Wall", bg="#ffffff", fg="#2e7d32", font=("Helvetica", 8), anchor="w").pack(fill=tk.X)
        tk.Label(leg_note, text="Multi-Case mode uses Right Panel cases", bg="#ffffff", fg="#1f4e79", font=("Helvetica", 8), anchor="w").pack(fill=tk.X)

        f_btns = tk.Frame(self.rz_side_outer, bg="#ffffff", padx=6, pady=4)
        f_btns.pack(fill=tk.X)
        ttk.Button(f_btns, text="All OK", width=6, command=lambda: self._pick_freqs(self.rz_freq_vars, "ok", self.draw_rz_tab)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(f_btns, text="Pick 5", width=6, command=lambda: self._pick_freqs(self.rz_freq_vars, "pick5", self.draw_rz_tab)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(f_btns, text="Pick 10", width=6, command=lambda: self._pick_freqs(self.rz_freq_vars, "pick10", self.draw_rz_tab)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(f_btns, text="None", width=5, command=lambda: self._pick_freqs(self.rz_freq_vars, "none", self.draw_rz_tab)).pack(side=tk.LEFT)

        tk.Frame(self.rz_side_outer, bg="#dddddd", height=1).pack(fill=tk.X, padx=6, pady=2)

        self.rz_freq_scroll = ScrollableFrame(self.rz_side_outer, bg="#ffffff")
        self.rz_freq_scroll.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _on_rz_compare_mode_changed(self) -> None:
        self.draw_rz_tab()

    def browse_eqdsk_override(self) -> None:
        p = filedialog.askopenfilename(title="Select g-eqdsk equilibrium file (for LCFS & vessel wall)")
        if not p:
            return
        geq = parse_geqdsk(p)
        if geq is None:
            messagebox.showerror("eqdsk Error", f"Could not parse g-eqdsk geometry from:\n{p}")
            return
        self.eqdsk_override_path = p
        self._save_settings()
        self.reload_cases()

    def browse_wall_override(self) -> None:
        p = filedialog.askopenfilename(
            title="Select Vacuum Vessel Wall CSV / TXT (2 columns: R Z)",
            filetypes=[("CSV / Text", "*.csv *.txt *.dat"), ("All files", "*.*")],
        )
        if not p:
            return
        rw, zw = parse_wall_csv(p)
        if rw is None or zw is None:
            messagebox.showerror("Wall CSV Error", f"Could not parse (R, Z) coordinates from:\n{p}")
            return
        self.wall_override_path = p
        self._save_settings()
        self.reload_cases()

    def _sync_los_from_case(self) -> None:
        case = self.cases_map.get(self.inspect_case_var.get())
        if not case:
            return
        dd = case.meta.get("dat_defaults", {})
        r0 = dd.get("rst(1)") or dd.get("rst")
        z0 = dd.get("zst(1)") or dd.get("zst")
        a0 = dd.get("alfast(1)") or dd.get("alfast")
        b0 = dd.get("betast(1)") or dd.get("betast")
        try:
            if r0 is not None:
                self.los_rst_var.set(round(float(r0), 4))
            elif np.isfinite(case.meta.get("r_starting_m", np.nan)):
                self.los_rst_var.set(round(float(case.meta["r_starting_m"]), 4))
            if z0 is not None:
                self.los_zst_var.set(round(float(z0), 4))
            elif np.isfinite(case.meta.get("z_starting_m", np.nan)):
                self.los_zst_var.set(round(float(case.meta["z_starting_m"]), 4))
            if a0 is not None:
                self.los_alfast_var.set(round(float(a0), 2))
            if b0 is not None:
                self.los_betast_var.set(round(float(b0), 2))
        except Exception:
            pass
        self.los_design_var.set(True)
        self.draw_rz_tab()

    def _apply_los_to_launcher(self) -> None:
        self.run_rst_var.set(f"{float(self.los_rst_var.get()):.4f}")
        self.run_zst_var.set(f"{float(self.los_zst_var.get()):.4f}")
        self.run_betast_var.set(f"{float(self.los_betast_var.get()):.2f}")
        self.run_alfast_var.set(f"{float(self.los_alfast_var.get()):.2f}")
        self.run_use_los_var.set(True)
        self._update_auto_case_name()
        self.notebook.select(6)  # Tab 7 (0-indexed 6)

    def _on_rz_canvas_click(self, event: Any) -> None:
        if not self.los_design_var.get():
            return
        if self.toolbar_rz.mode:  # Ignore clicks while user is zooming/panning
            return
        if event.inaxes is None or event.inaxes not in self._rz_poloidal_axes:
            return
        if event.xdata is None or event.ydata is None:
            return
        r_click, z_click = float(event.xdata), float(event.ydata)
        key = str(getattr(event, "key", "") or "").lower()

        if "shift" in key:
            # Aim betast from current (rst, zst) toward clicked point
            rst = float(self.los_rst_var.get())
            zst = float(self.los_zst_var.get())
            dr = r_click - rst
            dz = z_click - zst
            if abs(dr) > 1e-6 or abs(dz) > 1e-6:
                # In GENRAY raypatt='genray': inward (-R) horizontal corresponds to alfast=180, betast=0.
                # Positive betast tilts toward +Z.
                beta_deg = float(np.degrees(np.arctan2(dz, abs(dr))))
                self.los_betast_var.set(round(beta_deg, 2))
                # If aiming outward (+R) from HFS, set alfast=0; if aiming inward (-R) from LFS, set alfast=180
                cur_a = float(self.los_alfast_var.get())
                if dr > 0 and abs(cur_a - 180.0) < 45.0:
                    self.los_alfast_var.set(0.0)
                elif dr < 0 and abs(cur_a) < 45.0:
                    self.los_alfast_var.set(180.0)
        else:
            # Set antenna position (rst, zst), optionally snapping to vessel wall polygon
            case = self.cases_map.get(self.inspect_case_var.get())
            if self.los_snap_wall_var.get() and case is not None and case.r_wall_m is not None and case.z_wall_m is not None and len(case.r_wall_m) >= 3:
                rw, zw = case.r_wall_m, case.z_wall_m
                # Snap to nearest point on wall polygon segments
                best_d2 = float("inf")
                best_r, best_z = r_click, z_click
                for j in range(len(rw) - 1):
                    r1, z1 = float(rw[j]), float(zw[j])
                    r2, z2 = float(rw[j + 1]), float(zw[j + 1])
                    vr, vz = r2 - r1, z2 - z1
                    seg2 = vr * vr + vz * vz
                    if seg2 < 1e-12:
                        t = 0.0
                    else:
                        t = max(0.0, min(1.0, ((r_click - r1) * vr + (z_click - z1) * vz) / seg2))
                    pr, pz = r1 + t * vr, z1 + t * vz
                    d2 = (pr - r_click) ** 2 + (pz - z_click) ** 2
                    if d2 < best_d2:
                        best_d2 = d2
                        best_r, best_z = pr, pz
                r_click, z_click = best_r, best_z
            self.los_rst_var.set(round(r_click, 4))
            self.los_zst_var.set(round(z_click, 4))
        self.draw_rz_tab()

    # =========================================================================
    # TAB 4: Te(rho) Accuracy & Input Plasma Profiles
    # =========================================================================
    def _build_tab_terho_profiles(self) -> None:
        tab = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(tab, text="4. Te(rho) & Profiles")

        top = ttk.Frame(tab, padding=(4, 2, 4, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Sub-view:", font=("Helvetica", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Radiobutton(
            top, text="Te(rho) Accuracy & Error", value="terho", variable=self.tab4_subview_var, command=self._on_tab4_subview_changed
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(
            top, text="Input Plasma Profiles (Te, ne, Zeff, f_char)", value="profiles", variable=self.tab4_subview_var, command=self._on_tab4_subview_changed
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        # Sub-view specific controls
        self.tab4_terho_ctrl = ttk.Frame(top)
        ttk.Checkbutton(
            self.tab4_terho_ctrl, text="Signed rho [-1..+1] (HFS<0<LFS)", variable=self.terho_signed_var, command=self.draw_tab4
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(self.tab4_terho_ctrl, text="Err:").pack(side=tk.LEFT, padx=(0, 2))
        ttk.Radiobutton(self.tab4_terho_ctrl, text="[%]", value="pct", variable=self.terho_err_unit_var, command=self.draw_tab4).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Radiobutton(self.tab4_terho_ctrl, text="[keV]", value="kev", variable=self.terho_err_unit_var, command=self.draw_tab4).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Checkbutton(
            self.tab4_terho_ctrl, text="rho FWHM bars", variable=self.terho_show_fwhm_var, command=self.draw_tab4
        ).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Checkbutton(
            self.tab4_terho_ctrl, text="Show cold-assumed rho_cold(f)", variable=self.terho_show_cold_var, command=self.draw_tab4
        ).pack(side=tk.LEFT)

        self.tab4_prof_ctrl = ttk.Frame(top)
        ttk.Label(self.tab4_prof_ctrl, text="Inspect Case:").pack(side=tk.LEFT, padx=(0, 4))
        self.t4_case_cb = ttk.Combobox(self.tab4_prof_ctrl, textvariable=self.inspect_case_var, state="readonly", width=26)
        self.t4_case_cb.pack(side=tk.LEFT)
        self.t4_case_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_inspect_case_changed())

        self.tab4_terho_ctrl.pack(side=tk.LEFT)

        # Plot canvas
        plot_frame = ttk.Frame(tab)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.fig_t4, self.canvas_t4, _ = self._create_mpl_canvas(plot_frame)

        # Bottom RMSE summary table (shown for Te(rho) sub-view)
        self.tab4_metrics_frame = ttk.Frame(tab, padding=(0, 4, 0, 0))
        self.tab4_metrics_frame.pack(side=tk.BOTTOM, fill=tk.X)
        mcols = ("case", "n", "rmse", "mae", "mean_rel", "max_rel")
        self.terho_tree = ttk.Treeview(self.tab4_metrics_frame, columns=mcols, show="headings", height=3)
        mheaders = {
            "case": ("Case", 200),
            "n": ("Valid Pts", 80),
            "rmse": ("RMSE [keV]", 100),
            "mae": ("MAE [keV]", 100),
            "mean_rel": ("Mean |Rel Err| [%]", 130),
            "max_rel": ("Max |Rel Err| [%]", 130),
        }
        for c, (txt, w) in mheaders.items():
            self.terho_tree.heading(c, text=txt)
            self.terho_tree.column(c, width=w, anchor="w" if c == "case" else "center")
        self.terho_tree.pack(fill=tk.X, expand=True)

    def _on_tab4_subview_changed(self) -> None:
        if self.tab4_subview_var.get() == "terho":
            self.tab4_prof_ctrl.pack_forget()
            self.tab4_terho_ctrl.pack(side=tk.LEFT)
            self.tab4_metrics_frame.pack(side=tk.BOTTOM, fill=tk.X)
        else:
            self.tab4_terho_ctrl.pack_forget()
            self.tab4_prof_ctrl.pack(side=tk.LEFT)
            self.tab4_metrics_frame.pack_forget()
        self.draw_tab4()

    # =========================================================================
    # TAB 5: Cutoff / Refractive Index & Spectra (T_rad / tau / FWHM)
    # =========================================================================
    def _build_tab_cutoff_spectra(self) -> None:
        tab = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(tab, text="5. Cutoff & Spectra")

        top = ttk.Frame(tab, padding=(4, 2, 4, 4))
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(top, text="Sub-view:", font=("Helvetica", 9, "bold")).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Radiobutton(
            top, text="Cutoff & Refractive Index (N_perp^2 / N_par)", value="cutoff", variable=self.tab5_subview_var, command=self._on_tab5_subview_changed
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Radiobutton(
            top, text="Spectra (T_rad / tau / FWHM)", value="spectra", variable=self.tab5_subview_var, command=self._on_tab5_subview_changed
        ).pack(side=tk.LEFT, padx=(0, 10))

        ttk.Separator(top, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)

        # Cutoff sub-view controls
        self.tab5_cutoff_ctrl = ttk.Frame(top)
        ttk.Label(self.tab5_cutoff_ctrl, text="Case:").pack(side=tk.LEFT, padx=(0, 3))
        self.cutoff_case_cb = ttk.Combobox(self.tab5_cutoff_ctrl, textvariable=self.inspect_case_var, state="readonly", width=20)
        self.cutoff_case_cb.pack(side=tk.LEFT, padx=(0, 6))
        self.cutoff_case_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_inspect_case_changed())

        ttk.Label(self.tab5_cutoff_ctrl, text="Mode:").pack(side=tk.LEFT, padx=(0, 2))
        ttk.Combobox(
            self.tab5_cutoff_ctrl, textvariable=self.cutoff_wave_mode_var, state="readonly", values=["auto", "O", "X"], width=5
        ).pack(side=tk.LEFT, padx=(0, 6))
        self.cutoff_wave_mode_var.trace_add("write", lambda *_: self.draw_tab5())

        for txt, val in [("All 3", "all"), ("Cutoff Map", "map"), ("N_perp^2", "nperp"), ("N_par", "npar")]:
            ttk.Radiobutton(
                self.tab5_cutoff_ctrl, text=txt, value=val, variable=self.cutoff_plot_mode_var, command=self.draw_tab5
            ).pack(side=tk.LEFT, padx=(0, 4))

        ttk.Checkbutton(
            self.tab5_cutoff_ctrl, text="Raw NC", variable=self.cutoff_show_raw_var, command=self.draw_tab5
        ).pack(side=tk.LEFT, padx=(4, 0))

        # Spectra sub-view controls
        self.tab5_spectra_ctrl = ttk.Frame(top)
        ttk.Label(self.tab5_spectra_ctrl, text="View:").pack(side=tk.LEFT, padx=(0, 5))
        for label, val in [
            ("All 3 Stacked", "all"),
            ("T_rad vs T_e Only", "temp"),
            ("Optical Depth tau Only", "tau"),
            ("FWHM Only", "fwhm"),
        ]:
            ttk.Radiobutton(
                self.tab5_spectra_ctrl, text=label, value=val, variable=self.spectra_mode_var, command=self.draw_tab5
            ).pack(side=tk.LEFT, padx=(0, 8))

        self.tab5_cutoff_ctrl.pack(side=tk.LEFT)

        # GENRAY bug warning banner (auto-shown when cnper_bug_detected)
        self.cutoff_bug_banner = ttk.Label(
            tab,
            text="",
            style="Warn.TLabel",
            padding=(8, 3),
            anchor="w",
        )

        body = ttk.Frame(tab)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        plot_frame = ttk.Frame(body)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig_t5, self.canvas_t5, _ = self._create_mpl_canvas(plot_frame)

        # Right scrollable frequency checklist for Cutoff N_perp^2 / N_par
        self.cutoff_side_outer = tk.Frame(body, bg="#ffffff", highlightbackground="#bbbbbb", highlightthickness=1, width=250)
        self.cutoff_side_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0), pady=(32, 4))
        self.cutoff_side_outer.pack_propagate(False)

        tk.Label(
            self.cutoff_side_outer,
            text="Cutoff Ray Channels (Scrollable)",
            bg="#f0f2f5",
            fg="#111111",
            font=("Helvetica", 9, "bold"),
            anchor="w",
            padx=8,
            pady=5,
        ).pack(fill=tk.X)

        c_btns = tk.Frame(self.cutoff_side_outer, bg="#ffffff", padx=6, pady=4)
        c_btns.pack(fill=tk.X)
        ttk.Button(c_btns, text="Pick 5", width=6, command=lambda: self._pick_freqs(self.cutoff_freq_vars, "pick5", self.draw_tab5)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(c_btns, text="NG Only", width=7, command=lambda: self._pick_freqs(self.cutoff_freq_vars, "ng", self.draw_tab5)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(c_btns, text="All OK", width=6, command=lambda: self._pick_freqs(self.cutoff_freq_vars, "ok", self.draw_tab5)).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(c_btns, text="None", width=5, command=lambda: self._pick_freqs(self.cutoff_freq_vars, "none", self.draw_tab5)).pack(side=tk.LEFT)

        tk.Frame(self.cutoff_side_outer, bg="#dddddd", height=1).pack(fill=tk.X, padx=6, pady=2)

        self.cutoff_freq_scroll = ScrollableFrame(self.cutoff_side_outer, bg="#ffffff")
        self.cutoff_freq_scroll.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

    def _on_tab5_subview_changed(self) -> None:
        if self.tab5_subview_var.get() == "cutoff":
            self.tab5_spectra_ctrl.pack_forget()
            self.tab5_cutoff_ctrl.pack(side=tk.LEFT)
            self.cutoff_side_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0), pady=(32, 4))
        else:
            self.tab5_cutoff_ctrl.pack_forget()
            self.tab5_spectra_ctrl.pack(side=tk.LEFT)
            self.cutoff_side_outer.pack_forget()
            self.cutoff_bug_banner.pack_forget()
        self.draw_tab5()

    # =========================================================================
    # TAB 6: Status & Data Table
    # =========================================================================
    def _build_tab_status(self) -> None:
        tab = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab, text="6. Status & Data")

        top = ttk.Frame(tab)
        top.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))
        ttk.Label(top, text="Case:").pack(side=tk.LEFT, padx=(0, 4))
        self.status_case_cb = ttk.Combobox(top, textvariable=self.status_case_var, state="readonly", width=28)
        self.status_case_cb.pack(side=tk.LEFT, padx=(0, 12))
        self.status_case_cb.bind("<<ComboboxSelected>>", lambda _e: self.draw_status_tab())

        self.status_summary_lbl = ttk.Label(top, text="", font=("Helvetica", 10))
        self.status_summary_lbl.pack(side=tk.LEFT)

        ttk.Button(top, text="Export CSV...", command=self.export_status_csv).pack(side=tk.RIGHT)

        cols = ("freq", "status", "ok", "meaning", "r_peak", "rho", "fwhm", "trad", "te", "tau", "multi")
        frame_tbl = ttk.Frame(tab)
        frame_tbl.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.status_tree = ttk.Treeview(frame_tbl, columns=cols, show="headings")
        col_defs = {
            "freq": ("f [GHz]", 70),
            "status": ("status", 55),
            "ok": ("Filter Decision", 118),
            "meaning": ("Status Description", 215),
            "r_peak": ("R_peak [m]", 80),
            "rho": ("rho (signed)", 82),
            "fwhm": ("FWHM [cm]", 76),
            "trad": ("T_rad [keV]", 78),
            "te": ("T_e [keV]", 75),
            "tau": ("tau", 64),
            "multi": ("Multi", 55),
        }
        for c, (txt, w) in col_defs.items():
            self.status_tree.heading(c, text=txt)
            self.status_tree.column(c, width=w, anchor="w" if c in ("meaning", "ok") else "center")

        self.status_tree.tag_configure("ng", background="#fdecea", foreground="#a51d2d")
        self.status_tree.tag_configure("warn", background="#fff8e1", foreground="#8a5a00")
        self.status_tree.tag_configure("ok", background="#ffffff", foreground="#111111")

        ysb = ttk.Scrollbar(frame_tbl, orient=tk.VERTICAL, command=self.status_tree.yview)
        self.status_tree.configure(yscrollcommand=ysb.set)
        self.status_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ysb.pack(side=tk.RIGHT, fill=tk.Y)

    # =========================================================================
    # TAB 7: Run GENRAY (Full id=1..15 & iabsorp=1..12, Auto-Name, Overwrite Guard)
    # =========================================================================
    def _build_tab_launcher(self) -> None:
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="7. Run GENRAY")

        saved = self._saved_settings
        self.run_xgenray_var = tk.StringVar(value=saved.get("xgenray_bin") or str(self.script_dir.parent / "genray" / "xgenray"))
        self.run_base_dat_var = tk.StringVar(value=saved.get("base_dat") or str(self.script_dir.parent / "test_run" / "genray.dat"))
        self.run_out_root_var = tk.StringVar(value=saved.get("out_root") or str(self.script_dir.parent / "demo_runs"))
        self.run_case_name_var = tk.StringVar(value="X_f100-300_df5")
        self.run_auto_name_var = tk.BooleanVar(value=True)

        self.run_ioxm_var = tk.StringVar(value="-1 (X-mode)")
        self.run_id_var = tk.StringVar(value="Unchanged")
        self.run_iabsorp_var = tk.StringVar(value="Unchanged")
        self.run_wallr_var = tk.StringVar(value="0.9")

        self.run_fce0_var = tk.StringVar(value="136.0119")
        self.run_fmin_var = tk.StringVar(value="100.0")
        self.run_fmax_var = tk.StringVar(value="300.0")
        self.run_df_var = tk.StringVar(value="5.0")

        self.run_use_los_var = tk.BooleanVar(value=False)
        self.run_rst_var = tk.StringVar(value="8.704")
        self.run_zst_var = tk.StringVar(value="0.7625")
        self.run_alfast_var = tk.StringVar(value="180.0")
        self.run_betast_var = tk.StringVar(value="0.0")

        cpu_cnt = os.cpu_count() or 4
        default_workers = saved.get("n_workers") or str(min(4, max(1, cpu_cnt)))
        self.run_workers_var = tk.StringVar(value=default_workers)
        self.run_timeout_var = tk.StringVar(value=str(saved.get("timeout_sec", "1800")))
        self.run_stall_var = tk.StringVar(value=str(saved.get("stall_sec", "300")))
        self.run_adaptive_var = tk.BooleanVar(value=bool(saved.get("adaptive_timeout", True)))

        # Paths frame
        f_paths = ttk.LabelFrame(tab, text="Executable & Input Paths (Auto-saved to ece_settings.json)", padding=8)
        f_paths.pack(fill=tk.X, pady=(0, 8))

        def _path_row(parent: ttk.Frame, row: int, label: str, var: tk.StringVar, is_dir: bool = False, on_pick: Any = None) -> None:
            ttk.Label(parent, text=label, width=20).grid(row=row, column=0, sticky="w", pady=2)
            ttk.Entry(parent, textvariable=var).grid(row=row, column=1, sticky="ew", padx=6, pady=2)

            def _browse() -> None:
                if is_dir:
                    val = filedialog.askdirectory(initialdir=var.get() or str(Path.home()))
                else:
                    init = str(Path(var.get()).parent) if var.get() else str(Path.home())
                    val = filedialog.askopenfilename(initialdir=init)
                if val:
                    var.set(val)
                    self._save_settings()
                    if on_pick:
                        on_pick()

            ttk.Button(parent, text="Browse...", width=12, command=_browse).grid(row=row, column=2, pady=2)

        f_paths.columnconfigure(1, weight=1)
        _path_row(f_paths, 0, "xgenray binary:", self.run_xgenray_var)
        _path_row(f_paths, 1, "Base genray.dat:", self.run_base_dat_var, on_pick=lambda: self._load_base_dat_defaults(silent=False))
        _path_row(f_paths, 2, "Output parent dir:", self.run_out_root_var, is_dir=True)

        ttk.Label(f_paths, text="New case folder name:", width=20).grid(row=3, column=0, sticky="w", pady=2)
        name_row = ttk.Frame(f_paths)
        name_row.grid(row=3, column=1, sticky="ew", padx=6, pady=2)
        name_ent = ttk.Entry(name_row, textvariable=self.run_case_name_var)
        name_ent.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 6))
        # Manual typing auto-disables Auto-name so user's custom name is never overwritten
        name_ent.bind("<KeyRelease>", lambda _e: self.run_auto_name_var.set(False))
        ttk.Checkbutton(
            name_row, text="Auto-name", variable=self.run_auto_name_var, command=self._update_auto_case_name
        ).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(name_row, text="Regen", width=7, command=self._force_regen_case_name).pack(side=tk.LEFT)

        ttk.Button(f_paths, text="Load Defaults", width=12, command=lambda: self._load_base_dat_defaults(silent=False)).grid(row=3, column=2, pady=2)

        self.dat_info_lbl = ttk.Label(f_paths, text="", foreground="#444444", font=("Helvetica", 9))
        self.dat_info_lbl.grid(row=4, column=0, columnspan=3, sticky="w", pady=(2, 0))

        # Parameters 3-column grid
        f_params = ttk.Frame(tab)
        f_params.pack(fill=tk.X, pady=(0, 8))
        for i in range(3):
            f_params.columnconfigure(i, weight=1)

        g1 = ttk.LabelFrame(f_params, text="Mode & Dispersion / Absorption (All 1-15 / 1-12)", padding=8)
        g1.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        g1.columnconfigure(1, weight=1)

        ttk.Label(g1, text="Mode (ioxm):").grid(row=0, column=0, sticky="w", pady=2)
        ioxm_cb = ttk.Combobox(g1, textvariable=self.run_ioxm_var, state="readonly", values=["Unchanged", "-1 (X-mode)", "+1 (O-mode)"], width=28)
        ioxm_cb.grid(row=0, column=1, columnspan=2, sticky="ew", pady=2)

        id_values = ["Unchanged"] + [label for _, label in GENRAY_ID_OPTIONS]
        iab_values = ["Unchanged"] + [label for _, label in GENRAY_IABSORP_OPTIONS]

        ttk.Label(g1, text="Dispersion (id):").grid(row=1, column=0, sticky="w", pady=2)
        id_cb = ttk.Combobox(g1, textvariable=self.run_id_var, state="readonly", values=id_values, width=28)
        id_cb.grid(row=1, column=1, columnspan=2, sticky="ew", pady=2)

        ttk.Label(g1, text="Absorption (iabsorp):").grid(row=2, column=0, sticky="w", pady=2)
        iab_cb = ttk.Combobox(g1, textvariable=self.run_iabsorp_var, state="readonly", values=iab_values, width=22)
        iab_cb.grid(row=2, column=1, sticky="ew", pady=2)
        ttk.Button(g1, text="Rec. pair", width=8, command=self._apply_recommended_iabsorp).grid(row=2, column=2, padx=(4, 0), pady=2)

        ttk.Label(g1, text="Wall refl (wallr):").grid(row=3, column=0, sticky="w", pady=2)
        ttk.Entry(g1, textvariable=self.run_wallr_var, width=12).grid(row=3, column=1, sticky="w", pady=2)

        g2 = ttk.LabelFrame(f_params, text="Frequency Sweep (GHz)", padding=8)
        g2.grid(row=0, column=1, sticky="nsew", padx=(0, 6))
        for r, (lbl, var) in enumerate([
            ("f_ce0 [GHz]:", self.run_fce0_var),
            ("f_min [GHz]:", self.run_fmin_var),
            ("f_max [GHz]:", self.run_fmax_var),
            ("Step df [GHz]:", self.run_df_var),
        ]):
            ttk.Label(g2, text=lbl).grid(row=r, column=0, sticky="w", pady=2)
            ttk.Entry(g2, textvariable=var, width=14).grid(row=r, column=1, sticky="w", pady=2)

        g3 = ttk.LabelFrame(f_params, text="Line of Sight (&eccone)", padding=8)
        g3.grid(row=0, column=2, sticky="nsew")
        ttk.Checkbutton(
            g3, text="Override antenna pos/angle (auto-ON on edit)", variable=self.run_use_los_var, command=self._update_auto_case_name
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        for r, (lbl, var) in enumerate([
            ("rst(1) [m]:", self.run_rst_var),
            ("zst(1) [m]:", self.run_zst_var),
            ("alfast(1) [deg]:", self.run_alfast_var),
            ("betast(1) [deg]:", self.run_betast_var),
        ], start=1):
            ttk.Label(g3, text=lbl).grid(row=r, column=0, sticky="w", pady=2)
            ent = ttk.Entry(g3, textvariable=var, width=12)
            ent.grid(row=r, column=1, sticky="w", pady=2)
            ent.bind("<KeyRelease>", lambda _e: (self.run_use_los_var.set(True), self._update_auto_case_name()))

        # Trace variables for live auto-naming
        for v in (
            self.run_ioxm_var,
            self.run_id_var,
            self.run_iabsorp_var,
            self.run_fmin_var,
            self.run_fmax_var,
            self.run_df_var,
            self.run_rst_var,
            self.run_zst_var,
            self.run_alfast_var,
            self.run_betast_var,
        ):
            v.trace_add("write", lambda *_: self._update_auto_case_name())

        # Execution & Interleaved Parallelism bar
        f_exec = ttk.LabelFrame(tab, text="Interleaved Parallel Execution & Timeout Control", padding=6)
        f_exec.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(f_exec, text="Workers (Interleaved):").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(f_exec, textvariable=self.run_workers_var, state="readonly", values=["1", "2", "4", "6", "8"], width=5).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(f_exec, text="Timeout [s] (0=unlimited):").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Entry(f_exec, textvariable=self.run_timeout_var, width=7).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Checkbutton(f_exec, text="Auto-extend on progress", variable=self.run_adaptive_var).pack(side=tk.LEFT, padx=(0, 14))

        ttk.Label(f_exec, text="Stall limit [s]:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Entry(f_exec, textvariable=self.run_stall_var, width=6).pack(side=tk.LEFT)

        f_extra = ttk.LabelFrame(tab, text="Additional Namelist Overrides (optional, one per line: section: var = value)", padding=6)
        f_extra.pack(fill=tk.X, pady=(0, 6))
        self.extra_text = tk.Text(f_extra, height=2, font=("Courier", 10))
        self.extra_text.pack(fill=tk.X)

        run_row = ttk.Frame(tab)
        run_row.pack(fill=tk.X, pady=(0, 6))
        self.run_btn = ttk.Button(run_row, text="Run GENRAY", width=14, command=self.start_genray_thread)
        self.run_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.abort_btn = ttk.Button(run_row, text="Abort", width=10, state=tk.DISABLED, command=self.abort_genray)
        self.abort_btn.pack(side=tk.LEFT, padx=(0, 10))
        self.progress_bar = ttk.Progressbar(run_row, orient=tk.HORIZONTAL, length=240, mode="determinate")
        self.progress_bar.pack(side=tk.LEFT, padx=(0, 10))
        self.run_status_lbl = ttk.Label(run_row, text="Ready.", foreground="#222222")
        self.run_status_lbl.pack(side=tk.LEFT)

        f_log = ttk.LabelFrame(tab, text="Live Execution Log (Real-Time)", padding=6)
        f_log.pack(fill=tk.BOTH, expand=True)
        log_sb = ttk.Scrollbar(f_log, orient=tk.VERTICAL)
        self.log_text = tk.Text(f_log, height=8, font=("Courier", 9), bg="#fafafa", yscrollcommand=log_sb.set)
        log_sb.configure(command=self.log_text.yview)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_sb.pack(side=tk.RIGHT, fill=tk.Y)

        self._update_auto_case_name()

    @staticmethod
    def _parse_leading_int(s: str) -> Optional[int]:
        m = re.match(r"^\s*(-?\d+)", s)
        return int(m.group(1)) if m else None

    def _apply_recommended_iabsorp(self) -> None:
        id_val = self._parse_leading_int(self.run_id_var.get())
        if id_val is None:
            return
        rec_map = {
            1: 7, 2: 7, 3: 7,
            4: 1, 5: 1, 6: 4, 7: 5, 8: 3, 9: 4,
            10: 1, 11: 11, 12: 12, 13: 8, 14: 12, 15: 12,
        }
        target_iab = rec_map.get(id_val, 1)
        for code, lbl in GENRAY_IABSORP_OPTIONS:
            if code == target_iab:
                self.run_iabsorp_var.set(lbl)
                break

    def _force_regen_case_name(self) -> None:
        self.run_auto_name_var.set(True)
        self._update_auto_case_name()

    def _update_auto_case_name(self) -> None:
        if self._updating_auto_name or not hasattr(self, "run_auto_name_var"):
            return
        if not self.run_auto_name_var.get():
            return
        self._updating_auto_name = True
        try:
            parts: List[str] = []
            ioxm_str = self.run_ioxm_var.get()
            if ioxm_str.startswith("-1"):
                parts.append("X")
            elif ioxm_str.startswith("+1"):
                parts.append("O")
            else:
                parts.append("Base")

            id_val = self._parse_leading_int(self.run_id_var.get())
            if id_val is not None:
                parts.append(f"id{id_val}")
            iab_val = self._parse_leading_int(self.run_iabsorp_var.get())
            if iab_val is not None:
                parts.append(f"iab{iab_val}")

            try:
                fmin = float(self.run_fmin_var.get())
                fmax = float(self.run_fmax_var.get())
                df = float(self.run_df_var.get())
                parts.append(f"f{_format_num_compact(fmin, 1)}-{_format_num_compact(fmax, 1)}")
                parts.append(f"df{_format_num_compact(df, 2)}")
            except Exception:
                pass

            if self.run_use_los_var.get():
                try:
                    zst = float(self.run_zst_var.get())
                    alf = float(self.run_alfast_var.get())
                    bet = float(self.run_betast_var.get())
                    parts.append(f"z{_format_num_compact(zst, 2)}")
                    if abs(alf - 180.0) > 1e-3:
                        parts.append(f"a{_format_num_compact(alf, 1)}")
                    if abs(bet) > 1e-3:
                        parts.append(f"b{_format_num_compact(bet, 1)}")
                except Exception:
                    pass

            self.run_case_name_var.set("_".join(parts))
        finally:
            self._updating_auto_name = False

    def _load_base_dat_defaults(self, silent: bool = True) -> None:
        base_p = Path(self.run_base_dat_var.get())
        if not base_p.exists():
            if not silent:
                messagebox.showwarning("Not found", f"Base genray.dat not found:\n{base_p}")
            return
        vals = read_genray_dat_defaults(base_p)
        rst = vals.get("rst(1)") or vals.get("rst")
        zst = vals.get("zst(1)") or vals.get("zst")
        alf = vals.get("alfast(1)") or vals.get("alfast")
        bet = vals.get("betast(1)") or vals.get("betast")
        if rst:
            self.run_rst_var.set(rst)
        if zst:
            self.run_zst_var.set(zst)
        if alf:
            self.run_alfast_var.set(alf)
        if bet:
            self.run_betast_var.set(bet)
        if "wallr" in vals:
            self.run_wallr_var.set(vals["wallr"])
        istart = vals.get("istart", "?")
        raypatt = vals.get("raypatt", "?")
        cur_id = vals.get("id", "?")
        cur_iab = vals.get("iabsorp", "?")
        warn_istart = "  [WARNING: istart!=1 -> &eccone ignored!]" if istart not in ("1", "?") else ""
        self.dat_info_lbl.configure(
            text=f"Base defaults -> istart={istart}, raypatt={raypatt}, id={cur_id}, iabsorp={cur_iab}, rst={rst}, zst={zst}, alfast={alf}, betast={bet}{warn_istart}"
        )

    # =========================================================================
    # Data Loading & Filter State Helpers
    # =========================================================================
    def _allowed_statuses(self) -> List[int]:
        allowed = [c for c, v in self.status_vars.items() if v.get()]
        if self.allow_other_status_var.get():
            for c in RAY_STATUS_DESCRIPTIONS.keys():
                if c not in allowed:
                    allowed.append(c)
        return allowed

    def _selected_cases(self) -> List[ECECaseResult]:
        return [c for name, c in self.cases_map.items() if self.case_vars.get(name) and self.case_vars[name].get()]

    def _selected_harmonics(self) -> List[int]:
        return [h for h, v in self.harm_vars.items() if v.get()]

    def _set_all_cases(self, flag: bool) -> None:
        for v in self.case_vars.values():
            v.set(flag)
        self.refresh_all_views()

    def _on_quality_filter_changed(self) -> None:
        self._rebuild_rf_legend_panel()
        self.prof_freq_vars = self._populate_freq_checklist(self.prof_freq_scroll, self.prof_freq_vars, self.draw_profile_tab, reset_mode="ok")
        self.rz_freq_vars = self._populate_freq_checklist(self.rz_freq_scroll, self.rz_freq_vars, self.draw_rz_tab, reset_mode="ok")
        self.cutoff_freq_vars = self._populate_freq_checklist(self.cutoff_freq_scroll, self.cutoff_freq_vars, self.draw_tab5, reset_mode="pick5_any")
        self.refresh_all_views()

    def browse_folder(self) -> None:
        d = filedialog.askdirectory(initialdir=self.scan_dir_var.get() or str(Path.home()))
        if d:
            self.scan_dir_var.set(d)
            self._save_settings()
            self.reload_cases()

    def add_nc_file(self) -> None:
        paths = filedialog.askopenfilenames(filetypes=[("NetCDF files", "*.nc"), ("All files", "*.*")])
        if paths:
            for p in paths:
                pp = Path(p)
                if pp not in self.manual_nc_paths:
                    self.manual_nc_paths.append(pp)
            self.reload_cases()

    def reload_cases(self) -> None:
        prev_checked = {k: v.get() for k, v in self.case_vars.items()}
        self.cases_map.clear()
        self.case_vars.clear()
        self.skipped_nc_errors.clear()

        scan_root = Path(self.scan_dir_var.get())
        nc_files: List[Path] = []
        if scan_root.exists():
            for p in sorted(scan_root.rglob("*.nc")):
                if "one_ray_point" in p.name or "_chunk_" in str(p) or p.name.endswith("_failed.nc"):
                    continue
                nc_files.append(p)
        for p in self.manual_nc_paths:
            if p.exists() and p not in nc_files:
                nc_files.append(p)

        allowed = self._allowed_statuses() or list(DEFAULT_ALLOWED_STATUSES)
        for nc in nc_files:
            try:
                label = nc.parent.name if nc.stem == "genray" else nc.stem
                case = load_ece_case(
                    nc,
                    name=label,
                    allowed_statuses=allowed,
                    eqdsk_override_path=self.eqdsk_override_path,
                    wall_override_path=self.wall_override_path,
                )
                key = case.name
                if key in self.cases_map:
                    key = f"{case.name} ({nc.parent.parent.name})"
                    case.name = key
                self.cases_map[key] = case
            except Exception as exc:
                self.skipped_nc_errors.append((str(nc.name), str(exc)))
                continue

        self.cases_scroll.clear()
        for name in self.cases_map.keys():
            var = tk.BooleanVar(value=prev_checked.get(name, True))
            self.case_vars[name] = var
            ttk.Checkbutton(self.cases_scroll.inner, text=name, variable=var, command=self.refresh_all_views).pack(anchor="w", pady=1)

        names = list(self.cases_map.keys())
        for cb in (self.prof_case_cb, self.rz_case_cb, self.t4_case_cb, self.cutoff_case_cb, self.status_case_cb):
            cb["values"] = names
        if names:
            if self.inspect_case_var.get() not in names:
                self.inspect_case_var.set(names[0])
            if self.status_case_var.get() not in names:
                self.status_case_var.set(names[0])
            first_case = self.cases_map[names[0]]
            if np.isfinite(first_case.freq_ce0_ghz):
                self.run_fce0_var.set(f"{first_case.freq_ce0_ghz:.4f}")
            # Initialize target frequency to middle of active case
            if first_case.points:
                mid_f = first_case.points[len(first_case.points) // 2].freq_ghz
                self.rz_target_freq_var.set(round(mid_f, 1))

        self._rebuild_rf_legend_panel()
        self.prof_freq_vars = self._populate_freq_checklist(self.prof_freq_scroll, self.prof_freq_vars, self.draw_profile_tab, reset_mode="ok")
        self.rz_freq_vars = self._populate_freq_checklist(self.rz_freq_scroll, self.rz_freq_vars, self.draw_rz_tab, reset_mode="ok")
        self.cutoff_freq_vars = self._populate_freq_checklist(self.cutoff_freq_scroll, self.cutoff_freq_vars, self.draw_tab5, reset_mode="pick5_any")

        skip_txt = f"  |  Skipped {len(self.skipped_nc_errors)} invalid .nc" if self.skipped_nc_errors else ""
        self.status_bar_lbl.configure(text=f"  |  Loaded {len(self.cases_map)} case(s) from {scan_root.name}{skip_txt}")
        if self.skipped_nc_errors:
            self.skipped_btn.configure(text=f"Skipped ({len(self.skipped_nc_errors)})")
            self.skipped_btn.pack(side=tk.LEFT, padx=(8, 0))
        else:
            self.skipped_btn.pack_forget()

        self.refresh_all_views()

    def _on_inspect_case_changed(self) -> None:
        self.prof_freq_vars = self._populate_freq_checklist(self.prof_freq_scroll, self.prof_freq_vars, self.draw_profile_tab, reset_mode="ok")
        self.rz_freq_vars = self._populate_freq_checklist(self.rz_freq_scroll, self.rz_freq_vars, self.draw_rz_tab, reset_mode="ok")
        self.cutoff_freq_vars = self._populate_freq_checklist(self.cutoff_freq_scroll, self.cutoff_freq_vars, self.draw_tab5, reset_mode="pick5_any")
        self.draw_profile_tab()
        self.draw_rz_tab()
        self.draw_tab4()
        self.draw_tab5()

    # =========================================================================
    # Refresh Dispatch
    # =========================================================================
    def refresh_all_views(self) -> None:
        self.draw_rf_tab()
        self.draw_profile_tab()
        self.draw_rz_tab()
        self.draw_tab4()
        self.draw_tab5()
        self.draw_status_tab()

    def refresh_current_tab(self) -> None:
        idx = self.notebook.index(self.notebook.select())
        if idx == 0:
            self.draw_rf_tab()
        elif idx == 1:
            self.draw_profile_tab()
        elif idx == 2:
            self.draw_rz_tab()
        elif idx == 3:
            self.draw_tab4()
        elif idx == 4:
            self.draw_tab5()
        elif idx == 5:
            self.draw_status_tab()

    # =========================================================================
    # TAB 1 DRAW: R-f Map with Exact Cold & Relativistic Theory Overlays
    # =========================================================================
    def draw_rf_tab(self) -> None:
        try:
            self._draw_rf_tab_impl()
        except Exception as exc:
            self._draw_canvas_error(self.fig_rf, self.canvas_rf, "R-f Map", exc)

    def _draw_rf_tab_impl(self) -> None:
        self.fig_rf.clear()
        ax = self.fig_rf.add_subplot(111)
        all_names = list(self.cases_map.keys())
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        x_is_r = self.axis_mode_var.get() == "R"
        harmonics = self._selected_harmonics()

        for item in self.rf_tree.get_children():
            self.rf_tree.delete(item)

        selected_entries = [
            (idx, self.cases_map[name])
            for idx, name in enumerate(all_names)
            if self.case_vars.get(name) and self.case_vars[name].get()
        ]

        if not selected_entries:
            ax.text(0.5, 0.5, "No series enabled. Check cases in the Legend / Series Toggle box.", ha="center", va="center", transform=ax.transAxes)
            self.canvas_rf.draw_idle()
            return

        all_r: List[float] = []
        all_f: List[float] = []

        for idx, case in selected_entries:
            color = PALETTE[idx % len(PALETTE)]
            pts = case.valid_points(allowed_statuses=allowed, min_tau=min_tau)
            row = summarize_case(case, allowed_statuses=allowed, min_tau=min_tau)
            self.rf_tree.insert(
                "",
                tk.END,
                values=(
                    row["ケース名"],
                    row["有効点数 / 全点数"],
                    row["計測可能R範囲 [m]"],
                    row["Rカバー幅 [m]"],
                    row["周波数範囲 [GHz]"],
                    row["平均半値幅 [cm]"],
                    row["最大半値幅 [cm]"],
                    row["多峰性(重なり)点数"],
                    row["最小光学的厚さ τ"],
                ),
            )
            if not pts:
                continue

            r = np.array([p.r_peak_m for p in pts])
            f = np.array([p.freq_ghz for p in pts])
            err_lo = np.array([p.err_minus_m for p in pts])
            err_hi = np.array([p.err_plus_m for p in pts])
            multi = np.array([p.multimodal for p in pts])
            all_r.extend(r.tolist())
            all_f.extend(f.tolist())

            if x_is_r:
                ax.errorbar(r, f, xerr=[err_lo, err_hi], fmt="o-", color=color, capsize=3.5, elinewidth=1.4, markersize=5.0, zorder=5)
                if self.show_multi_var.get() and np.any(multi):
                    ax.scatter(r[multi], f[multi], s=105, facecolors="none", edgecolors="#e67e22", linewidths=2.0, zorder=7)
            else:
                ax.errorbar(f, r, yerr=[err_lo, err_hi], fmt="o-", color=color, capsize=3.5, elinewidth=1.4, markersize=5.0, zorder=5)
                if self.show_multi_var.get() and np.any(multi):
                    ax.scatter(f[multi], r[multi], s=105, facecolors="none", edgecolors="#e67e22", linewidths=2.0, zorder=7)

        if all_r and all_f:
            ref = selected_entries[0][1]
            f_lo, f_hi = max(0.0, min(all_f) - 25.0), max(all_f) + 35.0
            r_los, fce_los, te_los = extract_los_exact_fce_and_te(ref)
            rel_colors = {1: "#5dade2", 2: "#48c9b0", 3: "#bb8fce"}

            for h in harmonics:
                # 1) Exact Cold n*f_ce(B_LOS) and Relativistic n*f_ce / gamma(Te) band
                if len(r_los) >= 5:
                    f_cold, f_rel_avg, f_rel_pk = relativistic_resonance_band(fce_los, te_los, h)
                    m_c = (f_cold >= f_lo) & (f_cold <= f_hi)
                    m_r = (f_rel_avg >= f_lo) & (f_rel_pk <= f_hi)

                    if self.show_cold_exact_var.get() and np.any(m_c):
                        if x_is_r:
                            ax.plot(r_los[m_c], f_cold[m_c], "--", color="#444444", linewidth=1.25, alpha=0.85, zorder=2)
                            ax.text(r_los[m_c][0], f_cold[m_c][0], f" {h}fce(cold)", fontsize=8.0, color="#333333", va="bottom")
                        else:
                            ax.plot(f_cold[m_c], r_los[m_c], "--", color="#444444", linewidth=1.25, alpha=0.85, zorder=2)
                            ax.text(f_cold[m_c][0], r_los[m_c][0], f" {h}fce(cold)", fontsize=8.0, color="#333333", va="bottom")

                    if self.show_rel_band_var.get() and np.any(m_r):
                        rc = rel_colors.get(h, "#5dade2")
                        if x_is_r:
                            ax.fill_between(r_los[m_r], f_rel_pk[m_r], f_rel_avg[m_r], color=rc, alpha=0.22, zorder=1)
                            ax.plot(r_los[m_r], f_rel_avg[m_r], "-.", color=rc, linewidth=1.0, alpha=0.85, zorder=2)
                            ax.plot(r_los[m_r], f_rel_pk[m_r], ":", color=rc, linewidth=1.0, alpha=0.85, zorder=2)
                            idx_mid = len(r_los[m_r]) // 2
                            ax.text(
                                r_los[m_r][idx_mid],
                                f_rel_pk[m_r][idx_mid],
                                f" {h}fce/gamma",
                                fontsize=7.8,
                                color="#2c5f7c",
                                va="top",
                            )
                        else:
                            ax.fill_betweenx(r_los[m_r], f_rel_pk[m_r], f_rel_avg[m_r], color=rc, alpha=0.22, zorder=1)
                            ax.plot(f_rel_avg[m_r], r_los[m_r], "-.", color=rc, linewidth=1.0, alpha=0.85, zorder=2)
                            ax.plot(f_rel_pk[m_r], r_los[m_r], ":", color=rc, linewidth=1.0, alpha=0.85, zorder=2)

                # 2) Optional Simple 1/R approximation
                if self.show_simple_1r_var.get():
                    r_grid = np.linspace(max(0.5, min(all_r) - 0.6), max(all_r) + 0.6, 250)
                    f_1r = ideal_resonance_f_ghz(ref, r_grid, h)
                    m1 = (f_1r >= f_lo) & (f_1r <= f_hi)
                    if np.any(m1):
                        if x_is_r:
                            ax.plot(r_grid[m1], f_1r[m1], ":", color="#999999", linewidth=1.0, alpha=0.7, zorder=1)
                        else:
                            ax.plot(f_1r[m1], r_grid[m1], ":", color="#999999", linewidth=1.0, alpha=0.7, zorder=1)

            if self.show_axis_line_var.get() and np.isfinite(ref.r_axis_m):
                if x_is_r:
                    ax.axvline(ref.r_axis_m, color="#777777", linestyle=":", linewidth=1.2)
                else:
                    ax.axhline(ref.r_axis_m, color="#777777", linestyle=":", linewidth=1.2)

            if x_is_r:
                ax.set_xlabel("Major Radius R [m]  (Peak +/- Asymmetric FWHM)")
                ax.set_ylabel("ECE Frequency f [GHz]")
            else:
                ax.set_xlabel("ECE Frequency f [GHz]")
                ax.set_ylabel("Major Radius R [m]  (Peak +/- Asymmetric FWHM)")

        st_str = ",".join(str(s) for s in allowed)
        ax.set_title(f"ECE R-f Mapping  (iray_status in {{{st_str}}}, tau >= {min_tau:g})")
        self.fig_rf.tight_layout()
        self.canvas_rf.draw_idle()

    # =========================================================================
    # TAB 2 DRAW: Emission Profile
    # =========================================================================
    def draw_profile_tab(self) -> None:
        try:
            self._draw_profile_tab_impl()
        except Exception as exc:
            self._draw_canvas_error(self.fig_prof, self.canvas_prof, "Emission Profile", exc)

    def _draw_profile_tab_impl(self) -> None:
        self.fig_prof.clear()
        ax = self.fig_prof.add_subplot(111)
        case = self.cases_map.get(self.inspect_case_var.get())
        if not case or not case.points:
            ax.text(0.5, 0.5, "No case loaded.", ha="center", va="center", transform=ax.transAxes)
            self.canvas_prof.draw_idle()
            return

        selected_indices = [i for i, v in enumerate(self.prof_freq_vars) if v.get()]
        n_total = len(case.points)

        if not selected_indices:
            self.prof_info_lbl.configure(text="No frequencies selected (check items on the right).")
            ax.text(0.5, 0.5, "Select one or more frequencies in the right list.", ha="center", va="center", transform=ax.transAxes)
            self.canvas_prof.draw_idle()
            return

        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        show_fwhm = self.prof_show_fwhm_var.get()

        if len(selected_indices) == 1:
            idx = selected_indices[0]
            p = case.points[idx]
            col = _freq_color_hex(idx, n_total)
            _, reason = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
            self.prof_info_lbl.configure(
                text=(
                    f"f = {p.freq_ghz:.1f} GHz  |  R_peak = {p.r_peak_m:.4f} m (rho={p.rho_signed_peak:+.3f})  |  "
                    f"FWHM = {p.fwhm_m*100:.2f} cm  |  T_rad = {p.t_rad_kev:.2f} keV  |  tau = {p.tau:.2f}  |  {reason}"
                )
            )
            if p.ymax > 0 and len(p.r_ray_m) > 0:
                ynorm = p.spec_intensity / p.ymax
                ax.plot(p.r_ray_m, ynorm, color=col, linewidth=2.1)
                ax.fill_between(p.r_ray_m, 0, ynorm, color=col, alpha=0.12)
                if show_fwhm and np.isfinite(p.r_fwhm_lo_m) and np.isfinite(p.r_fwhm_hi_m):
                    ax.axvspan(p.r_fwhm_lo_m, p.r_fwhm_hi_m, color="#d62728", alpha=0.14)
                    ax.axvline(p.r_peak_m, color=col, linestyle=":", linewidth=1.3)
                    if p.multimodal and p.secondary_peak_r_m is not None:
                        ax.axvline(p.secondary_peak_r_m, color="#e67e22", linestyle="-.", linewidth=1.4)
            ax.set_title(f"{case.name} — Emission Spatial Profile at f = {p.freq_ghz:.1f} GHz  [{reason}]")
        else:
            f_vals = [case.points[i].freq_ghz for i in selected_indices]
            self.prof_info_lbl.configure(
                text=f"Overlaying {len(selected_indices)} / {n_total} frequencies  ({min(f_vals):.1f} – {max(f_vals):.1f} GHz)"
            )
            for idx in selected_indices:
                p = case.points[idx]
                if p.ymax <= 0 or len(p.r_ray_m) == 0:
                    continue
                col = _freq_color_hex(idx, n_total)
                ynorm = p.spec_intensity / p.ymax
                is_ok, _ = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
                ls = "-" if is_ok else "--"
                ax.plot(p.r_ray_m, ynorm, color=col, linewidth=1.5, linestyle=ls, alpha=0.9)
                ax.scatter([p.r_peak_m], [1.0], color=col, s=24, zorder=5)
                if show_fwhm and np.isfinite(p.r_fwhm_lo_m) and np.isfinite(p.r_fwhm_hi_m):
                    ax.hlines(0.5, p.r_fwhm_lo_m, p.r_fwhm_hi_m, colors=col, linestyles="-", linewidth=2.3, alpha=0.85, zorder=4)
            ax.set_title(f"{case.name} — Emission Spatial Profiles Overlay ({len(selected_indices)} frequencies)")

        ax.axhline(0.5, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.set_ylim(-0.03, 1.10)
        ax.set_xlabel("Major Radius R [m]")
        ax.set_ylabel("Normalized Specific Intensity  (dI/ds) / max")
        self.fig_prof.tight_layout()
        self.canvas_prof.draw_idle()

    # =========================================================================
    # TAB 3 DRAW: Ray Geometry (Poloidal R-Z, Toroidal X-Y, Multi-Case Same Freq, LOS Designer)
    # =========================================================================
    def draw_rz_tab(self) -> None:
        try:
            self._draw_rz_tab_impl()
        except Exception as exc:
            self._draw_canvas_error(self.fig_rz, self.canvas_rz, "Ray Geometry", exc)

    def _draw_poloidal_bg(self, ax: Any, case: ECECaseResult, dense: bool = False) -> None:
        if case.eqdsk_r_m is not None and case.eqdsk_z_m is not None and case.eqdsk_psi is not None:
            psi_zr = case.eqdsk_psi
            if case.psimag is not None and case.psilim is not None and case.psimag != case.psilim:
                lo, hi = min(case.psimag, case.psilim), max(case.psimag, case.psilim)
                if dense:
                    ax.contour(case.eqdsk_r_m, case.eqdsk_z_m, psi_zr, levels=np.linspace(lo, hi, 24), colors="#bbbbbb", linewidths=0.75, zorder=1)
                else:
                    span = hi - lo
                    ax.contour(case.eqdsk_r_m, case.eqdsk_z_m, psi_zr, levels=np.linspace(lo - 0.5 * span, hi + 0.5 * span, 20), colors="#dedede", linewidths=0.55, zorder=1)
                    ax.contour(case.eqdsk_r_m, case.eqdsk_z_m, psi_zr, levels=np.linspace(lo, hi, 15), colors="#999999", linewidths=0.75, zorder=1)
            else:
                ax.contour(case.eqdsk_r_m, case.eqdsk_z_m, psi_zr, levels=24, colors="#bbbbbb", linewidths=0.7, zorder=1)

        if self.rz_show_lcfs_var.get() and case.r_lcfs_m is not None and case.z_lcfs_m is not None:
            ax.plot(case.r_lcfs_m, case.z_lcfs_m, color="#2ca02c", linewidth=1.6, zorder=2)
        if self.rz_show_wall_var.get() and case.r_wall_m is not None and case.z_wall_m is not None:
            ax.plot(case.r_wall_m, case.z_wall_m, color="#111111", linewidth=1.8, zorder=2)

    def _draw_toroidal_bg(self, ax: Any, case: ECECaseResult) -> None:
        theta = np.linspace(0.0, 2.0 * np.pi, 361)
        if np.isfinite(case.r_axis_m):
            ax.plot(case.r_axis_m * np.cos(theta), case.r_axis_m * np.sin(theta), ":", color="#777777", linewidth=1.1, label=f"R_axis ({case.r_axis_m:.2f}m)", zorder=1)
        if self.rz_show_lcfs_var.get() and case.r_lcfs_m is not None and len(case.r_lcfs_m) > 2:
            r_in, r_out = float(np.nanmin(case.r_lcfs_m)), float(np.nanmax(case.r_lcfs_m))
            ax.plot(r_in * np.cos(theta), r_in * np.sin(theta), color="#2ca02c", linewidth=1.3, alpha=0.85, label="LCFS", zorder=2)
            ax.plot(r_out * np.cos(theta), r_out * np.sin(theta), color="#2ca02c", linewidth=1.3, alpha=0.85, zorder=2)
        if self.rz_show_wall_var.get() and case.r_wall_m is not None and len(case.r_wall_m) > 2:
            w_in, w_out = float(np.nanmin(case.r_wall_m)), float(np.nanmax(case.r_wall_m))
            ax.plot(w_in * np.cos(theta), w_in * np.sin(theta), color="#111111", linewidth=1.6, label="Vessel Wall", zorder=2)
            ax.plot(w_out * np.cos(theta), w_out * np.sin(theta), color="#111111", linewidth=1.6, zorder=2)

    def _draw_los_overlay(self, ax_rz: Optional[Any], ax_xy: Optional[Any], case: ECECaseResult) -> None:
        if not self.los_design_var.get():
            return
        try:
            rst = float(self.los_rst_var.get())
            zst = float(self.los_zst_var.get())
            bet_rad = np.radians(float(self.los_betast_var.get()))
            alf_rad = np.radians(float(self.los_alfast_var.get()))
        except Exception:
            return

        # GENRAY raypatt='genray' launch unit vector at phi=0:
        # k_R = cos(bet)*cos(alf), k_phi = cos(bet)*sin(alf), k_Z = sin(bet)
        ray_len = max(3.5, 1.1 * (rst - 0.5 * case.r_axis_m) if np.isfinite(case.r_axis_m) else 4.0)
        kr = np.cos(bet_rad) * np.cos(alf_rad)
        kphi = np.cos(bet_rad) * np.sin(alf_rad)
        kz = np.sin(bet_rad)

        if ax_rz is not None:
            r_end = rst + ray_len * kr
            z_end = zst + ray_len * kz
            ax_rz.scatter([rst], [zst], color="#d62728", edgecolor="#ffffff", s=85, marker="s", zorder=10)
            ax_rz.annotate(
                "",
                xy=(r_end, z_end),
                xytext=(rst, zst),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=2.0, ls="--"),
                zorder=9,
            )
        if ax_xy is not None:
            # At launch phi=0: X0 = rst, Y0 = 0; direction (dX, dY) = (kr, kphi)
            x_end = rst + ray_len * kr
            y_end = 0.0 + ray_len * kphi
            ax_xy.scatter([rst], [0.0], color="#d62728", edgecolor="#ffffff", s=85, marker="s", zorder=10)
            ax_xy.annotate(
                "",
                xy=(x_end, y_end),
                xytext=(rst, 0.0),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=2.0, ls="--"),
                zorder=9,
            )

    def _draw_rz_tab_impl(self) -> None:
        self.fig_rz.clear()
        self._rz_poloidal_axes = []
        view_mode = self.rz_view_mode_var.get()
        compare_mode = self.rz_compare_mode_var.get()
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        show_fwhm = self.rz_show_fwhm_var.get()
        show_peaks = self.rz_show_peaks_var.get()

        ref_case = self.cases_map.get(self.inspect_case_var.get())
        if ref_case is None and self.cases_map:
            ref_case = next(iter(self.cases_map.values()))
        if not ref_case or not ref_case.points:
            ax = self.fig_rz.add_subplot(111)
            ax.text(0.5, 0.5, "No case loaded.", ha="center", va="center", transform=ax.transAxes)
            self.canvas_rz.draw_idle()
            return

        self.rz_wall_lbl.configure(text=f"Wall: {ref_case.wall_source or 'None'}")

        # Build list of (label, color, FrequencyPoint, is_ok) items to draw
        items_to_draw: List[Tuple[str, str, Any, bool]] = []
        if compare_mode == "multi":
            target_f = float(self.rz_target_freq_var.get())
            all_names = list(self.cases_map.keys())
            for idx, name in enumerate(all_names):
                if not (self.case_vars.get(name) and self.case_vars[name].get()):
                    continue
                c = self.cases_map[name]
                if not c.points:
                    continue
                p_near = min(c.points, key=lambda pt: abs(pt.freq_ghz - target_f))
                is_ok, _ = point_filter_status(p_near, allowed_statuses=allowed, min_tau=min_tau)
                dd = c.meta.get("dat_defaults", {})
                alf = dd.get("alfast(1)") or dd.get("alfast")
                bet = dd.get("betast(1)") or dd.get("betast")
                ang_tag = ""
                if alf or bet:
                    try:
                        a_s = _format_num_compact(float(alf), 1) if alf is not None else "?"
                    except Exception:
                        a_s = str(alf)
                    try:
                        b_s = _format_num_compact(float(bet), 1) if bet is not None else "?"
                    except Exception:
                        b_s = str(bet)
                    ang_tag = f" (a={a_s}, b={b_s})"
                lbl = f"{c.name} [{p_near.freq_ghz:.1f} GHz]{ang_tag}"
                items_to_draw.append((lbl, PALETTE[idx % len(PALETTE)], p_near, is_ok))
            info_txt = f"Multi-Case @ ~{target_f:.1f} GHz ({len(items_to_draw)} cases)"
        else:
            selected_indices = [i for i, v in enumerate(self.rz_freq_vars) if v.get()]
            n_total = len(ref_case.points)
            for idx in selected_indices:
                p = ref_case.points[idx]
                is_ok, _ = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
                items_to_draw.append((f"{p.freq_ghz:.1f} GHz", _freq_color_hex(idx, n_total), p, is_ok))
            info_txt = f"Showing {len(items_to_draw)} / {n_total} rays"

        self.rz_info_lbl.configure(text=info_txt)

        try:
            z_margin = max(0.05, float(self.rz_z_margin_var.get()))
        except Exception:
            z_margin = 0.35

        # Create axes according to view_mode
        ax_full = ax_zoom = ax_xy = None
        if view_mode == "rz":
            ax_full, ax_zoom = self.fig_rz.subplots(1, 2, gridspec_kw={"width_ratios": [1.05, 2.35]})
            self._rz_poloidal_axes = [ax_full, ax_zoom]
            self._draw_poloidal_bg(ax_full, ref_case, dense=False)
            self._draw_poloidal_bg(ax_zoom, ref_case, dense=True)
        elif view_mode == "xy":
            ax_xy = self.fig_rz.add_subplot(111)
            self._draw_toroidal_bg(ax_xy, ref_case)
        else:  # "both"
            ax_full, ax_xy = self.fig_rz.subplots(1, 2, gridspec_kw={"width_ratios": [1.0, 1.15]})
            self._rz_poloidal_axes = [ax_full]
            self._draw_poloidal_bg(ax_full, ref_case, dense=False)
            self._draw_toroidal_bg(ax_xy, ref_case)

        r_all_vals: List[float] = []
        z_all_vals: List[float] = []

        for lbl, col, p, is_ok in items_to_draw:
            if len(p.r_ray_m) == 0:
                continue
            ls = "-" if is_ok else "--"
            phi = p.phi_ray_rad if len(p.phi_ray_rad) == len(p.r_ray_m) else np.zeros_like(p.r_ray_m)
            x_ray = p.r_ray_m * np.cos(phi)
            y_ray = p.r_ray_m * np.sin(phi)

            if ax_full is not None:
                ax_full.plot(p.r_ray_m, p.z_ray_m, color=col, linewidth=1.15, linestyle=ls, alpha=0.85, label=lbl if compare_mode == "multi" else None, zorder=3)
            if ax_zoom is not None:
                ax_zoom.plot(p.r_ray_m, p.z_ray_m, color=col, linewidth=1.35, linestyle=ls, alpha=0.8, label=lbl if compare_mode == "multi" else None, zorder=3)
            if ax_xy is not None:
                ax_xy.plot(x_ray, y_ray, color=col, linewidth=1.5, linestyle=ls, alpha=0.9, label=lbl if (compare_mode == "multi" or len(items_to_draw) <= 10) else None, zorder=4)
                # Launch marker on X-Y
                ax_xy.scatter([x_ray[0]], [y_ray[0]], color=col, marker="^", s=34, zorder=5)

            if show_fwhm and p.ymax > 0:
                mask_hi = p.spec_intensity >= 0.5 * p.ymax
                if np.any(mask_hi):
                    r_seg = np.where(mask_hi, p.r_ray_m, np.nan)
                    z_seg = np.where(mask_hi, p.z_ray_m, np.nan)
                    if ax_zoom is not None:
                        ax_zoom.plot(r_seg, z_seg, color=col, linewidth=4.5, solid_capstyle="round", alpha=0.95, zorder=5)
                    elif ax_full is not None:
                        ax_full.plot(r_seg, z_seg, color=col, linewidth=3.4, solid_capstyle="round", alpha=0.95, zorder=5)
                    if ax_xy is not None:
                        x_seg = np.where(mask_hi, x_ray, np.nan)
                        y_seg = np.where(mask_hi, y_ray, np.nan)
                        ax_xy.plot(x_seg, y_seg, color=col, linewidth=4.2, solid_capstyle="round", alpha=0.95, zorder=6)

            if show_peaks and p.ymax > 0:
                j_pk = int(np.argmax(p.spec_intensity))
                rp, zp = float(p.r_ray_m[j_pk]), float(p.z_ray_m[j_pk])
                xp, yp = float(x_ray[j_pk]), float(y_ray[j_pk])
                if ax_zoom is not None:
                    ax_zoom.scatter([rp], [zp], color=col, edgecolor="#111111", s=46, linewidths=0.9, zorder=6)
                    if len(items_to_draw) <= 7:
                        ax_zoom.annotate(
                            f"{p.freq_ghz:.0f}",
                            (rp, zp),
                            textcoords="offset points",
                            xytext=(0, 7),
                            ha="center",
                            fontsize=8.0,
                            color="#222222",
                            bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.75),
                            zorder=7,
                        )
                if ax_full is not None:
                    ax_full.scatter([rp], [zp], color=col, edgecolor="#111111", s=22, linewidths=0.5, zorder=6)
                if ax_xy is not None:
                    ax_xy.scatter([xp], [yp], color=col, edgecolor="#111111", s=44, linewidths=0.8, zorder=7)

            r_all_vals.extend([float(np.nanmin(p.r_ray_m)), float(np.nanmax(p.r_ray_m))])
            z_all_vals.extend([float(np.nanmin(p.z_ray_m)), float(np.nanmax(p.z_ray_m))])

        # Format Poloidal Full & Zoom
        if ax_full is not None:
            ax_full.scatter([ref_case.r_axis_m], [ref_case.z_axis_m], marker="+", color="#111111", s=90, linewidths=1.5, zorder=7)
            ax_full.set_aspect("equal", adjustable="box")
            ax_full.set_xlabel("R [m]")
            ax_full.set_ylabel("Z [m]")
            ax_full.set_title("Poloidal Cross-Section (R-Z)")

        if ax_zoom is not None:
            if r_all_vals and z_all_vals:
                r_lo, r_hi = min(r_all_vals) - 0.18, max(r_all_vals) + 0.18
                z_lo, z_hi = min(z_all_vals) - z_margin, max(z_all_vals) + z_margin
                ax_zoom.set_xlim(r_lo, r_hi)
                ax_zoom.set_ylim(z_lo, z_hi)
                if ax_full is not None:
                    ax_full.add_patch(
                        Rectangle((r_lo, z_lo), r_hi - r_lo, z_hi - z_lo, lw=1.4, ec="#d62728", fc="none", ls="--", zorder=8)
                    )
            ax_zoom.scatter([ref_case.r_axis_m], [ref_case.z_axis_m], marker="+", color="#111111", s=105, linewidths=1.7, zorder=7)
            ax_zoom.set_aspect("equal" if self.rz_aspect_var.get() == "equal" else "auto", adjustable="box")
            ax_zoom.set_xlabel("Major Radius R [m]")
            ax_zoom.set_ylabel("Vertical Position Z [m]")
            title_src = f"Multi-Case Comparison (~{self.rz_target_freq_var.get():.1f} GHz)" if compare_mode == "multi" else f"{ref_case.name} — Zoomed Beam & FWHM"
            ax_zoom.set_title(title_src)
            if compare_mode == "multi" and items_to_draw:
                ax_zoom.legend(fontsize=8.2, loc="best")

        if ax_xy is not None:
            ax_xy.set_aspect("equal", adjustable="box")
            ax_xy.set_xlabel("X = R cos(phi) [m]")
            ax_xy.set_ylabel("Y = R sin(phi) [m]")
            xy_title = (
                f"Toroidal Top-Down (X-Y) — Multi-Case @ ~{self.rz_target_freq_var.get():.1f} GHz"
                if compare_mode == "multi"
                else f"Toroidal Top-Down (X-Y) — {ref_case.name}"
            )
            ax_xy.set_title(xy_title)
            handles, labels = ax_xy.get_legend_handles_labels()
            if handles:
                ax_xy.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8.0, frameon=True)

        # Draw LOS Designer overlay if active
        self._draw_los_overlay(ax_full, ax_xy, ref_case)
        if ax_zoom is not None and self.los_design_var.get():
            self._draw_los_overlay(ax_zoom, None, ref_case)

        self.fig_rz.tight_layout()
        self.canvas_rz.draw_idle()

    # =========================================================================
    # TAB 4 DRAW: Te(rho) Accuracy & Input Plasma Profiles
    # =========================================================================
    def draw_tab4(self) -> None:
        try:
            if self.tab4_subview_var.get() == "terho":
                self._draw_tab4_terho()
            else:
                self._draw_tab4_profiles()
        except Exception as exc:
            self._draw_canvas_error(self.fig_t4, self.canvas_t4, "Te(rho) / Profiles", exc)

    def _draw_tab4_terho(self) -> None:
        self.fig_t4.clear()
        for item in self.terho_tree.get_children():
            self.terho_tree.delete(item)

        cases = self._selected_cases()
        if not cases:
            ax = self.fig_t4.add_subplot(111)
            ax.text(0.5, 0.5, "No cases selected.", ha="center", va="center", transform=ax.transAxes)
            self.canvas_t4.draw_idle()
            return

        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        use_signed = self.terho_signed_var.get()
        use_pct = (self.terho_err_unit_var.get() == "pct")
        show_fwhm = self.terho_show_fwhm_var.get()
        show_cold = self.terho_show_cold_var.get()
        use_wall = self.show_wall_var.get()

        ax_top, ax_err = self.fig_t4.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [2.2, 1.15]})

        # Reference input Te(rho) profile from first case that has it
        ref_prof_case = next((c for c in cases if c.rho_bin is not None and c.prof_te_rho_kev is not None), None)
        if ref_prof_case is not None and ref_prof_case.rho_bin is not None and ref_prof_case.prof_te_rho_kev is not None:
            rb = ref_prof_case.rho_bin
            tb = ref_prof_case.prof_te_rho_kev
            if use_signed:
                r_sym = np.concatenate([-rb[::-1], rb])
                t_sym = np.concatenate([tb[::-1], tb])
                ax_top.plot(r_sym, t_sym, color="#111111", linewidth=2.2, label="Input True T_e(rho)", zorder=3)
            else:
                ax_top.plot(rb, tb, color="#111111", linewidth=2.2, label="Input True T_e(rho)", zorder=3)

        all_names = list(self.cases_map.keys())
        for case in cases:
            idx = all_names.index(case.name) if case.name in all_names else 0
            col = PALETTE[idx % len(PALETTE)]
            pts = case.valid_points(allowed_statuses=allowed, min_tau=min_tau)

            m = compute_te_rho_error_metrics(case, allowed_statuses=allowed, min_tau=min_tau, use_wall_refl=use_wall)
            self.terho_tree.insert(
                "",
                tk.END,
                values=(
                    m["case"],
                    m["n"],
                    f"{m['rmse_kev']:.3f}" if np.isfinite(m["rmse_kev"]) else "-",
                    f"{m['mae_kev']:.3f}" if np.isfinite(m["mae_kev"]) else "-",
                    f"{m['mean_rel_pct']:.2f}%" if np.isfinite(m["mean_rel_pct"]) else "-",
                    f"{m['max_rel_pct']:.2f}%" if np.isfinite(m["max_rel_pct"]) else "-",
                ),
            )
            if not pts:
                continue

            rhos = np.array([p.rho_signed_peak if use_signed else abs(p.rho_peak) for p in pts], dtype=float)
            trads = np.array([p.t_rad_wall_kev if use_wall else p.t_rad_kev for p in pts], dtype=float)
            valid_m = np.isfinite(rhos) & np.isfinite(trads)
            if not np.any(valid_m):
                continue

            r_v = rhos[valid_m]
            t_v = trads[valid_m]
            order = np.argsort(r_v)
            r_v, t_v = r_v[order], t_v[order]

            if show_fwhm:
                pts_v = [pts[k] for k in np.where(valid_m)[0]]
                pts_v = [pts_v[k] for k in order]
                xerr_lo, xerr_hi = [], []
                for p in pts_v:
                    rc = p.rho_signed_peak if use_signed else abs(p.rho_peak)
                    if np.isfinite(p.rho_fwhm_lo) and np.isfinite(p.rho_fwhm_hi):
                        span = 0.5 * abs(p.rho_fwhm_hi - p.rho_fwhm_lo)
                        xerr_lo.append(span)
                        xerr_hi.append(span)
                    else:
                        xerr_lo.append(0.0)
                        xerr_hi.append(0.0)
                ax_top.errorbar(
                    r_v, t_v, xerr=[xerr_lo, xerr_hi], fmt="o-", color=col, capsize=2.5, elinewidth=1.1, markersize=4.5, label=f"{case.name} T_rad", zorder=4
                )
            else:
                ax_top.plot(r_v, t_v, "o-", color=col, markersize=4.5, label=f"{case.name} T_rad", zorder=4)

            # Optional: cold-assumed rho_cold(f) mapping to visualize relativistic shift error!
            if show_cold and case.rho_bin is not None:
                r_los, fce_los, _ = extract_los_exact_fce_and_te(case)
                if len(r_los) >= 5:
                    # Estimate dominant harmonic from median f/fce at peak
                    r_c_list, t_c_list = [], []
                    for p in pts:
                        if not np.isfinite(p.r_peak_m) or p.freq_ghz <= 0:
                            continue
                        fce_pk = float(np.interp(p.r_peak_m, r_los, fce_los))
                        harm = max(1, int(round(p.freq_ghz / max(fce_pk, 1.0))))
                        f_h = harm * fce_los
                        # f_h decreases with R -> reverse for np.interp
                        if f_h[0] > f_h[-1]:
                            r_cold = float(np.interp(p.freq_ghz, f_h[::-1], r_los[::-1]))
                        else:
                            r_cold = float(np.interp(p.freq_ghz, f_h, r_los))
                        if case.eqdsk_psi is not None and case.eqdsk_r_m is not None and case.eqdsk_z_m is not None and case.psimag is not None and case.psilim is not None:
                            ir = int(np.argmin(np.abs(case.eqdsk_r_m - r_cold)))
                            iz = int(np.argmin(np.abs(case.eqdsk_z_m - (p.z_peak_m if np.isfinite(p.z_peak_m) else case.z_axis_m))))
                            psi_n = max(0.0, (float(case.eqdsk_psi[iz, ir]) - case.psimag) / (case.psilim - case.psimag))
                            rho_c = float(np.sqrt(psi_n))
                            if use_signed and r_cold < case.r_axis_m:
                                rho_c = -rho_c
                            r_c_list.append(rho_c)
                            t_c_list.append(p.t_rad_wall_kev if use_wall else p.t_rad_kev)
                    if r_c_list:
                        ax_top.plot(r_c_list, t_c_list, "x--", color=col, alpha=0.55, markersize=5.0, linewidth=1.0, label=f"{case.name} (cold rho)")

            # Bottom residual error panel
            if case.rho_bin is not None and case.prof_te_rho_kev is not None:
                te_true = np.interp(np.abs(r_v), case.rho_bin, case.prof_te_rho_kev)
                diff = t_v - te_true
                if use_pct:
                    m_pos = te_true > 0.05
                    if np.any(m_pos):
                        err_pct = 100.0 * diff[m_pos] / te_true[m_pos]
                        ax_err.plot(r_v[m_pos], err_pct, "o-", color=col, markersize=4.0, linewidth=1.3, label=case.name)
                else:
                    ax_err.plot(r_v, diff, "o-", color=col, markersize=4.0, linewidth=1.3, label=case.name)

        if use_signed:
            ax_top.axvline(0.0, color="#888888", linestyle=":", linewidth=1.0)
            ax_err.axvline(0.0, color="#888888", linestyle=":", linewidth=1.0)
            ax_top.set_xlim(-1.05, 1.05)
            ax_err.set_xlabel("Signed Normalized Minor Radius  rho  (HFS < 0 < LFS)")
        else:
            ax_top.set_xlim(-0.02, 1.05)
            ax_err.set_xlabel("Normalized Minor Radius  rho  [0 .. 1]")

        ax_top.set_ylabel("Electron / Radiation Temp [keV]")
        ax_top.set_title("ECE Reconstructed T_rad(rho) vs Input Plasma Profile T_e(rho)")
        ax_top.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, fontsize=8.5)

        ax_err.axhline(0.0, color="#333333", linewidth=1.0)
        if use_pct:
            ax_err.axhspan(-5.0, 5.0, color="#2ca02c", alpha=0.10, label="±5%")
            ax_err.axhspan(-10.0, 10.0, color="#ff7f0e", alpha=0.07, label="±10%")
            ax_err.set_ylabel("Rel Error [%]")
            ax_err.set_title("Estimation Error:  (T_rad - T_e_true) / T_e_true  [%]")
        else:
            ax_err.set_ylabel("Delta T_e [keV]")
            ax_err.set_title("Estimation Error:  T_rad - T_e_true  [keV]")
        ax_err.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=True, fontsize=8.0)

        self.fig_t4.tight_layout()
        self.canvas_t4.draw_idle()

    def _draw_tab4_profiles(self) -> None:
        self.fig_t4.clear()
        case = self.cases_map.get(self.inspect_case_var.get())
        if not case:
            ax = self.fig_t4.add_subplot(111)
            ax.text(0.5, 0.5, "No case loaded.", ha="center", va="center", transform=ax.transAxes)
            self.canvas_t4.draw_idle()
            return

        axes = self.fig_t4.subplots(2, 2)
        ax1, ax2, ax3, ax4 = axes.ravel()

        # (1) Te(rho) & ne(rho) vs rho
        if case.rho_bin is not None and case.prof_te_rho_kev is not None:
            l1 = ax1.plot(case.rho_bin, case.prof_te_rho_kev, color="#d62728", linewidth=2.0, label="T_e(rho) [keV]")
            ax1.set_ylabel("T_e [keV]", color="#d62728")
            ax1.tick_params(axis="y", labelcolor="#d62728")
            if case.prof_ne_rho_1e19 is not None:
                ax1b = ax1.twinx()
                l2 = ax1b.plot(case.rho_bin, case.prof_ne_rho_1e19, color="#1f77b4", linestyle="--", linewidth=1.8, label="n_e(rho) [10^19 m^-3]")
                ax1b.set_ylabel("n_e [10^19 m^-3]", color="#1f77b4")
                ax1b.tick_params(axis="y", labelcolor="#1f77b4")
                ax1b.grid(False)
                lines = l1 + l2
                ax1.legend(lines, [ln.get_label() for ln in lines], loc="best", fontsize=8.2)
            else:
                ax1.legend(loc="best", fontsize=8.2)
        else:
            ax1.text(0.5, 0.5, "rho_bin / temprof not found in .nc", ha="center", va="center", transform=ax1.transAxes)
        ax1.set_xlabel("Normalized Radius rho")
        ax1.set_title("(a) Plasma Profiles vs rho")

        # (2) Te(R) & ne(R) vs R
        if case.prof_r_m is not None and case.prof_te_r_kev is not None:
            l1 = ax2.plot(case.prof_r_m, case.prof_te_r_kev, color="#d62728", linewidth=2.0, label="T_e(R) [keV]")
            ax2.set_ylabel("T_e [keV]", color="#d62728")
            ax2.tick_params(axis="y", labelcolor="#d62728")
            if np.isfinite(case.r_axis_m):
                ax2.axvline(case.r_axis_m, color="#777777", linestyle=":", linewidth=1.1)
            if case.prof_ne_r_1e19 is not None:
                ax2b = ax2.twinx()
                l2 = ax2b.plot(case.prof_r_m, case.prof_ne_r_1e19, color="#1f77b4", linestyle="--", linewidth=1.8, label="n_e(R) [10^19 m^-3]")
                ax2b.set_ylabel("n_e [10^19 m^-3]", color="#1f77b4")
                ax2b.tick_params(axis="y", labelcolor="#1f77b4")
                ax2b.grid(False)
                lines = l1 + l2
                ax2.legend(lines, [ln.get_label() for ln in lines], loc="best", fontsize=8.2)
            else:
                ax2.legend(loc="best", fontsize=8.2)
        else:
            ax2.text(0.5, 0.5, "w_temp_vs_r_nc not found in .nc", ha="center", va="center", transform=ax2.transAxes)
        ax2.set_xlabel("Equatorial Major Radius R [m]")
        ax2.set_title("(b) Equatorial Profiles vs R")

        # (3) Zeff(R) & Electron Pressure pe(R) [kPa]
        if case.prof_r_m is not None:
            plotted_3 = False
            lines3 = []
            if case.prof_te_r_kev is not None and case.prof_ne_r_1e19 is not None:
                pe_kpa = 1.6021766 * case.prof_ne_r_1e19 * case.prof_te_r_kev
                lines3 += ax3.plot(case.prof_r_m, pe_kpa, color="#2ca02c", linewidth=2.0, label="p_e(R) [kPa]")
                ax3.set_ylabel("Electron Pressure p_e [kPa]", color="#2ca02c")
                ax3.tick_params(axis="y", labelcolor="#2ca02c")
                plotted_3 = True
            if case.prof_zeff_r is not None:
                ax3b = ax3.twinx() if plotted_3 else ax3
                lines3 += ax3b.plot(case.prof_r_m, case.prof_zeff_r, color="#9467bd", linestyle="-.", linewidth=1.7, label="Z_eff(R)")
                ax3b.set_ylabel("Z_eff", color="#9467bd")
                ax3b.tick_params(axis="y", labelcolor="#9467bd")
                if plotted_3:
                    ax3b.grid(False)
                plotted_3 = True
            if plotted_3 and lines3:
                ax3.legend(lines3, [ln.get_label() for ln in lines3], loc="best", fontsize=8.2)
                if np.isfinite(case.r_axis_m):
                    ax3.axvline(case.r_axis_m, color="#777777", linestyle=":", linewidth=1.1)
            else:
                ax3.text(0.5, 0.5, "Pressure / Z_eff unavailable", ha="center", va="center", transform=ax3.transAxes)
        ax3.set_xlabel("Equatorial Major Radius R [m]")
        ax3.set_title("(c) Electron Pressure p_e & Z_eff vs R")

        # (4) Characteristic Frequencies vs R
        cf = compute_characteristic_frequencies(case)
        if cf:
            r_g = cf["r_m"]
            ax4.plot(r_g, cf["f_pe"], color="#1f77b4", linewidth=1.8, label="f_pe (O-cut)")
            ax4.plot(r_g, cf["f_R"], color="#d62728", linewidth=1.8, label="f_R (X-R cut)")
            ax4.plot(r_g, cf["f_L"], color="#ff7f0e", linewidth=1.4, linestyle="--", label="f_L (X-L cut)")
            ax4.plot(r_g, cf["f_UH"], color="#9467bd", linewidth=1.3, linestyle=":", label="f_UH")
            ax4.plot(r_g, cf["f_ce"], color="#555555", linewidth=1.1, linestyle="--", label="1f_ce")
            ax4.plot(r_g, cf["f_2ce"], color="#777777", linewidth=1.1, linestyle="--", label="2f_ce")
            ax4.plot(r_g, cf["f_3ce"], color="#999999", linewidth=1.0, linestyle=":", label="3f_ce")
            ymax_cf = min(500.0, float(np.nanpercentile(cf["f_3ce"], 92)) * 1.05)
            ax4.set_ylim(0.0, max(250.0, ymax_cf))
            ax4.legend(loc="upper right", ncol=2, fontsize=7.5)
        else:
            ax4.text(0.5, 0.5, "Characteristic frequencies unavailable", ha="center", va="center", transform=ax4.transAxes)
        ax4.set_xlabel("Equatorial Major Radius R [m]")
        ax4.set_ylabel("Frequency [GHz]")
        ax4.set_title("(d) Characteristic Cutoff & Cyclotron Frequencies")

        self.fig_t4.suptitle(f"Input Plasma Profiles — {case.name}", fontsize=12, fontweight="bold", y=0.995)
        self.fig_t4.tight_layout()
        self.canvas_t4.draw_idle()

    # =========================================================================
    # TAB 5 DRAW: Cutoff & Refractive Index  /  Spectra (T_rad, tau, FWHM)
    # =========================================================================
    def draw_tab5(self) -> None:
        try:
            if self.tab5_subview_var.get() == "cutoff":
                self._draw_tab5_cutoff()
            else:
                self._draw_tab5_spectra()
        except Exception as exc:
            self._draw_canvas_error(self.fig_t5, self.canvas_t5, "Cutoff / Spectra", exc)

    def _draw_tab5_cutoff(self) -> None:
        self.fig_t5.clear()
        case = self.cases_map.get(self.inspect_case_var.get())
        if not case or not case.points:
            self.cutoff_bug_banner.pack_forget()
            ax = self.fig_t5.add_subplot(111)
            ax.text(0.5, 0.5, "No case loaded.", ha="center", va="center", transform=ax.transAxes)
            self.canvas_t5.draw_idle()
            return

        if case.cnper_bug_detected:
            self.cutoff_bug_banner.configure(
                text=(
                    "  [GENRAY netcdfr3d.f:5631 Bug Detected] Raw wcnper_em_nc & wcnpar_em_nc in this .nc are corrupted "
                    "(typo: cnr = wcnz_em). Displaying exact analytical Stix N_perp^2 & N_par + valid GENRAY wnray_nc."
                )
            )
            self.cutoff_bug_banner.pack(side=tk.TOP, fill=tk.X, pady=(0, 3), before=self.cutoff_side_outer.master)
        else:
            self.cutoff_bug_banner.pack_forget()

        plot_mode = self.cutoff_plot_mode_var.get()
        wave_mode_req = self.cutoff_wave_mode_var.get()
        show_raw = self.cutoff_show_raw_var.get()
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        selected_indices = [i for i, v in enumerate(self.cutoff_freq_vars) if v.get()]
        n_total = len(case.points)

        ax_map = ax_np = ax_par = None
        if plot_mode == "all":
            ax_map, ax_np, ax_par = self.fig_t5.subplots(3, 1, sharex=False, gridspec_kw={"height_ratios": [1.35, 1.15, 0.9]})
        elif plot_mode == "map":
            ax_map = self.fig_t5.add_subplot(111)
        elif plot_mode == "nperp":
            ax_np = self.fig_t5.add_subplot(111)
        else:
            ax_par = self.fig_t5.add_subplot(111)

        # Infer active mode for shading in Accessibility Map
        disp_sample = compute_analytical_dispersion_along_ray(case, case.points[0], mode=wave_mode_req) if case.points else {}
        eff_mode = disp_sample.get("mode", "X")

        # (a) Accessibility / Cutoff Map (f vs R)
        if ax_map is not None:
            cf = compute_characteristic_frequencies(case)
            if cf:
                r_g = cf["r_m"]
                ax_map.plot(r_g, cf["f_pe"], color="#1f77b4", linewidth=2.0, label="f_pe (O-mode cutoff)")
                ax_map.plot(r_g, cf["f_R"], color="#d62728", linewidth=2.0, label="f_R (X-mode right cutoff)")
                ax_map.plot(r_g, cf["f_L"], color="#ff7f0e", linewidth=1.3, linestyle="--", label="f_L (X-mode left cutoff)")
                ax_map.plot(r_g, cf["f_UH"], color="#9467bd", linewidth=1.2, linestyle=":", label="f_UH")
                ax_map.plot(r_g, cf["f_ce"], color="#666666", linewidth=1.0, linestyle="--", label="1f_ce")
                ax_map.plot(r_g, cf["f_2ce"], color="#888888", linewidth=1.0, linestyle="--", label="2f_ce")
                ax_map.plot(r_g, cf["f_3ce"], color="#aaaaaa", linewidth=0.9, linestyle=":", label="3f_ce")
                # Shade evanescent region for active mode
                cut_curve = cf["f_pe"] if eff_mode == "O" else cf["f_R"]
                ax_map.fill_between(r_g, 0.0, cut_curve, color="#d62728" if eff_mode == "X" else "#1f77b4", alpha=0.10, label=f"Evanescent ({eff_mode}-mode)")

            ok_r, ok_f, ng_r, ng_f = [], [], [], []
            for p in case.points:
                is_ok, _ = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
                if is_ok and np.isfinite(p.r_peak_m):
                    ok_r.append(p.r_peak_m)
                    ok_f.append(p.freq_ghz)
                else:
                    # Place NG marker at innermost reached ray radius (turning point) or launch radius
                    if len(p.r_ray_m) > 0 and np.any(np.isfinite(p.r_ray_m)):
                        ng_r.append(float(np.nanmin(p.r_ray_m)))
                    else:
                        ng_r.append(case.r_axis_m)
                    ng_f.append(p.freq_ghz)
            if ok_r:
                ax_map.scatter(ok_r, ok_f, color="#2ca02c", s=26, zorder=6, label=f"OK emission peak ({len(ok_r)})")
            if ng_r:
                ax_map.scatter(ng_r, ng_f, color="#b3261e", marker="x", s=44, linewidths=1.8, zorder=7, label=f"NG / Cutoff turning R ({len(ng_r)})")

            f_max_all = max([p.freq_ghz for p in case.points] + [250.0])
            ax_map.set_ylim(0.0, f_max_all * 1.12)
            ax_map.set_xlabel("Major Radius R [m]")
            ax_map.set_ylabel("Frequency f [GHz]")
            ax_map.set_title(f"(a) Accessibility & Cutoff Map ({case.name}, Mode={eff_mode})")
            ax_map.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.8, frameon=True)

        # (b) N_perp^2 & N_ray vs R  and  (c) N_par vs R
        if (ax_np is not None or ax_par is not None) and not selected_indices:
            for ax_empty in (ax_np, ax_par):
                if ax_empty is not None:
                    ax_empty.text(0.5, 0.5, "Select frequencies on the right (try 'Pick 5' or 'NG Only').", ha="center", va="center", transform=ax_empty.transAxes)
        else:
            for idx in selected_indices:
                p = case.points[idx]
                col = _freq_color_hex(idx, n_total)
                is_ok, reason = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
                disp = compute_analytical_dispersion_along_ray(case, p, mode=wave_mode_req)
                if not disp:
                    continue
                r_ray = disp["r_m"]
                tag = f"{p.freq_ghz:.0f}GHz [{'OK' if is_ok else 'NG'}]"

                if ax_np is not None:
                    np2 = np.clip(disp["n_perp2_analytical"], -1.5, 3.0)
                    ax_np.plot(r_ray, np2, color=col, linewidth=1.7, label=f"{tag} N_perp^2")
                    nray = disp["n_ray_genray"]
                    if len(nray) == len(r_ray) and np.any(np.isfinite(nray)):
                        ax_np.plot(r_ray, np.clip(nray, -1.5, 3.0), "--", color=col, linewidth=1.1, alpha=0.65)
                    if show_raw and len(disp["n_per_raw"]) == len(r_ray):
                        ax_np.plot(r_ray, disp["n_per_raw"], ":", color=col, linewidth=1.2)

                if ax_par is not None:
                    ax_par.plot(r_ray, disp["n_par_analytical"], color=col, linewidth=1.7, label=f"{tag} N_par")
                    if show_raw and len(disp["n_par_raw"]) == len(r_ray):
                        ax_par.plot(r_ray, disp["n_par_raw"], ":", color=col, linewidth=1.3, label=f"{p.freq_ghz:.0f} raw")

            if ax_np is not None:
                ax_np.axhline(0.0, color="#d62728", linestyle="--", linewidth=1.2, label="N_perp^2 = 0 (Cutoff)")
                ax_np.axhspan(-1.5, 0.0, color="#d62728", alpha=0.07)
                ax_np.set_ylim(-0.6, 1.5)
                ax_np.set_xlabel("Major Radius R [m]")
                ax_np.set_ylabel("N_perp^2 (solid) / N_ray (dash)")
                ax_np.set_title(f"(b) Refractive Index N_perp^2(R) & GENRAY N_ray(R)  [Mode={eff_mode}]")
                ax_np.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.6, frameon=True)

            if ax_par is not None:
                ax_par.axhline(0.0, color="#888888", linestyle=":", linewidth=1.0)
                y_lo, y_hi = ax_par.get_ylim()
                if max(abs(y_lo), abs(y_hi)) < 0.05:
                    ax_par.set_ylim(-0.1, 0.1)
                ax_par.set_xlabel("Major Radius R [m]")
                ax_par.set_ylabel("Parallel Refractive Index N_par")
                ax_par.set_title("(c) Parallel Refractive Index N_par(R) along Ray  (R * N_phi = const)")
                ax_par.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=7.6, frameon=True)

        self.fig_t5.tight_layout()
        self.canvas_t5.draw_idle()

    def _draw_tab5_spectra(self) -> None:
        self.fig_t5.clear()
        self.cutoff_bug_banner.pack_forget()
        cases = self._selected_cases()
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        mode = self.spectra_mode_var.get()

        if not cases:
            ax = self.fig_t5.add_subplot(111)
            ax.text(0.5, 0.5, "No cases selected.", ha="center", va="center", transform=ax.transAxes)
            self.canvas_t5.draw_idle()
            return

        if mode == "all":
            ax_t, ax_tau, ax_fw = self.fig_t5.subplots(3, 1, sharex=True)
        elif mode == "temp":
            ax_t, ax_tau, ax_fw = self.fig_t5.add_subplot(111), None, None
        elif mode == "tau":
            ax_t, ax_tau, ax_fw = None, self.fig_t5.add_subplot(111), None
        else:
            ax_t, ax_tau, ax_fw = None, None, self.fig_t5.add_subplot(111)

        all_names = list(self.cases_map.keys())
        any_tau_pos = False
        for case in cases:
            idx = all_names.index(case.name) if case.name in all_names else 0
            color = PALETTE[idx % len(PALETTE)]
            pts = case.valid_points(allowed_statuses=allowed, min_tau=min_tau)
            if not pts:
                continue
            f = [p.freq_ghz for p in pts]
            if ax_t is not None:
                ax_t.plot(f, [p.t_rad_kev for p in pts], "o-", color=color, markersize=4.5, label=f"{case.name} T_rad")
                ax_t.plot(f, [p.t_plasma_kev for p in pts], "--", color=color, alpha=0.55, linewidth=1.2, label=f"{case.name} T_e(peak)")
                if self.show_wall_var.get():
                    ax_t.plot(f, [p.t_rad_wall_kev for p in pts], ":", color=color, linewidth=1.3, label=f"{case.name} T_rad(wall)")
            if ax_tau is not None:
                tau_safe = [max(p.tau, 1e-3) if np.isfinite(p.tau) else 1e-3 for p in pts]
                if tau_safe:
                    any_tau_pos = True
                ax_tau.plot(f, tau_safe, "o-", color=color, markersize=4.5, label=case.name)
            if ax_fw is not None:
                ax_fw.plot(f, [p.fwhm_m * 100.0 for p in pts], "o-", color=color, markersize=4.5, label=case.name)

        if ax_t is not None:
            ax_t.set_ylabel("Temperature [keV]")
            ax_t.set_title("Radiation Temperature T_rad vs Local Electron Temperature T_e(peak)")
            ax_t.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, frameon=True)
            if mode == "temp":
                ax_t.set_xlabel("ECE Frequency f [GHz]")
        if ax_tau is not None:
            ax_tau.axhline(2.0, color="#d62728", linestyle="--", linewidth=1.1, label="tau = 2 ref")
            if any_tau_pos:
                ax_tau.set_yscale("log")
            ax_tau.set_ylabel("Optical Depth tau")
            ax_tau.set_title("Optical Depth tau vs Frequency")
            ax_tau.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, frameon=True)
            if mode == "tau":
                ax_tau.set_xlabel("ECE Frequency f [GHz]")
        if ax_fw is not None:
            ax_fw.set_ylabel("FWHM [cm]")
            ax_fw.set_xlabel("ECE Frequency f [GHz]")
            ax_fw.set_title("Spatial Resolution (FWHM) vs Frequency")
            ax_fw.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, frameon=True)

        self.fig_t5.tight_layout()
        self.canvas_t5.draw_idle()

    # =========================================================================
    # TAB 6 DRAW: Status & Data Table
    # =========================================================================
    def draw_status_tab(self) -> None:
        for item in self.status_tree.get_children():
            self.status_tree.delete(item)
        case = self.cases_map.get(self.status_case_var.get())
        if not case:
            self.status_summary_lbl.configure(text="")
            return

        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        counts: Dict[int, int] = {}
        n_ok = 0

        for p in case.points:
            counts[p.iray_status] = counts.get(p.iray_status, 0) + 1
            is_ok, reason = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
            if is_ok:
                n_ok += 1
            tag = "ng" if not is_ok else ("warn" if p.multimodal else "ok")
            desc = RAY_STATUS_DESCRIPTIONS.get(p.iray_status, ("Unknown", "Unknown"))[1]
            self.status_tree.insert(
                "",
                tk.END,
                tags=(tag,),
                values=(
                    f"{p.freq_ghz:.1f}",
                    p.iray_status,
                    reason,
                    desc,
                    f"{p.r_peak_m:.4f}" if np.isfinite(p.r_peak_m) else "-",
                    f"{p.rho_signed_peak:+.3f}" if np.isfinite(p.rho_signed_peak) else "-",
                    f"{p.fwhm_m*100:.2f}" if np.isfinite(p.fwhm_m) else "-",
                    f"{p.t_rad_kev:.2f}" if np.isfinite(p.t_rad_kev) else "-",
                    f"{p.t_plasma_kev:.2f}" if np.isfinite(p.t_plasma_kev) else "-",
                    f"{p.tau:.2f}" if np.isfinite(p.tau) else "-",
                    "YES" if p.multimodal else "-",
                ),
            )

        breakdown = ", ".join(f"st={k}: {v}" for k, v in sorted(counts.items()))
        self.status_summary_lbl.configure(text=f"Valid: {n_ok}/{len(case.points)}  |  Breakdown: {breakdown}")

    # =========================================================================
    # Exports & Interleaved Parallel GENRAY Execution
    # =========================================================================
    def save_rf_png(self) -> None:
        cases = self._selected_cases()
        if not cases:
            messagebox.showwarning("No cases", "Select at least one case first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".png", initialfile="ece_rf_plot.png", filetypes=[("PNG Image", "*.png")])
        if not path:
            return
        plot_rf_comparison_png(
            cases,
            Path(path),
            allowed_statuses=self._allowed_statuses(),
            min_tau=float(self.min_tau_var.get()),
            x_axis=self.axis_mode_var.get(),
            show_harmonics=self._selected_harmonics(),
        )
        messagebox.showinfo("Saved", f"Saved high-resolution R-f plot to:\n{path}")

    def export_status_csv(self) -> None:
        case = self.cases_map.get(self.status_case_var.get())
        if not case:
            return
        out_dir = filedialog.askdirectory(title="Choose folder to save CSV")
        if not out_dir:
            return
        files = export_csvs([case], Path(out_dir), allowed_statuses=self._allowed_statuses(), min_tau=float(self.min_tau_var.get()))
        messagebox.showinfo("Exported", "Saved CSV files:\n" + "\n".join(str(f) for f in files))

    def export_full_report(self) -> None:
        cases = self._selected_cases()
        if not cases:
            messagebox.showwarning("No cases", "Select at least one case first.")
            return
        out_dir = filedialog.askdirectory(title="Choose output folder for full PNG + CSV report")
        if not out_dir:
            return
        od = Path(out_dir)
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        plot_rf_comparison_png(cases, od / "rf_plot.png", allowed_statuses=allowed, min_tau=min_tau, x_axis=self.axis_mode_var.get(), show_harmonics=self._selected_harmonics())
        plot_4panel_overview_png(cases, od / "overview_4panel.png", allowed_statuses=allowed, min_tau=min_tau)
        for c in cases:
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in c.name)
            plot_emission_profiles_png(c, od / f"profiles_{safe}.png", allowed_statuses=allowed)
        export_csvs(cases, od, allowed_statuses=allowed, min_tau=min_tau)
        messagebox.showinfo("Exported", f"Full report (PNGs + CSVs) saved to:\n{od}")

    def abort_genray(self) -> None:
        if self._stop_event is not None:
            self._stop_event.set()
            self.run_status_lbl.configure(text="Aborting...")

    def _append_log(self, text: str) -> None:
        self.log_text.insert(tk.END, text)
        self.log_text.see(tk.END)

    def _update_progress(self, done: int, total: int, elapsed: float, eta: float) -> None:
        pct = 100.0 * done / max(1, total)
        self.progress_bar["value"] = pct
        self.run_status_lbl.configure(
            text=f"Running: {done}/{total} freqs ({pct:.0f}%)  |  Elapsed: {elapsed:.0f}s  |  ETA: {eta:.0f}s"
        )

    def start_genray_thread(self) -> None:
        self._save_settings()
        try:
            fce0 = float(self.run_fce0_var.get())
            fmin = float(self.run_fmin_var.get())
            fmax = float(self.run_fmax_var.get())
            df = float(self.run_df_var.get())
            wallr = float(self.run_wallr_var.get())
            n_workers = max(1, int(self.run_workers_var.get()))
            timeout_sec = int(float(self.run_timeout_var.get()))
            stall_sec = int(float(self.run_stall_var.get()))
            adaptive = bool(self.run_adaptive_var.get())
            nfreq = max(2, int(round((fmax - fmin) / df)) + 1)
            updates: Dict[str, Dict[str, Any]] = {
                "emission": {
                    "i_emission": 1,
                    "nfreq": nfreq,
                    "freq00": fmin / fce0,
                    "freq01": fmax / fce0,
                    "wallr": wallr,
                    "i_emission_spectrum": 0,
                }
            }
            ioxm_str = self.run_ioxm_var.get()
            if ioxm_str.startswith("-1"):
                updates["wave"] = {"ioxm": -1}
            elif ioxm_str.startswith("+1"):
                updates["wave"] = {"ioxm": 1}

            id_val = self._parse_leading_int(self.run_id_var.get())
            if id_val is not None:
                updates.setdefault("dispers", {})["id"] = id_val

            iab_val = self._parse_leading_int(self.run_iabsorp_var.get())
            if iab_val is not None:
                updates.setdefault("dispers", {})["iabsorp"] = iab_val

            if self.run_use_los_var.get():
                updates["eccone"] = {
                    "rst(1)": float(self.run_rst_var.get()),
                    "zst(1)": float(self.run_zst_var.get()),
                    "alfast(1)": float(self.run_alfast_var.get()),
                    "betast(1)": float(self.run_betast_var.get()),
                }

            for line in self.extra_text.get("1.0", tk.END).splitlines():
                line = line.strip()
                if not line or ":" not in line or "=" not in line:
                    continue
                sec, rest = line.split(":", 1)
                k, v = rest.split("=", 1)
                sec, k, v = sec.strip(), k.strip(), v.strip()
                try:
                    val: Any = int(v)
                except ValueError:
                    try:
                        val = float(v.replace("d", "e").replace("D", "e"))
                    except ValueError:
                        val = v
                updates.setdefault(sec, {})[k] = val
        except Exception as exc:
            messagebox.showerror("Input Error", f"Invalid parameter value:\n{exc}")
            return

        case_name = self.run_case_name_var.get().strip() or "custom_case"
        out_root = Path(self.run_out_root_var.get())
        target_dir = out_root / case_name

        # Overwrite protection dialog if existing genray.nc is present
        if (target_dir / "genray.nc").exists():
            ans = messagebox.askyesnocancel(
                "Folder Already Exists",
                f"'{case_name}/genray.nc' already exists.\n\n"
                "Yes: Overwrite existing folder\n"
                "No: Create new folder with suffix (_v2, _v3...)\n"
                "Cancel: Abort",
            )
            if ans is None:
                return
            if ans is False:
                suffix = 2
                while (out_root / f"{case_name}_v{suffix}").exists():
                    suffix += 1
                case_name = f"{case_name}_v{suffix}"
                self._updating_auto_name = True
                self.run_case_name_var.set(case_name)
                self._updating_auto_name = False
                target_dir = out_root / case_name

        base_dat = self.run_base_dat_var.get()
        xgenray_bin = self.run_xgenray_var.get()

        self._stop_event = threading.Event()
        self.run_btn.configure(state=tk.DISABLED)
        self.abort_btn.configure(state=tk.NORMAL)
        self.progress_bar["value"] = 0
        self.run_status_lbl.configure(text=f"Starting {case_name} ({nfreq} freqs, {n_workers} worker(s))...")
        self.log_text.delete("1.0", tk.END)
        self._append_log(
            f"=== Starting GENRAY (Interleaved Parallel) ===\n"
            f"  Target dir : {target_dir}\n"
            f"  Freqs      : {fmin}..{fmax} GHz (df={df} GHz, nfreq={nfreq})\n"
            f"  Workers    : {n_workers}  |  Timeout={timeout_sec}s (auto-extend={adaptive}, stall={stall_sec}s)\n"
            f"  Overrides  : {updates}\n\n"
        )

        def _on_line(line: str) -> None:
            self.after(0, lambda ln=line: self._append_log(ln))

        def _on_prog(done: int, tot: int, el: float, eta: float) -> None:
            self.after(0, lambda d=done, t=tot, e=el, a=eta: self._update_progress(d, t, e, a))

        def _worker() -> None:
            try:
                nc_out, log_txt = run_genray_parallel(
                    base_dat,
                    xgenray_bin,
                    target_dir,
                    updates,
                    n_workers=n_workers,
                    timeout_sec=timeout_sec,
                    adaptive_timeout=adaptive,
                    stall_timeout_sec=stall_sec,
                    on_log_line=_on_line,
                    on_progress=_on_prog,
                    stop_event=self._stop_event,
                )
                self.after(0, lambda: self._on_run_finished(nc_out, log_txt, None))
            except Exception as exc:
                self.after(0, lambda msg=str(exc): self._on_run_finished(None, "", msg))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_run_finished(self, nc_out: Optional[Path], log_txt: str, err: Optional[str]) -> None:
        self.run_btn.configure(state=tk.NORMAL)
        self.abort_btn.configure(state=tk.DISABLED)
        self._stop_event = None
        if err:
            self.run_status_lbl.configure(text="Stopped / Failed.")
            self._append_log(f"\nERROR: {err}\n")
            messagebox.showerror("GENRAY Error", err)
            return
        self.progress_bar["value"] = 100
        self.run_status_lbl.configure(text=f"Completed: {nc_out}")
        self._append_log(f"\n=== Completed successfully: {nc_out} ===\n")
        self.reload_cases()
        messagebox.showinfo("Done", f"GENRAY finished successfully!\nOutput: {nc_out}")


def main() -> None:
    initial_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    app = ECEDesktopApp(initial_dir=initial_dir)
    app.mainloop()


if __name__ == "__main__":
    main()
