#!/usr/bin/env python3
"""
GENRAY ECE Desktop Workbench (tkinter + matplotlib)

Clean, publication-grade native desktop GUI for Tokamak ECE analysis:
- No web server, no browser, no Streamlit/Plotly/Pandas required.
- Dependencies: Python standard library (tkinter) + numpy, scipy, matplotlib.
- Persistent workspace paths via ece_settings.json (survives code updates!).
- Real-time streaming GENRAY log, progress bar + ETA, adaptive timeout,
  Abort button, and multi-process parallel frequency sweep.
- Correct (nz, nr) poloidal equilibrium contour + automatic g-eqdsk LCFS & vacuum wall.

Launch:
    python3 ece_gui.py
"""

from __future__ import annotations

import json
import os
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
    RAY_STATUS_DESCRIPTIONS,
    ideal_resonance_f_ghz,
    load_ece_case,
    parse_geqdsk,
    point_filter_status,
    read_genray_dat_defaults,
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
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.labelsize": 11.0,
            "xtick.labelsize": 9.8,
            "ytick.labelsize": 9.8,
            "legend.fontsize": 9.2,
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


class ECEDesktopApp(tk.Tk):
    def __init__(self, initial_dir: Optional[Path] = None) -> None:
        super().__init__()
        _apply_mpl_scientific_style()

        self.title("GENRAY ECE Workbench")
        self.geometry("1460x900")
        self.minsize(1120, 720)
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
        self.cases_map: Dict[str, ECECaseResult] = {}
        self.case_vars: Dict[str, tk.BooleanVar] = {}
        self.manual_nc_paths: List[Path] = []
        self._saved_settings = saved
        self._stop_event: Optional[threading.Event] = None

        # Filter & plot option variables
        self.status_vars: Dict[int, tk.BooleanVar] = {
            2: tk.BooleanVar(value=True),
            3: tk.BooleanVar(value=True),
            4: tk.BooleanVar(value=True),
        }
        self.allow_other_status_var = tk.BooleanVar(value=False)
        self.min_tau_var = tk.DoubleVar(value=0.0)
        self.axis_mode_var = tk.StringVar(value="R")
        self.harm_vars: Dict[int, tk.BooleanVar] = {
            1: tk.BooleanVar(value=True),
            2: tk.BooleanVar(value=True),
            3: tk.BooleanVar(value=True),
        }
        self.show_axis_line_var = tk.BooleanVar(value=True)
        self.show_multi_var = tk.BooleanVar(value=True)
        self.show_wall_var = tk.BooleanVar(value=False)
        self.panel_visible = True

        # Tab 2 (Emission Profile) state
        self.inspect_case_var = tk.StringVar(value="")
        self.prof_freq_vars: List[tk.BooleanVar] = []
        self.prof_show_fwhm_var = tk.BooleanVar(value=True)

        # Tab 3 (Ray Trajectory) state
        self.rz_freq_vars: List[tk.BooleanVar] = []
        self.rz_aspect_var = tk.StringVar(value="stretch")
        self.rz_z_margin_var = tk.DoubleVar(value=0.35)
        self.rz_show_fwhm_var = tk.BooleanVar(value=True)
        self.rz_show_peaks_var = tk.BooleanVar(value=True)
        self.rz_show_vessel_var = tk.BooleanVar(value=True)

        # Tab 4 & 5 state
        self.spectra_mode_var = tk.StringVar(value="all")
        self.status_case_var = tk.StringVar(value="")

        # Build UI layout
        self._build_top_bar()
        self._build_main_body()

        self.protocol("WM_DELETE_WINDOW", self._on_close)

        # Load initial cases and draw
        self.reload_cases()
        self._load_base_dat_defaults(silent=True)

    # =========================================================================
    # Settings Persistence (survives code updates on office PC!)
    # =========================================================================
    def _load_settings(self) -> Dict[str, Any]:
        if self.settings_path.exists():
            try:
                return json.loads(self.settings_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_settings(self) -> None:
        data = {
            "scan_dir": self.scan_dir_var.get(),
            "eqdsk_override": self.eqdsk_override_path or "",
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
        style.configure("TCheckbutton", background="#f4f5f7", foreground="#1a1a1a", font=("Helvetica", 9))
        style.configure("White.TCheckbutton", background="#ffffff", foreground="#1a1a1a", font=("Helvetica", 9))
        style.configure("WhiteNG.TCheckbutton", background="#ffffff", foreground="#b3261e", font=("Helvetica", 9))
        style.configure("TRadiobutton", background="#f4f5f7", foreground="#1a1a1a", font=("Helvetica", 9))
        style.configure("TLabelframe", background="#f4f5f7", foreground="#222222")
        style.configure("TLabelframe.Label", background="#f4f5f7", foreground="#111111", font=("Helvetica", 9, "bold"))
        style.configure("TNotebook", background="#f4f5f7", borderwidth=0)
        style.configure("TNotebook.Tab", padding=[12, 5], font=("Helvetica", 10))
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

        self.toggle_panel_btn = ttk.Button(top, text="Hide Panel >>", width=14, command=self.toggle_right_panel)
        self.toggle_panel_btn.pack(side=tk.RIGHT)
        ttk.Button(top, text="Export Report...", width=15, command=self.export_full_report).pack(side=tk.RIGHT, padx=(0, 6))
        ttk.Button(top, text="Reload Data", width=12, command=self.reload_cases).pack(side=tk.RIGHT, padx=(0, 6))

    def _build_main_body(self) -> None:
        self.body = ttk.Frame(self, padding=(8, 0, 8, 8))
        self.body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.notebook = ttk.Notebook(self.body)
        self.notebook.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.right_panel = ttk.Frame(self.body, width=235, padding=(8, 0, 0, 0))
        self.right_panel.pack(side=tk.RIGHT, fill=tk.Y)
        self.right_panel.pack_propagate(False)

        self._build_right_panel()
        self._build_tab_rf()
        self._build_tab_profile()
        self._build_tab_rz()
        self._build_tab_spectra()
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

        canvas_wrap = tk.Canvas(f_cases, bg="#f4f5f7", highlightthickness=0, height=130)
        sb = ttk.Scrollbar(f_cases, orient=tk.VERTICAL, command=canvas_wrap.yview)
        self.cases_inner = ttk.Frame(canvas_wrap)
        self.cases_inner.bind(
            "<Configure>", lambda _e: canvas_wrap.configure(scrollregion=canvas_wrap.bbox("all"))
        )
        canvas_wrap.create_window((0, 0), window=self.cases_inner, anchor="nw")
        canvas_wrap.configure(yscrollcommand=sb.set)
        canvas_wrap.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)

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
    # Helper: Embed Matplotlib Figure + Standard Toolbar
    # =========================================================================
    def _create_mpl_canvas(self, parent: ttk.Frame) -> Tuple[Figure, FigureCanvasTkAgg]:
        fig = Figure(figsize=(9.0, 5.8), dpi=100, facecolor="#ffffff")
        canvas = FigureCanvasTkAgg(fig, master=parent)
        toolbar_frame = ttk.Frame(parent)
        toolbar_frame.pack(side=tk.TOP, fill=tk.X)
        toolbar = NavigationToolbar2Tk(canvas, toolbar_frame)
        toolbar.update()
        canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        return fig, canvas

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
        elif style == "circle":
            cv.create_oval(6, 2, 16, 12, outline=color, width=2.0)
        return cv

    # =========================================================================
    # TAB 1: R-f Map + Interactive Legend Toggle Panel
    # =========================================================================
    def _build_tab_rf(self) -> None:
        tab = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(tab, text="1. R-f Map")

        upper = ttk.Frame(tab)
        upper.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        plot_frame = ttk.Frame(upper)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig_rf, self.canvas_rf = self._create_mpl_canvas(plot_frame)

        legend_outer = tk.Frame(upper, bg="#ffffff", highlightbackground="#bbbbbb", highlightthickness=1, width=230)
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

        leg_wrap = tk.Frame(legend_outer, bg="#ffffff")
        leg_wrap.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=4)
        leg_canvas = tk.Canvas(leg_wrap, bg="#ffffff", highlightthickness=0)
        leg_sb = ttk.Scrollbar(leg_wrap, orient=tk.VERTICAL, command=leg_canvas.yview)
        self.rf_legend_cases_frame = tk.Frame(leg_canvas, bg="#ffffff")
        self.rf_legend_cases_frame.bind(
            "<Configure>", lambda _e: leg_canvas.configure(scrollregion=leg_canvas.bbox("all"))
        )
        leg_canvas.create_window((0, 0), window=self.rf_legend_cases_frame, anchor="nw")
        leg_canvas.configure(yscrollcommand=leg_sb.set)
        leg_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        leg_sb.pack(side=tk.RIGHT, fill=tk.Y)

        tk.Frame(legend_outer, bg="#dddddd", height=1).pack(fill=tk.X, padx=6, pady=4)
        tk.Label(
            legend_outer, text="Reference Overlays", bg="#ffffff", fg="#333333", font=("Helvetica", 9, "bold"), anchor="w", padx=8
        ).pack(fill=tk.X)

        ref_box = tk.Frame(legend_outer, bg="#ffffff", padx=6, pady=4)
        ref_box.pack(fill=tk.X)

        for h in (1, 2, 3):
            row = tk.Frame(ref_box, bg="#ffffff")
            row.pack(fill=tk.X, pady=1)
            self._make_swatch(row, "#666666", "dashed").pack(side=tk.LEFT, padx=(0, 4))
            ttk.Checkbutton(
                row, text=f"Cold {h}f_ce (1/R)", variable=self.harm_vars[h], style="White.TCheckbutton", command=self.refresh_all_views
            ).pack(side=tk.LEFT)

        row_ax = tk.Frame(ref_box, bg="#ffffff")
        row_ax.pack(fill=tk.X, pady=1)
        self._make_swatch(row_ax, "#888888", "dotted").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Checkbutton(
            row_ax, text="Magnetic Axis R_axis", variable=self.show_axis_line_var, style="White.TCheckbutton", command=self.refresh_all_views
        ).pack(side=tk.LEFT)

        row_mp = tk.Frame(ref_box, bg="#ffffff")
        row_mp.pack(fill=tk.X, pady=1)
        self._make_swatch(row_mp, "#e67e22", "circle").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Checkbutton(
            row_mp, text="Multi-peak (overlap)", variable=self.show_multi_var, style="White.TCheckbutton", command=self.refresh_all_views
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
        for child in self.rf_legend_cases_frame.winfo_children():
            child.destroy()

        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        for idx, (name, case) in enumerate(self.cases_map.items()):
            color = PALETTE[idx % len(PALETTE)]
            n_ok = len(case.valid_points(allowed_statuses=allowed, min_tau=min_tau))
            row = tk.Frame(self.rf_legend_cases_frame, bg="#ffffff")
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
    # TAB 2: Emission Profile (Multi-Frequency Overlay + Right Frequency List)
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
        self.fig_prof, self.canvas_prof = self._create_mpl_canvas(plot_frame)

        freq_outer = tk.Frame(body, bg="#ffffff", highlightbackground="#bbbbbb", highlightthickness=1, width=250)
        freq_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0), pady=(32, 4))
        freq_outer.pack_propagate(False)

        tk.Label(
            freq_outer,
            text="Frequency Channels (Click to Toggle)",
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
        ttk.Button(f_btns, text="All OK", width=7, command=self._select_all_ok_freqs).pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(f_btns, text="All", width=5, command=lambda: self._set_all_freqs(True)).pack(side=tk.LEFT, padx=(0, 3))
        ttk.Button(f_btns, text="None", width=6, command=lambda: self._set_all_freqs(False)).pack(side=tk.LEFT)

        tk.Frame(freq_outer, bg="#dddddd", height=1).pack(fill=tk.X, padx=6, pady=2)

        list_wrap = tk.Frame(freq_outer, bg="#ffffff")
        list_wrap.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.prof_freq_canvas = tk.Canvas(list_wrap, bg="#ffffff", highlightthickness=0)
        freq_sb = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=self.prof_freq_canvas.yview)
        self.prof_freq_inner = tk.Frame(self.prof_freq_canvas, bg="#ffffff")
        self.prof_freq_inner.bind(
            "<Configure>", lambda _e: self.prof_freq_canvas.configure(scrollregion=self.prof_freq_canvas.bbox("all"))
        )
        self.prof_freq_canvas.create_window((0, 0), window=self.prof_freq_inner, anchor="nw")
        self.prof_freq_canvas.configure(yscrollcommand=freq_sb.set)
        self.prof_freq_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        freq_sb.pack(side=tk.RIGHT, fill=tk.Y)

    def _rebuild_prof_freq_list(self, reset_to_ok: bool = True) -> None:
        for child in self.prof_freq_inner.winfo_children():
            child.destroy()

        case = self.cases_map.get(self.inspect_case_var.get())
        if not case or not case.points:
            self.prof_freq_vars = []
            return

        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        n_total = len(case.points)

        prev_vals = [v.get() for v in self.prof_freq_vars] if (not reset_to_ok and len(self.prof_freq_vars) == n_total) else None
        self.prof_freq_vars = []

        for i, p in enumerate(case.points):
            is_ok, reason = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
            default_on = prev_vals[i] if prev_vals is not None else is_ok
            var = tk.BooleanVar(value=default_on)
            self.prof_freq_vars.append(var)

            col = _freq_color_hex(i, n_total)
            row = tk.Frame(self.prof_freq_inner, bg="#ffffff")
            row.pack(fill=tk.X, pady=1)

            self._make_swatch(row, col, "solid").pack(side=tk.LEFT, padx=(2, 4))
            txt = f"{p.freq_ghz:5.1f} GHz  [{reason}]"
            style_name = "White.TCheckbutton" if is_ok else "WhiteNG.TCheckbutton"
            ttk.Checkbutton(
                row,
                text=txt,
                variable=var,
                style=style_name,
                command=self.draw_profile_tab,
            ).pack(side=tk.LEFT, anchor="w")

    def _select_all_ok_freqs(self) -> None:
        case = self.cases_map.get(self.inspect_case_var.get())
        if not case:
            return
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        for i, p in enumerate(case.points):
            if i < len(self.prof_freq_vars):
                is_ok, _ = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
                self.prof_freq_vars[i].set(is_ok)
        self.draw_profile_tab()

    def _set_all_freqs(self, flag: bool) -> None:
        for v in self.prof_freq_vars:
            v.set(flag)
        self.draw_profile_tab()

    # =========================================================================
    # TAB 3: Poloidal Ray Trajectory (Correct (nz,nr) + LCFS/Wall + Dual-Panel Zoom)
    # =========================================================================
    def _build_tab_rz(self) -> None:
        tab = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(tab, text="3. Ray Trajectory (R-Z)")

        ctrl = ttk.Frame(tab, padding=(4, 2, 4, 4))
        ctrl.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(ctrl, text="Case:").pack(side=tk.LEFT, padx=(0, 4))
        self.rz_case_cb = ttk.Combobox(ctrl, textvariable=self.inspect_case_var, state="readonly", width=22)
        self.rz_case_cb.pack(side=tk.LEFT, padx=(0, 8))
        self.rz_case_cb.bind("<<ComboboxSelected>>", lambda _e: self._on_inspect_case_changed())

        ttk.Label(ctrl, text="Zoom Aspect:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Radiobutton(ctrl, text="Stretch Z", value="stretch", variable=self.rz_aspect_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Radiobutton(ctrl, text="Equal (1:1)", value="equal", variable=self.rz_aspect_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Label(ctrl, text="Z margin [m]:").pack(side=tk.LEFT, padx=(0, 3))
        zm_spin = ttk.Spinbox(
            ctrl,
            from_=0.05,
            to=3.0,
            increment=0.1,
            textvariable=self.rz_z_margin_var,
            width=5,
            command=self.draw_rz_tab,
        )
        zm_spin.pack(side=tk.LEFT, padx=(0, 8))
        zm_spin.bind("<Return>", lambda _e: self.draw_rz_tab())

        ttk.Checkbutton(ctrl, text="FWHM zone", variable=self.rz_show_fwhm_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Checkbutton(ctrl, text="Peaks", variable=self.rz_show_peaks_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Checkbutton(ctrl, text="LCFS/Wall", variable=self.rz_show_vessel_var, command=self.draw_rz_tab).pack(side=tk.LEFT, padx=(0, 8))

        ttk.Button(ctrl, text="Load eqdsk...", width=12, command=self.browse_eqdsk_override).pack(side=tk.LEFT, padx=(0, 8))

        self.rz_info_lbl = ttk.Label(ctrl, text="", font=("Helvetica", 10))
        self.rz_info_lbl.pack(side=tk.RIGHT)

        body = ttk.Frame(tab)
        body.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        plot_frame = ttk.Frame(body)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fig_rz, self.canvas_rz = self._create_mpl_canvas(plot_frame)

        rz_outer = tk.Frame(body, bg="#ffffff", highlightbackground="#bbbbbb", highlightthickness=1, width=250)
        rz_outer.pack(side=tk.RIGHT, fill=tk.Y, padx=(6, 0), pady=(32, 4))
        rz_outer.pack_propagate(False)

        tk.Label(
            rz_outer,
            text="Rays / Frequencies (Toggle)",
            bg="#f0f2f5",
            fg="#111111",
            font=("Helvetica", 9, "bold"),
            anchor="w",
            padx=8,
            pady=5,
        ).pack(fill=tk.X)

        leg_note = tk.Frame(rz_outer, bg="#ffffff", padx=8, pady=4)
        leg_note.pack(fill=tk.X)
        tk.Label(leg_note, text="Thin line: full ray path", bg="#ffffff", fg="#444444", font=("Helvetica", 8), anchor="w").pack(fill=tk.X)
        tk.Label(leg_note, text="Thick line: FWHM emission zone", bg="#ffffff", fg="#444444", font=("Helvetica", 8), anchor="w").pack(fill=tk.X)
        tk.Label(leg_note, text="Green: LCFS / Black: Vessel Wall", bg="#ffffff", fg="#2e7d32", font=("Helvetica", 8), anchor="w").pack(fill=tk.X)

        f_btns = tk.Frame(rz_outer, bg="#ffffff", padx=6, pady=4)
        f_btns.pack(fill=tk.X)
        ttk.Button(f_btns, text="All OK", width=6, command=self._rz_select_all_ok).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(f_btns, text="Pick 5", width=6, command=self._rz_pick_sample5).pack(side=tk.LEFT, padx=(0, 2))
        ttk.Button(f_btns, text="None", width=5, command=lambda: self._rz_set_all_freqs(False)).pack(side=tk.LEFT)

        tk.Frame(rz_outer, bg="#dddddd", height=1).pack(fill=tk.X, padx=6, pady=2)

        list_wrap = tk.Frame(rz_outer, bg="#ffffff")
        list_wrap.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)

        self.rz_freq_canvas = tk.Canvas(list_wrap, bg="#ffffff", highlightthickness=0)
        rz_sb = ttk.Scrollbar(list_wrap, orient=tk.VERTICAL, command=self.rz_freq_canvas.yview)
        self.rz_freq_inner = tk.Frame(self.rz_freq_canvas, bg="#ffffff")
        self.rz_freq_inner.bind(
            "<Configure>", lambda _e: self.rz_freq_canvas.configure(scrollregion=self.rz_freq_canvas.bbox("all"))
        )
        self.rz_freq_canvas.create_window((0, 0), window=self.rz_freq_inner, anchor="nw")
        self.rz_freq_canvas.configure(yscrollcommand=rz_sb.set)
        self.rz_freq_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        rz_sb.pack(side=tk.RIGHT, fill=tk.Y)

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

    def _rebuild_rz_freq_list(self, reset_to_ok: bool = True) -> None:
        for child in self.rz_freq_inner.winfo_children():
            child.destroy()

        case = self.cases_map.get(self.inspect_case_var.get())
        if not case or not case.points:
            self.rz_freq_vars = []
            return

        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        n_total = len(case.points)

        prev_vals = [v.get() for v in self.rz_freq_vars] if (not reset_to_ok and len(self.rz_freq_vars) == n_total) else None
        self.rz_freq_vars = []

        for i, p in enumerate(case.points):
            is_ok, reason = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
            default_on = prev_vals[i] if prev_vals is not None else is_ok
            var = tk.BooleanVar(value=default_on)
            self.rz_freq_vars.append(var)

            col = _freq_color_hex(i, n_total)
            row = tk.Frame(self.rz_freq_inner, bg="#ffffff")
            row.pack(fill=tk.X, pady=1)

            self._make_swatch(row, col, "solid").pack(side=tk.LEFT, padx=(2, 4))
            txt = f"{p.freq_ghz:5.1f} GHz  [{reason}]"
            style_name = "White.TCheckbutton" if is_ok else "WhiteNG.TCheckbutton"
            ttk.Checkbutton(
                row,
                text=txt,
                variable=var,
                style=style_name,
                command=self.draw_rz_tab,
            ).pack(side=tk.LEFT, anchor="w")

    def _rz_select_all_ok(self) -> None:
        case = self.cases_map.get(self.inspect_case_var.get())
        if not case:
            return
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        for i, p in enumerate(case.points):
            if i < len(self.rz_freq_vars):
                is_ok, _ = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
                self.rz_freq_vars[i].set(is_ok)
        self.draw_rz_tab()

    def _rz_pick_sample5(self) -> None:
        case = self.cases_map.get(self.inspect_case_var.get())
        if not case:
            return
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        ok_indices = [
            i for i, p in enumerate(case.points)
            if point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)[0]
        ]
        for v in self.rz_freq_vars:
            v.set(False)
        if ok_indices:
            picks = np.linspace(0, len(ok_indices) - 1, min(5, len(ok_indices)), dtype=int)
            for k in picks:
                self.rz_freq_vars[ok_indices[int(k)]].set(True)
        self.draw_rz_tab()

    def _rz_set_all_freqs(self, flag: bool) -> None:
        for v in self.rz_freq_vars:
            v.set(flag)
        self.draw_rz_tab()

    # =========================================================================
    # TAB 4: Frequency Spectra (T_rad vs Te, Optical Depth tau, FWHM)
    # =========================================================================
    def _build_tab_spectra(self) -> None:
        tab = ttk.Frame(self.notebook, padding=4)
        self.notebook.add(tab, text="4. Spectra (T_rad / tau / FWHM)")

        ctrl = ttk.Frame(tab, padding=(4, 2, 4, 4))
        ctrl.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(ctrl, text="View:").pack(side=tk.LEFT, padx=(0, 6))
        for label, val in [
            ("All 3 Stacked", "all"),
            ("T_rad vs T_e Only", "temp"),
            ("Optical Depth tau Only", "tau"),
            ("Spatial Resolution FWHM Only", "fwhm"),
        ]:
            ttk.Radiobutton(
                ctrl, text=label, value=val, variable=self.spectra_mode_var, command=self.draw_spectra_tab
            ).pack(side=tk.LEFT, padx=(0, 10))

        plot_frame = ttk.Frame(tab)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.fig_spec, self.canvas_spec = self._create_mpl_canvas(plot_frame)

    # =========================================================================
    # TAB 5: Status & Data Table
    # =========================================================================
    def _build_tab_status(self) -> None:
        tab = ttk.Frame(self.notebook, padding=6)
        self.notebook.add(tab, text="5. Status & Data")

        top = ttk.Frame(tab)
        top.pack(side=tk.TOP, fill=tk.X, pady=(0, 6))
        ttk.Label(top, text="Case:").pack(side=tk.LEFT, padx=(0, 4))
        self.status_case_cb = ttk.Combobox(top, textvariable=self.status_case_var, state="readonly", width=28)
        self.status_case_cb.pack(side=tk.LEFT, padx=(0, 12))
        self.status_case_cb.bind("<<ComboboxSelected>>", lambda _e: self.draw_status_tab())

        self.status_summary_lbl = ttk.Label(top, text="", font=("Helvetica", 10))
        self.status_summary_lbl.pack(side=tk.LEFT)

        ttk.Button(top, text="Export CSV...", command=self.export_status_csv).pack(side=tk.RIGHT)

        cols = ("freq", "status", "ok", "meaning", "r_peak", "fwhm", "trad", "te", "tau", "multi")
        frame_tbl = ttk.Frame(tab)
        frame_tbl.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.status_tree = ttk.Treeview(frame_tbl, columns=cols, show="headings")
        col_defs = {
            "freq": ("f [GHz]", 72),
            "status": ("iray_status", 78),
            "ok": ("Filter Decision", 125),
            "meaning": ("Status Description", 220),
            "r_peak": ("R_peak [m]", 85),
            "fwhm": ("FWHM [cm]", 80),
            "trad": ("T_rad [keV]", 80),
            "te": ("T_e [keV]", 80),
            "tau": ("tau", 68),
            "multi": ("Multi-peak", 75),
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
    # TAB 6: GENRAY Launcher (Parallel, Live Log, Progress Bar, Adaptive Timeout)
    # =========================================================================
    def _build_tab_launcher(self) -> None:
        tab = ttk.Frame(self.notebook, padding=10)
        self.notebook.add(tab, text="6. Run GENRAY")

        saved = self._saved_settings
        self.run_xgenray_var = tk.StringVar(value=saved.get("xgenray_bin") or str(self.script_dir.parent / "genray" / "xgenray"))
        self.run_base_dat_var = tk.StringVar(value=saved.get("base_dat") or str(self.script_dir.parent / "test_run" / "genray.dat"))
        self.run_out_root_var = tk.StringVar(value=saved.get("out_root") or str(self.script_dir.parent / "demo_runs"))
        self.run_case_name_var = tk.StringVar(value="custom_case_01")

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

        # Execution / parallel / timeout controls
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

            ttk.Button(parent, text="Browse...", width=10, command=_browse).grid(row=row, column=2, pady=2)

        f_paths.columnconfigure(1, weight=1)
        _path_row(f_paths, 0, "xgenray binary:", self.run_xgenray_var)
        _path_row(f_paths, 1, "Base genray.dat:", self.run_base_dat_var, on_pick=lambda: self._load_base_dat_defaults(silent=False))
        _path_row(f_paths, 2, "Output parent dir:", self.run_out_root_var, is_dir=True)
        ttk.Label(f_paths, text="New case folder name:", width=20).grid(row=3, column=0, sticky="w", pady=2)
        ttk.Entry(f_paths, textvariable=self.run_case_name_var).grid(row=3, column=1, sticky="ew", padx=6, pady=2)
        ttk.Button(f_paths, text="Load Defaults", width=12, command=lambda: self._load_base_dat_defaults(silent=False)).grid(row=3, column=2, pady=2)

        self.dat_info_lbl = ttk.Label(f_paths, text="", foreground="#444444", font=("Helvetica", 9))
        self.dat_info_lbl.grid(row=4, column=0, columnspan=3, sticky="w", pady=(2, 0))

        # Parameters 3-column grid
        f_params = ttk.Frame(tab)
        f_params.pack(fill=tk.X, pady=(0, 8))
        for i in range(3):
            f_params.columnconfigure(i, weight=1)

        g1 = ttk.LabelFrame(f_params, text="Mode & Finite-Temp Physics", padding=8)
        g1.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        ttk.Label(g1, text="Mode (ioxm):").grid(row=0, column=0, sticky="w", pady=2)
        ttk.Combobox(g1, textvariable=self.run_ioxm_var, state="readonly", values=["Unchanged", "-1 (X-mode)", "+1 (O-mode)"], width=24).grid(row=0, column=1, sticky="ew", pady=2)
        ttk.Label(g1, text="Dispersion (id):").grid(row=1, column=0, sticky="w", pady=2)
        id_cb = ttk.Combobox(
            g1,
            textvariable=self.run_id_var,
            state="readonly",
            values=[
                "Unchanged",
                "2 (Cold dispersion / OFF)",
                "10 (Relativistic WT-Mazzucato / ON)",
                "4 (Relativistic Mazzucato / ON)",
                "7 (Relativistic Shkarofsky / ON)",
                "12 (Relativistic WT-NelsonMelby / ON)",
            ],
            width=28,
        )
        id_cb.grid(row=1, column=1, sticky="ew", pady=2)
        id_cb.bind("<<ComboboxSelected>>", self._on_dispersion_preset_selected)

        ttk.Label(g1, text="Absorption (iabsorp):").grid(row=2, column=0, sticky="w", pady=2)
        ttk.Combobox(
            g1,
            textvariable=self.run_iabsorp_var,
            state="readonly",
            values=[
                "Unchanged",
                "7 (Cold Herm + Rel Anti-Herm)",
                "1 (Mazzucato Relativistic)",
                "5 (Shkarofsky Relativistic)",
                "12 (Nelson-Melby Relativistic)",
            ],
            width=28,
        ).grid(row=2, column=1, sticky="ew", pady=2)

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
        ttk.Checkbutton(g3, text="Override antenna pos/angle (auto-ON on edit)", variable=self.run_use_los_var).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 4))
        for r, (lbl, var) in enumerate([
            ("rst(1) [m]:", self.run_rst_var),
            ("zst(1) [m]:", self.run_zst_var),
            ("alfast(1) [deg]:", self.run_alfast_var),
            ("betast(1) [deg]:", self.run_betast_var),
        ], start=1):
            ttk.Label(g3, text=lbl).grid(row=r, column=0, sticky="w", pady=2)
            ent = ttk.Entry(g3, textvariable=var, width=12)
            ent.grid(row=r, column=1, sticky="w", pady=2)
            # Auto-enable override as soon as the user types in any LOS field!
            ent.bind("<KeyRelease>", lambda _e: self.run_use_los_var.set(True))

        # Execution & Parallelism bar
        f_exec = ttk.LabelFrame(tab, text="Parallel Execution & Timeout Control", padding=6)
        f_exec.pack(fill=tk.X, pady=(0, 6))

        ttk.Label(f_exec, text="Parallel Workers:").pack(side=tk.LEFT, padx=(0, 4))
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

        # Action row + Progress bar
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
        self.log_text = tk.Text(f_log, height=9, font=("Courier", 9), bg="#fafafa", yscrollcommand=log_sb.set)
        log_sb.configure(command=self.log_text.yview)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        log_sb.pack(side=tk.RIGHT, fill=tk.Y)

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
            text=f"Base file defaults -> istart={istart}, raypatt={raypatt}, id={cur_id}, iabsorp={cur_iab}, rst={rst}, zst={zst}, alfast={alf}, betast={bet}{warn_istart}"
        )

    def _on_dispersion_preset_selected(self, _event: Any = None) -> None:
        id_str = self.run_id_var.get()
        if id_str.startswith("2 "):
            self.run_iabsorp_var.set("7 (Cold Herm + Rel Anti-Herm)")
        elif id_str.startswith("10 ") or id_str.startswith("4 "):
            self.run_iabsorp_var.set("1 (Mazzucato Relativistic)")
        elif id_str.startswith("7 "):
            self.run_iabsorp_var.set("5 (Shkarofsky Relativistic)")
        elif id_str.startswith("12 "):
            self.run_iabsorp_var.set("12 (Nelson-Melby Relativistic)")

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
        self._rebuild_prof_freq_list(reset_to_ok=True)
        self._rebuild_rz_freq_list(reset_to_ok=True)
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

        scan_root = Path(self.scan_dir_var.get())
        nc_files: List[Path] = []
        if scan_root.exists():
            for p in sorted(scan_root.rglob("*.nc")):
                if "one_ray_point" in p.name or "_chunk_" in str(p):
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
                )
                key = case.name
                if key in self.cases_map:
                    key = f"{case.name} ({nc.parent.parent.name})"
                    case.name = key
                self.cases_map[key] = case
            except Exception:
                continue

        for child in self.cases_inner.winfo_children():
            child.destroy()

        for name in self.cases_map.keys():
            var = tk.BooleanVar(value=prev_checked.get(name, True))
            self.case_vars[name] = var
            ttk.Checkbutton(self.cases_inner, text=name, variable=var, command=self.refresh_all_views).pack(anchor="w", pady=1)

        names = list(self.cases_map.keys())
        self.prof_case_cb["values"] = names
        self.rz_case_cb["values"] = names
        self.status_case_cb["values"] = names
        if names:
            if self.inspect_case_var.get() not in names:
                self.inspect_case_var.set(names[0])
            if self.status_case_var.get() not in names:
                self.status_case_var.set(names[0])
            first_case = self.cases_map[names[0]]
            if np.isfinite(first_case.freq_ce0_ghz):
                self.run_fce0_var.set(f"{first_case.freq_ce0_ghz:.4f}")

        self._rebuild_rf_legend_panel()
        self._rebuild_prof_freq_list(reset_to_ok=True)
        self._rebuild_rz_freq_list(reset_to_ok=True)
        self.status_bar_lbl.configure(text=f"  |  Loaded {len(self.cases_map)} case(s) from {scan_root.name}")
        self.refresh_all_views()

    def _on_inspect_case_changed(self) -> None:
        self._rebuild_prof_freq_list(reset_to_ok=True)
        self._rebuild_rz_freq_list(reset_to_ok=True)
        self.draw_profile_tab()
        self.draw_rz_tab()

    # =========================================================================
    # Drawing Routines
    # =========================================================================
    def refresh_all_views(self) -> None:
        self.draw_rf_tab()
        self.draw_profile_tab()
        self.draw_rz_tab()
        self.draw_spectra_tab()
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
            self.draw_spectra_tab()
        elif idx == 4:
            self.draw_status_tab()

    def draw_rf_tab(self) -> None:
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
                ax.errorbar(r, f, xerr=[err_lo, err_hi], fmt="o-", color=color, capsize=3.5, elinewidth=1.4, markersize=5.2, zorder=4)
                if self.show_multi_var.get() and np.any(multi):
                    ax.scatter(r[multi], f[multi], s=105, facecolors="none", edgecolors="#e67e22", linewidths=2.0, zorder=6)
            else:
                ax.errorbar(f, r, yerr=[err_lo, err_hi], fmt="o-", color=color, capsize=3.5, elinewidth=1.4, markersize=5.2, zorder=4)
                if self.show_multi_var.get() and np.any(multi):
                    ax.scatter(f[multi], r[multi], s=105, facecolors="none", edgecolors="#e67e22", linewidths=2.0, zorder=6)

        if all_r and all_f:
            ref = selected_entries[0][1]
            r_grid = np.linspace(max(0.5, min(all_r) - 0.6), max(all_r) + 0.6, 300)
            f_lo, f_hi = max(0.0, min(all_f) - 25.0), max(all_f) + 35.0
            for h in harmonics:
                f_id = ideal_resonance_f_ghz(ref, r_grid, h)
                m = (f_id >= f_lo) & (f_id <= f_hi)
                if np.any(m):
                    if x_is_r:
                        ax.plot(r_grid[m], f_id[m], "--", color="#666666", linewidth=1.1, alpha=0.75, zorder=2)
                        ax.text(r_grid[m][0], f_id[m][0], f" {h}fce", fontsize=8.5, color="#555555", va="bottom")
                    else:
                        ax.plot(f_id[m], r_grid[m], "--", color="#666666", linewidth=1.1, alpha=0.75, zorder=2)
                        ax.text(f_id[m][0], r_grid[m][0], f" {h}fce", fontsize=8.5, color="#555555", va="bottom")

            if self.show_axis_line_var.get():
                if x_is_r:
                    ax.axvline(ref.r_axis_m, color="#888888", linestyle=":", linewidth=1.2)
                else:
                    ax.axhline(ref.r_axis_m, color="#888888", linestyle=":", linewidth=1.2)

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

    def draw_profile_tab(self) -> None:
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
                    f"f = {p.freq_ghz:.1f} GHz  |  R_peak = {p.r_peak_m:.4f} m  |  FWHM = {p.fwhm_m*100:.2f} cm  |  "
                    f"T_rad = {p.t_rad_kev:.2f} keV (T_e = {p.t_plasma_kev:.2f})  |  tau = {p.tau:.2f}  |  {reason}"
                )
            )
            if p.ymax > 0:
                ynorm = p.spec_intensity / p.ymax
                ax.plot(p.r_ray_m, ynorm, color=col, linewidth=2.1)
                ax.fill_between(p.r_ray_m, 0, ynorm, color=col, alpha=0.12)
                if show_fwhm:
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
                if p.ymax <= 0:
                    continue
                col = _freq_color_hex(idx, n_total)
                ynorm = p.spec_intensity / p.ymax
                is_ok, _ = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
                ls = "-" if is_ok else "--"
                ax.plot(p.r_ray_m, ynorm, color=col, linewidth=1.6, linestyle=ls, alpha=0.9)
                ax.scatter([p.r_peak_m], [1.0], color=col, s=26, zorder=5)
                if show_fwhm and np.isfinite(p.r_fwhm_lo_m) and np.isfinite(p.r_fwhm_hi_m):
                    ax.hlines(0.5, p.r_fwhm_lo_m, p.r_fwhm_hi_m, colors=col, linestyles="-", linewidth=2.4, alpha=0.85, zorder=4)
            ax.set_title(f"{case.name} — Emission Spatial Profiles Overlay ({len(selected_indices)} frequencies)")

        ax.axhline(0.5, color="#d62728", linestyle="--", linewidth=1.0, alpha=0.8)
        ax.set_ylim(-0.03, 1.10)
        ax.set_xlabel("Major Radius R [m]")
        ax.set_ylabel("Normalized Specific Intensity  (dI/ds) / max")
        self.fig_prof.tight_layout()
        self.canvas_prof.draw_idle()

    def draw_rz_tab(self) -> None:
        self.fig_rz.clear()
        case = self.cases_map.get(self.inspect_case_var.get())
        if not case or not case.points:
            ax = self.fig_rz.add_subplot(111)
            ax.text(0.5, 0.5, "No case loaded.", ha="center", va="center", transform=ax.transAxes)
            self.canvas_rz.draw_idle()
            return

        selected_indices = [i for i, v in enumerate(self.rz_freq_vars) if v.get()]
        n_total = len(case.points)
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        show_fwhm = self.rz_show_fwhm_var.get()
        show_peaks = self.rz_show_peaks_var.get()
        show_vessel = self.rz_show_vessel_var.get()
        try:
            z_margin = max(0.05, float(self.rz_z_margin_var.get()))
        except Exception:
            z_margin = 0.35

        ax_full, ax_zoom = self.fig_rz.subplots(1, 2, gridspec_kw={"width_ratios": [1.05, 2.35]})

        # Equilibrium flux contours in CORRECT (nz, nr) orientation (NO transpose!)
        if case.eqdsk_r_m is not None and case.eqdsk_z_m is not None and case.eqdsk_psi is not None:
            psi_zr = case.eqdsk_psi
            if case.psimag is not None and case.psilim is not None and case.psimag != case.psilim:
                lo, hi = min(case.psimag, case.psilim), max(case.psimag, case.psilim)
                inner_levels = np.linspace(lo, hi, 16)
                span = hi - lo
                outer_levels = np.linspace(lo - 0.5 * span, hi + 0.5 * span, 22)
                ax_full.contour(case.eqdsk_r_m, case.eqdsk_z_m, psi_zr, levels=outer_levels, colors="#dedede", linewidths=0.55, zorder=1)
                ax_full.contour(case.eqdsk_r_m, case.eqdsk_z_m, psi_zr, levels=inner_levels, colors="#999999", linewidths=0.75, zorder=1)
                ax_zoom.contour(case.eqdsk_r_m, case.eqdsk_z_m, psi_zr, levels=np.linspace(lo, hi, 26), colors="#bbbbbb", linewidths=0.8, zorder=1)
            else:
                ax_full.contour(case.eqdsk_r_m, case.eqdsk_z_m, psi_zr, levels=26, colors="#bbbbbb", linewidths=0.7, zorder=1)
                ax_zoom.contour(case.eqdsk_r_m, case.eqdsk_z_m, psi_zr, levels=34, colors="#cccccc", linewidths=0.8, zorder=1)

        # LCFS (green) & Vacuum Vessel / Limiter Wall (black) from g-eqdsk
        if show_vessel:
            if case.r_lcfs_m is not None and case.z_lcfs_m is not None:
                ax_full.plot(case.r_lcfs_m, case.z_lcfs_m, color="#2ca02c", linewidth=1.7, zorder=2)
                ax_zoom.plot(case.r_lcfs_m, case.z_lcfs_m, color="#2ca02c", linewidth=1.7, zorder=2)
            if case.r_wall_m is not None and case.z_wall_m is not None:
                ax_full.plot(case.r_wall_m, case.z_wall_m, color="#111111", linewidth=1.8, zorder=2)
                ax_zoom.plot(case.r_wall_m, case.z_wall_m, color="#111111", linewidth=1.8, zorder=2)

        if not selected_indices:
            self.rz_info_lbl.configure(text="No frequencies selected.")
            ax_zoom.text(0.5, 0.5, "Select frequencies in the right list (try 'Pick 5' or 'All OK').", ha="center", va="center", transform=ax_zoom.transAxes)
            ax_full.scatter([case.r_axis_m], [case.z_axis_m], marker="+", color="#111111", s=90, linewidths=1.6, zorder=7)
            ax_full.set_aspect("equal", adjustable="box")
            self.fig_rz.tight_layout()
            self.canvas_rz.draw_idle()
            return

        r_all_vals: List[float] = []
        z_all_vals: List[float] = []

        for idx in selected_indices:
            p = case.points[idx]
            if len(p.r_ray_m) == 0:
                continue
            col = _freq_color_hex(idx, n_total)
            is_ok, _ = point_filter_status(p, allowed_statuses=allowed, min_tau=min_tau)
            ls = "-" if is_ok else "--"

            ax_full.plot(p.r_ray_m, p.z_ray_m, color=col, linewidth=1.0, linestyle=ls, alpha=0.8, zorder=3)
            ax_zoom.plot(p.r_ray_m, p.z_ray_m, color=col, linewidth=1.3, linestyle=ls, alpha=0.75, zorder=3)

            if show_fwhm and p.ymax > 0:
                mask_hi = p.spec_intensity >= 0.5 * p.ymax
                if np.any(mask_hi):
                    r_seg = np.where(mask_hi, p.r_ray_m, np.nan)
                    z_seg = np.where(mask_hi, p.z_ray_m, np.nan)
                    ax_zoom.plot(r_seg, z_seg, color=col, linewidth=4.5, solid_capstyle="round", alpha=0.95, zorder=5)

            if show_peaks and p.ymax > 0:
                j_pk = int(np.argmax(p.spec_intensity))
                rp, zp = float(p.r_ray_m[j_pk]), float(p.z_ray_m[j_pk])
                ax_zoom.scatter([rp], [zp], color=col, edgecolor="#111111", s=46, linewidths=0.9, zorder=6)
                ax_full.scatter([rp], [zp], color=col, edgecolor="#111111", s=16, linewidths=0.4, zorder=5)
                if len(selected_indices) <= 7:
                    ax_zoom.annotate(
                        f"{p.freq_ghz:.0f}",
                        (rp, zp),
                        textcoords="offset points",
                        xytext=(0, 7),
                        ha="center",
                        fontsize=8.2,
                        color="#222222",
                        bbox=dict(boxstyle="round,pad=0.12", fc="#ffffff", ec="none", alpha=0.75),
                        zorder=7,
                    )

            r_all_vals.extend([float(np.nanmin(p.r_ray_m)), float(np.nanmax(p.r_ray_m))])
            z_all_vals.extend([float(np.nanmin(p.z_ray_m)), float(np.nanmax(p.z_ray_m))])

        if r_all_vals and z_all_vals:
            r_lo = min(r_all_vals) - 0.18
            r_hi = max(r_all_vals) + 0.18
            z_lo = min(z_all_vals) - z_margin
            z_hi = max(z_all_vals) + z_margin
            ax_zoom.set_xlim(r_lo, r_hi)
            ax_zoom.set_ylim(z_lo, z_hi)

            rect = Rectangle(
                (r_lo, z_lo),
                r_hi - r_lo,
                z_hi - z_lo,
                linewidth=1.5,
                edgecolor="#d62728",
                facecolor="none",
                linestyle="--",
                zorder=8,
            )
            ax_full.add_patch(rect)

        ax_full.scatter([case.r_axis_m], [case.z_axis_m], marker="+", color="#111111", s=95, linewidths=1.6, zorder=7)
        ax_zoom.scatter([case.r_axis_m], [case.z_axis_m], marker="+", color="#111111", s=110, linewidths=1.8, zorder=7)

        ax_full.set_aspect("equal", adjustable="box")
        ax_full.set_xlabel("R [m]")
        ax_full.set_ylabel("Z [m]")
        wall_tag = " + Wall/LCFS" if (show_vessel and case.r_lcfs_m is not None) else ""
        ax_full.set_title(f"Full Cross-Section{wall_tag}")

        if self.rz_aspect_var.get() == "equal":
            ax_zoom.set_aspect("equal", adjustable="box")
        else:
            ax_zoom.set_aspect("auto")
        ax_zoom.set_xlabel("Major Radius R [m]")
        ax_zoom.set_ylabel("Vertical Position Z [m]")
        aspect_lbl = "Z-stretched" if self.rz_aspect_var.get() == "stretch" else "1:1 equal"
        ax_zoom.set_title(f"{case.name} — Zoomed Beam & FWHM Emission Zones ({len(selected_indices)} rays, {aspect_lbl})")

        self.rz_info_lbl.configure(text=f"Showing {len(selected_indices)} / {n_total} rays")
        self.fig_rz.tight_layout()
        self.canvas_rz.draw_idle()

    def draw_spectra_tab(self) -> None:
        self.fig_spec.clear()
        cases = self._selected_cases()
        allowed = self._allowed_statuses()
        min_tau = float(self.min_tau_var.get())
        mode = self.spectra_mode_var.get()

        if not cases:
            ax = self.fig_spec.add_subplot(111)
            ax.text(0.5, 0.5, "No cases selected.", ha="center", va="center", transform=ax.transAxes)
            self.canvas_spec.draw_idle()
            return

        if mode == "all":
            axes = self.fig_spec.subplots(3, 1, sharex=True)
            ax_t, ax_tau, ax_fw = axes
        elif mode == "temp":
            ax_t, ax_tau, ax_fw = self.fig_spec.add_subplot(111), None, None
        elif mode == "tau":
            ax_t, ax_tau, ax_fw = None, self.fig_spec.add_subplot(111), None
        else:
            ax_t, ax_tau, ax_fw = None, None, self.fig_spec.add_subplot(111)

        all_names = list(self.cases_map.keys())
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
                ax_tau.plot(f, [max(p.tau, 1e-3) for p in pts], "o-", color=color, markersize=4.5, label=case.name)
            if ax_fw is not None:
                ax_fw.plot(f, [p.fwhm_m * 100.0 for p in pts], "o-", color=color, markersize=4.5, label=case.name)

        if ax_t is not None:
            ax_t.set_ylabel("Temperature [keV]")
            ax_t.set_title("Radiation Temperature T_rad vs Local Electron Temperature T_e")
            ax_t.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0, frameon=True)
            if mode == "temp":
                ax_t.set_xlabel("ECE Frequency f [GHz]")
        if ax_tau is not None:
            ax_tau.axhline(2.0, color="#d62728", linestyle="--", linewidth=1.1, label="tau = 2 ref")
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

        self.fig_spec.tight_layout()
        self.canvas_spec.draw_idle()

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
                    f"{p.fwhm_m*100:.2f}" if np.isfinite(p.fwhm_m) else "-",
                    f"{p.t_rad_kev:.2f}",
                    f"{p.t_plasma_kev:.2f}",
                    f"{p.tau:.2f}",
                    "YES" if p.multimodal else "-",
                ),
            )

        breakdown = ", ".join(f"st={k}: {v}" for k, v in sorted(counts.items()))
        self.status_summary_lbl.configure(text=f"Valid: {n_ok}/{len(case.points)}  |  Breakdown: {breakdown}")

    # =========================================================================
    # Exports & Parallel Live GENRAY Execution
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

            id_str = self.run_id_var.get()
            if id_str != "Unchanged":
                updates.setdefault("dispers", {})["id"] = int(id_str.split()[0])

            iab_str = self.run_iabsorp_var.get()
            if iab_str != "Unchanged":
                updates.setdefault("dispers", {})["iabsorp"] = int(iab_str.split()[0])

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
        target_dir = Path(self.run_out_root_var.get()) / case_name
        base_dat = self.run_base_dat_var.get()
        xgenray_bin = self.run_xgenray_var.get()

        self._stop_event = threading.Event()
        self.run_btn.configure(state=tk.DISABLED)
        self.abort_btn.configure(state=tk.NORMAL)
        self.progress_bar["value"] = 0
        self.run_status_lbl.configure(text=f"Starting {case_name} ({nfreq} freqs, {n_workers} worker(s))...")
        self.log_text.delete("1.0", tk.END)
        self._append_log(
            f"=== Starting GENRAY ===\n"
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
