#!/usr/bin/env python3
"""
Interactive Demo GUI -- GA-Based PID Auto-Tuning
================================================
Course : Applied Computational Intelligence in Automation Engineering Applications
Student: Han He, CUHK

Features
--------
* "Run GA Optimization" button (GA runs in a worker thread, convergence curve
  updates live while the population evolves).
* Set-point slider and load-disturbance slider: both re-simulate and refresh
  the step-response plot in real time.
* Convergence and step-response plots embedded with matplotlib.

Run the graphical interface
---------------------------
    python demo_gui.py

Head-less / CI smoke test (no display, no tkinter needed)
---------------------------------------------------------
    python demo_gui.py --smoke-test

If tkinter is missing on Linux:
    sudo apt-get install python3-tk
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading

# ---------------------------------------------------------------------------
# Backend selection must happen BEFORE importing the tuning module / pyplot.
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_JSON = os.path.join(BASE_DIR, "results", "ga_results.json")
FIG_DIR = os.path.join(BASE_DIR, "figures")


def _configure_backend(smoke: bool) -> bool:
    """Pick TkAgg for an interactive desktop, Agg for head-less execution.

    Returns True when a GUI can realistically be shown.
    """
    if smoke:
        os.environ["MPLBACKEND"] = "Agg"
        return False

    try:
        import tkinter  # noqa: F401  (probe only)
    except Exception:
        os.environ["MPLBACKEND"] = "Agg"
        return False

    if sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        os.environ["MPLBACKEND"] = "Agg"
        return False

    os.environ["MPLBACKEND"] = "TkAgg"
    return True


_ARGS = argparse.ArgumentParser(description="Interactive GA-PID tuning demo")
_ARGS.add_argument("--smoke-test", action="store_true",
                   help="run a head-less smoke test and save a demo image")
_ARGS.add_argument("--quick", action="store_true",
                   help="use a shorter GA run inside the GUI")
CLI = _ARGS.parse_args()

GUI_POSSIBLE = _configure_backend(CLI.smoke_test)

# The tuning module honours MPLBACKEND, so it will not force Agg when TkAgg is
# requested for the desktop demo.
from ga_pid_tuning import (  # noqa: E402
    BASELINE_GAINS, GAConfig, run_ga, simulate_step, compute_metrics,
    COLOR_BASE, COLOR_GA, COLOR_ACCENT, COLOR_DARK,
)

import numpy as np  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

SETPOINT_DEFAULT = 1.0
DIST_DEFAULT = 0.0
DIST_TIME = 3.0
T_END = 10.0


# ---------------------------------------------------------------------------
# Shared data helpers
# ---------------------------------------------------------------------------
def load_saved_results():
    """Load gains/history from a previous ga_pid_tuning.py run (if present)."""
    if not os.path.exists(RESULT_JSON):
        return None
    try:
        with open(RESULT_JSON, "r", encoding="utf-8") as f:
            data = json.load(f)
        gains = tuple(float(v) for v in data["ga"]["gains"])
        return gains, data.get("history")
    except Exception:
        return None


def simulate_pair(gains_ga, setpoint, disturbance):
    t, y_base, _ = simulate_step(BASELINE_GAINS, setpoint=setpoint,
                                 disturbance=disturbance)
    _, y_ga, _ = simulate_step(gains_ga, setpoint=setpoint,
                               disturbance=disturbance)
    m_base = {k: float(v[0]) for k, v in compute_metrics(t, y_base, setpoint).items()}
    m_ga = {k: float(v[0]) for k, v in compute_metrics(t, y_ga, setpoint).items()}
    return t, y_base[0], y_ga[0], m_base, m_ga


# ---------------------------------------------------------------------------
# Tkinter application
# ---------------------------------------------------------------------------
class DemoApp:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk

        self.tk = tk
        self.ttk = ttk
        self.root = root
        self.root.title("GA-PID Auto-Tuning  |  Interactive Demo")
        self.root.geometry("1280x780")
        self.root.minsize(1080, 700)
        self.root.configure(bg=COLOR_DARK)

        self.quick = CLI.quick
        self.running = False
        self.queue = queue.Queue()
        self.live_gen, self.live_best, self.live_mean = [], [], []

        saved = load_saved_results()
        if saved:
            self.ga_gains, self.history = saved
        else:
            self.ga_gains, self.history = tuple(BASELINE_GAINS), None

        self._build_style()
        self._build_layout()
        self._init_plots()
        self.refresh(initial=True)

    # ---------------- styling / layout ----------------
    def _build_style(self):
        tk, ttk = self.tk, self.ttk
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Accent.TButton", font=("Segoe UI", 12, "bold"),
                        foreground="white", background=COLOR_GA,
                        borderwidth=0, padding=12)
        style.map("Accent.TButton",
                  background=[("active", "#0c7f74"), ("disabled", "#5f7d7a")])
        style.configure("Panel.TFrame", background=COLOR_DARK)
        style.configure("Panel.TLabel", background=COLOR_DARK, foreground="#E8EEF5")
        style.configure("Title.TLabel", background=COLOR_DARK,
                        foreground="white", font=("Segoe UI", 17, "bold"))
        style.configure("Sub.TLabel", background=COLOR_DARK,
                        foreground="#9DB0C6", font=("Segoe UI", 9))
        style.configure("Metric.TLabel", background="#243650", foreground="#E8EEF5",
                        font=("Consolas", 10), padding=(10, 6))

    def _build_layout(self):
        tk, ttk = self.tk, self.ttk
        outer = ttk.Frame(self.root, style="Panel.TFrame")
        outer.pack(fill="both", expand=True)

        # -------- sidebar --------
        side = ttk.Frame(outer, style="Panel.TFrame", width=300)
        side.pack(side="left", fill="y", padx=(18, 8), pady=16)
        side.pack_propagate(False)

        ttk.Label(side, text="GA-PID TUNING", style="Title.TLabel").pack(anchor="w")
        ttk.Label(side, text="Applied Computational Intelligence\nin Automation Engineering",
                  style="Sub.TLabel", justify="left").pack(anchor="w", pady=(2, 14))

        self.btn = ttk.Button(side, text="▶  Run GA Optimization",
                              style="Accent.TButton", command=self.start_ga)
        self.btn.pack(fill="x", pady=(0, 6))

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(side, textvariable=self.status_var,
                  style="Sub.TLabel", wraplength=280).pack(anchor="w", pady=(0, 14))

        ttk.Separator(side, orient="horizontal").pack(fill="x", pady=6)

        # Set-point slider
        self.sp_var = tk.DoubleVar(value=SETPOINT_DEFAULT)
        self._slider_block(side, "SET-POINT  r(t)", self.sp_var, 0.4, 2.0, 0.05,
                           self._fmt_setpoint)
        # Disturbance slider
        self.dist_var = tk.DoubleVar(value=DIST_DEFAULT)
        self._slider_block(side, "LOAD DISTURBANCE  d(t)", self.dist_var, -0.6, 0.6, 0.05,
                           self._fmt_dist)

        ttk.Label(side, text="Both sliders update the closed-loop\nresponse in real time.",
                  style="Sub.TLabel").pack(anchor="w", pady=(0, 12))

        # Metrics card
        ttk.Label(side, text="GA CONTROLLER", style="Sub.TLabel").pack(anchor="w")
        self.metric_var = tk.StringVar(value="Kp = --\nKi = --\nKd = --")
        ttk.Label(side, textvariable=self.metric_var, style="Metric.TLabel",
                  justify="left").pack(fill="x", pady=(2, 8))

        ttk.Label(side, text="PERFORMANCE", style="Sub.TLabel").pack(anchor="w")
        self.perf_var = tk.StringVar(value="ITAE = --\nOvershoot = --\nSettling = --")
        ttk.Label(side, textvariable=self.perf_var, style="Metric.TLabel",
                  justify="left").pack(fill="x", pady=(2, 8))

        ttk.Label(side, text="GA: population 36 · 35 generations\nITAE + overshoot penalty fitness",
                  style="Sub.TLabel", justify="left").pack(side="bottom", anchor="w")

        # -------- plots --------
        plot_frame = tk.Frame(outer, bg="#F7F9FA")
        plot_frame.pack(side="right", fill="both", expand=True, padx=(8, 16), pady=16)
        self.fig = plt.Figure(figsize=(9.4, 7.2), dpi=100, facecolor="#F7F9FA")
        self.ax_conv = self.fig.add_subplot(2, 1, 1)
        self.ax_step = self.fig.add_subplot(2, 1, 2)
        self.fig.subplots_adjust(left=0.09, right=0.97, top=0.94, bottom=0.08, hspace=0.42)

        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _slider_block(self, parent, title, var, lo, hi, step, formatter):
        tk, ttk = self.tk, self.ttk
        ttk.Label(parent, text=title, style="Sub.TLabel").pack(anchor="w")
        value_lbl = tk.Label(parent, text=formatter(var.get()), bg=COLOR_DARK,
                             fg=COLOR_GA, font=("Consolas", 12, "bold"))
        value_lbl.pack(anchor="w")

        def on_move(_=None):
            value_lbl.config(text=formatter(var.get()))
            self.refresh()

        scale = tk.Scale(parent, variable=var, from_=lo, to=hi, resolution=step,
                         orient="horizontal", showvalue=False, command=on_move,
                         bg=COLOR_DARK, fg="white", troughcolor="#3A4F6B",
                         highlightthickness=0, bd=0, sliderrelief="flat",
                         activebackground=COLOR_GA, length=250)
        scale.pack(fill="x", pady=(0, 12))

    @staticmethod
    def _fmt_setpoint(v):
        return f"r = {v:0.2f}"

    @staticmethod
    def _fmt_dist(v):
        return f"d = {v:+.2f} at t = {DIST_TIME:.0f} s"

    # ---------------- plotting ----------------
    def _style_axes(self):
        for ax in (self.ax_conv, self.ax_step):
            ax.set_facecolor("white")
            ax.grid(True, ls="--", alpha=0.25)
            for spine in ax.spines.values():
                spine.set_color("#D5DEE8")

    def _init_plots(self):
        self._style_axes()

        # Convergence panel
        self.ax_conv.set_title("GA Convergence", fontsize=12, fontweight="bold",
                               color=COLOR_DARK, loc="left")
        self.ax_conv.set_xlabel("Generation", fontsize=9)
        self.ax_conv.set_ylabel("Fitness J", fontsize=9)
        self.ax_conv.set_yscale("log")
        self.line_best, = self.ax_conv.plot([], [], color=COLOR_GA, lw=2.2, label="Best")
        self.line_mean, = self.ax_conv.plot([], [], color=COLOR_ACCENT, lw=1.3,
                                            ls="--", label="Mean")
        self.ax_conv.legend(frameon=False, fontsize=8, loc="upper right")

        # Step-response panel
        self.ax_step.set_title("Closed-Loop Step Response", fontsize=12,
                               fontweight="bold", color=COLOR_DARK, loc="left")
        self.ax_step.set_xlabel("Time [s]", fontsize=9)
        self.ax_step.set_ylabel("Output y(t)", fontsize=9)
        self.ref_line = self.ax_step.axhline(SETPOINT_DEFAULT, color=COLOR_ACCENT,
                                             ls=":", lw=1.2, label="Set-point")
        self.base_line, = self.ax_step.plot([], [], color=COLOR_BASE, lw=1.8,
                                            label="Conventional PID")
        self.ga_line, = self.ax_step.plot([], [], color=COLOR_GA, lw=2.3,
                                          label="GA-tuned PID")
        self.dist_line = self.ax_step.axvline(DIST_TIME, color="#B0BEC5", ls="--",
                                              lw=1.0, visible=False)
        self.ax_step.legend(frameon=False, fontsize=8, loc="lower right")
        self.ax_step.set_xlim(0, T_END)

        # Restore a previous convergence history, if available
        if self.history:
            self._set_history(self.history)

    def _set_history(self, history):
        best = history.get("best", [])
        mean = history.get("mean", [])
        gens = np.arange(1, len(best) + 1)
        self.line_best.set_data(gens, best)
        self.line_mean.set_data(gens, mean)
        self.ax_conv.set_xlim(1, max(10, len(best)))
        finite = [x for x in best if x < 1e8]
        if finite:
            self.ax_conv.set_ylim(min(finite) * 0.7, max(finite + mean) * 1.4)
        self.canvas.draw_idle()

    def refresh(self, initial=False):
        if not hasattr(self, "ref_line"):
            return  # sliders may fire during construction, before plots exist
        setpoint = float(self.sp_var.get())
        dist = float(self.dist_var.get())
        t, yb, yg, mb, mg = simulate_pair(self.ga_gains, setpoint, dist)

        self.ref_line.set_ydata([setpoint, setpoint])
        self.base_line.set_data(t, yb)
        self.ga_line.set_data(t, yg)
        self.ax_step.set_ylim(0, max(1.1 * setpoint, 1.0) * 1.35)
        self.dist_line.set_xdata([DIST_TIME, DIST_TIME])
        self.dist_line.set_visible(abs(dist) > 1e-9)
        self.canvas.draw_idle()

        g = self.ga_gains
        self.metric_var.set(f"Kp = {g[0]:6.2f}\nKi = {g[1]:6.2f}\nKd = {g[2]:6.2f}")
        self.perf_var.set(
            f"ITAE = {mg['itae']:7.4f}\n"
            f"Overshoot = {mg['overshoot']:5.2f} %\n"
            f"Settling = {mg['settling_time']:5.2f} s\n"
            f"Rise = {mg['rise_time']:5.2f} s"
        )
        if not self.running and not initial:
            self.status_var.set(f"Updated at r = {setpoint:.2f}, d = {dist:+.2f}")

    # ---------------- GA execution (worker thread) ----------------
    def start_ga(self):
        if self.running:
            return
        self.running = True
        self.btn.state(["disabled"])
        self.status_var.set("Optimising ... convergence updates live.")
        self.live_gen, self.live_best, self.live_mean = [], [], []
        self.line_best.set_data([], [])
        self.line_mean.set_data([], [])
        self.ax_conv.set_xlim(1, 20)
        self.canvas.draw_idle()

        cfg = GAConfig(pop_size=36, generations=25 if self.quick else 35,
                       seed=42, verbose=False)

        def worker():
            try:
                gains, history, _ = run_ga(cfg, callback=self._ga_callback)
                self.queue.put(("done", gains, history))
            except Exception as exc:  # pragma: no cover - defensive
                self.queue.put(("error", repr(exc)))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(80, self._poll_queue)

    def _ga_callback(self, gen, best, mean, gains):
        self.queue.put(("point", gen + 1, best, mean))

    def _poll_queue(self):
        try:
            while True:
                msg = self.queue.get_nowait()
                kind = msg[0]
                if kind == "point":
                    _, gen, best, mean = msg
                    self.live_gen.append(gen)
                    self.live_best.append(best)
                    self.live_mean.append(mean)
                    self.line_best.set_data(self.live_gen, self.live_best)
                    self.line_mean.set_data(self.live_gen, self.live_mean)
                    self.ax_conv.set_xlim(1, max(10, gen))
                    finite = [v for v in self.live_best if v < 1e8]
                    if finite:
                        lo = max(min(finite) * 0.7, 1e-4)
                        hi = max(max(finite + self.live_mean) * 1.4, lo * 10)
                        self.ax_conv.set_ylim(lo, hi)
                    self.canvas.draw_idle()
                    self.status_var.set(f"Generation {gen}  |  best J = {best:.4f}")
                elif kind == "done":
                    _, gains, history = msg
                    self.ga_gains = tuple(float(v) for v in gains)
                    self.history = history
                    self.running = False
                    self.btn.state(["!disabled"])
                    self.status_var.set(
                        f"Done. Kp={self.ga_gains[0]:.2f}, "
                        f"Ki={self.ga_gains[1]:.2f}, Kd={self.ga_gains[2]:.2f}")
                    self.refresh()
                    self._set_history(history)
                    return
                elif kind == "error":
                    self.running = False
                    self.btn.state(["!disabled"])
                    self.status_var.set("GA failed: " + msg[1])
                    return
        except queue.Empty:
            pass
        if self.running:
            self.root.after(80, self._poll_queue)


def run_gui():
    import tkinter as tk
    root = tk.Tk()
    DemoApp(root)
    root.mainloop()


# ---------------------------------------------------------------------------
# Head-less smoke test
# ---------------------------------------------------------------------------
def run_smoke_test():
    os.makedirs(FIG_DIR, exist_ok=True)
    print("[demo_gui] Headless smoke test (matplotlib Agg backend)")
    print(f"[demo_gui] tkinter / display available: {GUI_POSSIBLE}")

    # Exercise the same GA path used by the GUI, with a small budget.
    cfg = GAConfig(pop_size=18, generations=12, seed=7, verbose=False)
    gains, history, _ = run_ga(cfg)
    t, yb, yg, mb, mg = simulate_pair(gains, setpoint=1.2, disturbance=0.25)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7.2), layout="constrained",
                                   gridspec_kw={"height_ratios": [1.0, 1.4]})
    gens = np.arange(1, len(history["best"]) + 1)
    ax1.plot(gens, history["best"], color=COLOR_GA, lw=2.2, label="Best fitness")
    ax1.plot(gens, history["mean"], color=COLOR_ACCENT, lw=1.3, ls="--",
             label="Population mean")
    ax1.set_yscale("log")
    ax1.set_title("GA Convergence (smoke test)")
    ax1.set_xlabel("Generation")
    ax1.set_ylabel("Fitness")
    ax1.legend(frameon=False)

    ax2.axhline(1.2, color=COLOR_ACCENT, ls=":", lw=1.2, label="Set-point")
    ax2.plot(t, yb, color=COLOR_BASE, lw=1.8, label="Conventional PID")
    ax2.plot(t, yg, color=COLOR_GA, lw=2.2, label="GA-tuned PID")
    ax2.axvline(DIST_TIME, color="#B0BEC5", ls="--", lw=1.0)
    ax2.set_title("Step response with set-point 1.2 and load disturbance +0.25")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("Output y(t)")
    ax2.legend(frameon=False, loc="lower right")

    out = os.path.join(FIG_DIR, "demo_smoke_test.png")
    fig.savefig(out, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"[demo_gui] GA gains: Kp={gains[0]:.3f}, Ki={gains[1]:.3f}, Kd={gains[2]:.3f}")
    print(f"[demo_gui] GA ITAE={mg['itae']:.4f}  overshoot={mg['overshoot']:.2f}%  "
          f"settling={mg['settling_time']:.2f}s")
    print(f"[demo_gui] Baseline ITAE={mb['itae']:.4f}  overshoot={mb['overshoot']:.2f}%  "
          f"settling={mb['settling_time']:.2f}s")
    print(f"[demo_gui] Smoke-test plot saved to {out}")
    print("[demo_gui] SMOKE TEST PASSED -- import, GA, simulation and plotting all work.")
    if not GUI_POSSIBLE:
        print("\n[demo_gui] No tkinter/display in this environment, so the window cannot open here.")
        print("[demo_gui] On a normal desktop run:  python demo_gui.py")
        print("[demo_gui] On Linux without tkinter:  sudo apt-get install python3-tk")


def main():
    if CLI.smoke_test or not GUI_POSSIBLE:
        run_smoke_test()
    else:
        run_gui()


if __name__ == "__main__":
    main()
