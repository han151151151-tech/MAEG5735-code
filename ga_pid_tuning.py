#!/usr/bin/env python3
"""
GA-Based PID Auto-Tuning  --  core module
==========================================
Provides the plant model, PID simulation, performance metrics and a
real-coded genetic algorithm used by the interactive demo (demo_gui.py).

Plant (second-order, slightly under-damped):
    G(s) = K * wn^2 / (s^2 + 2*zeta*wn*s + wn^2)

This module deliberately does NOT import matplotlib, so it can never
force a specific backend -- the caller (demo_gui.py) stays in control.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Plant model / simulation constants
# ---------------------------------------------------------------------------
K_PLANT = 1.5        # steady-state gain
WN = 1.5             # natural frequency [rad/s]
ZETA = 0.7           # damping ratio

T_END = 10.0         # simulation horizon [s]
DT = 0.01            # integration step [s]
DIST_TIME = 3.0      # load disturbance applied at t = 3 s

# Conventional (hand-tuned / Ziegler-Nichols style) baseline controller.
# Deliberately aggressive: visible overshoot, longer settling.
BASELINE_GAINS = (2.6, 1.4, 0.35)

# GA search bounds:  Kp, Ki, Kd
BOUNDS = ((0.2, 8.0), (0.05, 4.0), (0.0, 2.5))

# Fitness shaping: J = ITAE + penalty * max(0, overshoot% - tol)
OVER_PEN = 8.0
OVER_TOL = 1.0

# Shared color palette (kept in one place for consistency with the GUI)
COLOR_BASE = "#4A6FA5"    # conventional PID
COLOR_GA = "#0E9F8A"      # GA-tuned PID
COLOR_ACCENT = "#E8A33D"  # set-point / accents
COLOR_DARK = "#1B2A41"    # panel background


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class GAConfig:
    pop_size: int = 36
    generations: int = 35
    seed: int | None = None
    verbose: bool = True
    crossover_rate: float = 0.85
    mutation_rate: float = 0.25
    mutation_scale: float = 0.12
    tournament_size: int = 3
    elite_count: int = 2
    _report: dict = field(default_factory=dict, repr=False)


# ---------------------------------------------------------------------------
# Closed-loop simulation
# ---------------------------------------------------------------------------
def simulate_step(gains, setpoint: float = 1.0, disturbance: float = 0.0,
                  t_end: float = T_END):
    """Simulate the closed-loop step response of the plant under PID control.

    Parameters
    ----------
    gains : array_like, shape (3,) or (N, 3)
        PID gains. Multiple rows are simulated in one vectorised batch
        (used by the GA for fast fitness evaluation).
    setpoint : float
        Reference value r(t).
    disturbance : float
        Load disturbance step d(t) added to the plant input at t = DIST_TIME.

    Returns
    -------
    t : np.ndarray, shape (n,)
    y : np.ndarray, shape (1, n) or (N, n)   -- output y(t)
    u : np.ndarray, shape (1, n) or (N, n)   -- control signal u(t)
    """
    gains = np.asarray(gains, dtype=float)
    single = gains.ndim == 1
    gains = gains.reshape(-1, 3)
    n_pop = gains.shape[0]

    t = np.arange(0.0, t_end + DT / 2, DT)
    n = t.size

    y = np.zeros((n_pop, n))
    dy = np.zeros((n_pop, n))
    u = np.zeros((n_pop, n))
    integral = np.zeros(n_pop)

    kp, ki, kd = gains[:, 0], gains[:, 1], gains[:, 2]

    for i in range(n - 1):
        e = setpoint - y[:, i]
        integral = integral + e * DT                     # forward Euler
        u[:, i] = kp * e + ki * integral - kd * dy[:, i]  # derivative on output

        d = disturbance if t[i] >= DIST_TIME else 0.0
        # plant ODE:  y'' = wn^2 * (K*(u+d) - y) - 2*zeta*wn*y'
        ydd = WN ** 2 * (K_PLANT * (u[:, i] + d) - y[:, i]) - 2 * ZETA * WN * dy[:, i]
        dy[:, i + 1] = dy[:, i] + ydd * DT
        y[:, i + 1] = y[:, i] + dy[:, i + 1] * DT

    u[:, -1] = u[:, -2]

    if single:
        return t, y[:1], u[:1]
    return t, y, u


# ---------------------------------------------------------------------------
# Performance metrics
# ---------------------------------------------------------------------------
def compute_metrics(t, y, setpoint: float):
    """Return a dict of metric arrays (one entry per response row):
    itae, overshoot [%], settling_time [s] (2% band), rise_time [s] (10-90%).
    """
    t = np.asarray(t, dtype=float)
    y = np.atleast_2d(np.asarray(y, dtype=float))

    itae, overshoot, settling, rise = [], [], [], []
    dt = t[1] - t[0] if t.size > 1 else 0.0

    for row in y:
        err = setpoint - row
        itae.append(float(np.trapezoid(np.abs(err) * t, t)))

        if setpoint > 0:
            ov = (row.max() - setpoint) / setpoint * 100.0
        else:
            ov = 0.0
        overshoot.append(max(0.0, float(ov)))

        band = 0.02 * abs(setpoint)
        outside = np.where(np.abs(err) > band)[0]
        settling.append(float(t[outside[-1]] + dt) if outside.size else 0.0)

        if setpoint > 0:
            i10 = np.where(row >= 0.10 * setpoint)[0]
            i90 = np.where(row >= 0.90 * setpoint)[0]
            if i10.size and i90.size:
                rise.append(float(t[i90[0]] - t[i10[0]]))
            else:
                rise.append(float(t_end_guess(t)))
        else:
            rise.append(0.0)

    return {
        "itae": np.array(itae),
        "overshoot": np.array(overshoot),
        "settling_time": np.array(settling),
        "rise_time": np.array(rise),
    }


def t_end_guess(t):
    return float(t[-1])


# ---------------------------------------------------------------------------
# Fitness
# ---------------------------------------------------------------------------
def fitness(gains_batch, setpoint: float = 1.0, disturbance: float = 0.0):
    """J = ITAE + penalty * max(0, overshoot% - tol). Lower is better."""
    t, y, _ = simulate_step(gains_batch, setpoint, disturbance)
    m = compute_metrics(t, y, setpoint)
    return m["itae"] + OVER_PEN * np.maximum(0.0, m["overshoot"] - OVER_TOL)


# ---------------------------------------------------------------------------
# Real-coded genetic algorithm
# ---------------------------------------------------------------------------
def _tournament(rng: np.random.Generator, fitness_vals: np.ndarray):
    k = min(3, fitness_vals.size)
    idx = rng.integers(0, fitness_vals.size, size=k)
    return idx[np.argmin(fitness_vals[idx])]


def run_ga(cfg: GAConfig, callback=None,
           setpoint: float = 1.0, disturbance: float = 0.0):
    """Evolve PID gains for the closed-loop plant.

    Returns (gains, history, report) where gains is a 3-tuple
    (Kp, Ki, Kd), history = {"best": [...], "mean": [...]} and
    report holds extra diagnostic values.
    """
    rng = np.random.default_rng(cfg.seed)
    lo = np.array([b[0] for b in BOUNDS], dtype=float)
    hi = np.array([b[1] for b in BOUNDS], dtype=float)
    span = hi - lo

    # --- initialise: half random, half scattered around the baseline ---
    pop = rng.uniform(lo, hi, size=(cfg.pop_size, 3))
    half = max(1, cfg.pop_size // 2)
    pop[:half] = np.clip(
        np.array(BASELINE_GAINS, dtype=float) * rng.uniform(0.5, 1.5, size=(half, 3)),
        lo, hi)

    history = {"best": [], "mean": []}
    best_gains = None
    best_fitness = float("inf")

    for gen in range(cfg.generations):
        fit = fitness(pop, setpoint, disturbance)
        order = np.argsort(fit)

        if fit[order[0]] < best_fitness:
            best_fitness = float(fit[order[0]])
            best_gains = pop[order[0]].copy()

        history["best"].append(best_fitness)
        history["mean"].append(float(fit.mean()))

        if cfg.verbose:
            print(f"[GA] gen {gen + 1:2d}/{cfg.generations}  "
                  f"best J = {best_fitness:8.4f}   mean J = {fit.mean():8.4f}")

        if callback is not None:
            callback(gen, best_fitness, float(fit.mean()), best_gains.copy())

        # --- elitism ---
        elite = pop[order[:cfg.elite_count]].copy()

        # --- selection / crossover / mutation ---
        children = []
        while len(children) < cfg.pop_size - cfg.elite_count:
            p1 = pop[_tournament(rng, fit)]
            p2 = pop[_tournament(rng, fit)]

            if rng.random() < cfg.crossover_rate:
                a = rng.uniform(-0.3, 1.3, size=3)          # BLX-0.3
                c1 = a * p1 + (1.0 - a) * p2
                c2 = a * p2 + (1.0 - a) * p1
            else:
                c1, c2 = p1.copy(), p2.copy()

            for child in (c1, c2):
                mask = rng.random(3) < cfg.mutation_rate
                child = child + mask * rng.normal(0.0, cfg.mutation_scale * span)
                children.append(np.clip(child, lo, hi))
                if len(children) >= cfg.pop_size - cfg.elite_count:
                    break

        pop = np.vstack([elite] + children)

    gains = tuple(float(v) for v in best_gains)
    report = {"best_fitness": best_fitness, "history": history}
    cfg._report = report
    return gains, history, report


# ---------------------------------------------------------------------------
# Command-line entry point (head-less)
# ---------------------------------------------------------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser(description="GA-based PID auto-tuning")
    parser.add_argument("--pop-size", type=int, default=36)
    parser.add_argument("--generations", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--setpoint", type=float, default=1.0)
    parser.add_argument("--disturbance", type=float, default=0.0)
    args = parser.parse_args()

    cfg = GAConfig(pop_size=args.pop_size, generations=args.generations,
                   seed=args.seed, verbose=True)
    gains, history, _ = run_ga(cfg, setpoint=args.setpoint,
                               disturbance=args.disturbance)

    t, y_base, _ = simulate_step(BASELINE_GAINS, args.setpoint, args.disturbance)
    _, y_ga, _ = simulate_step(gains, args.setpoint, args.disturbance)
    m_b = compute_metrics(t, y_base, args.setpoint)
    m_g = compute_metrics(t, y_ga, args.setpoint)

    print("\nResults")
    print("-------")
    print(f"Baseline gains: Kp={BASELINE_GAINS[0]:.3f} Ki={BASELINE_GAINS[1]:.3f} "
          f"Kd={BASELINE_GAINS[2]:.3f}  -> ITAE={m_b['itae'][0]:.4f}  "
          f"overshoot={m_b['overshoot'][0]:.2f}%  settling={m_b['settling_time'][0]:.2f}s")
    print(f"GA gains      : Kp={gains[0]:.3f} Ki={gains[1]:.3f} Kd={gains[2]:.3f}  "
          f"-> ITAE={m_g['itae'][0]:.4f}  "
          f"overshoot={m_g['overshoot'][0]:.2f}%  settling={m_g['settling_time'][0]:.2f}s")
    print(f"Best fitness J = {history['best'][-1]:.4f}")


if __name__ == "__main__":
    main()
