"""Run five reproducible experiments and save figures, CSVs and a report."""
import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lj_md import (
    MDConfig, equilibrate_langevin, hexatic_order, integrate_nve, lagged_msd,
    mixing, radial_distribution_function, relaxation,
)


def save_csv(directory, name, headers, rows):
    with (directory / (name + ".csv")).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(headers.split(","))
        writer.writerows(rows)


def save_plot(directory, name, figure):
    figure.savefig(directory / (name + ".png"), dpi=160, bbox_inches="tight")
    plt.close(figure)


def sample(rho, temp, seed, burn, steps):
    config = MDConfig(6, 6, rho, temp, dt=0.004, seed=seed)
    run = equilibrate_langevin(config, burn + steps, record_every=10)
    first = burn // 10
    return config, {
        key: values[first:] for key, values in run.items()
        if key in {"positions", "velocities", "pressure", "temperature", "total_energy"}
    } | {"box": run["box"]}


def phase(directory, burn, steps):
    states = [(0.12, 1.5, "Разреженный"), (0.65, 0.9, "Плотный"),
              (0.85, 0.2, "Холодный плотный")]
    figure, axes = plt.subplots(2, 3, figsize=(11, 6), layout="constrained")
    metrics = []
    for index, (rho, temp, label) in enumerate(states):
        _, run = sample(rho, temp, 100 + index, burn, steps)
        frames = run["positions"][::5]
        box = run["box"]
        order = np.mean([hexatic_order(frame, box) for frame in frames], axis=0)
        rdf = [radial_distribution_function(frame, box, rho, 48) for frame in frames]
        r, g = rdf[0][0], np.mean([pair[1] for pair in rdf], axis=0)
        save_csv(directory, f"rdf_{index+1}", "r,g", zip(r, g))
        metrics.append((rho, temp, *order))
        axes[0, index].scatter(*frames[-1].T, s=12)
        axes[0, index].set(xlim=(0, box[0]), ylim=(0, box[1]), aspect="equal",
                           title=f"{label}\nρ={rho}, T={temp}", xlabel="x", ylabel="y")
        axes[1, index].plot(r, g)
        axes[1, index].set(xlabel="r", ylabel="g(r)")
    save_plot(directory, "01_phase", figure)
    save_csv(directory, "phase", "rho,T,psi6_local,psi6_global", metrics)
    densities = (0.12, 0.30, 0.50, 0.68, 0.85)
    temperatures = (0.2, 0.5, 0.9, 1.5)
    grid_rows = []
    order_map = np.empty((len(temperatures), len(densities)))
    for ti, temp in enumerate(temperatures):
        for ri, rho in enumerate(densities):
            _, run = sample(rho, temp, 1000 + ti*len(densities) + ri, burn, steps)
            local, global_ = np.mean([
                hexatic_order(frame, run["box"]) for frame in run["positions"][::5]
            ], axis=0)
            order_map[ti, ri] = global_
            grid_rows.append((rho, temp, local, global_))
    fig, ax = plt.subplots(layout="constrained")
    mesh = ax.pcolormesh(densities, temperatures, order_map, shading="nearest",
                         vmin=0, vmax=1, cmap="viridis")
    ax.set(xlabel="Плотность ρ", ylabel="Температура T")
    ax.set_xticks(densities)
    ax.set_yticks(temperatures)
    fig.colorbar(mesh, ax=ax, label="Глобальный шестикратный порядок")
    save_plot(directory, "01_phase_grid", fig)
    save_csv(directory, "phase_grid", "rho,T,psi6_local,psi6_global", grid_rows)
    return metrics


def equation_of_state(directory, burn, steps, reps):
    rows = []
    figure, ax = plt.subplots(layout="constrained")
    for ti, temp in enumerate((0.7, 1.5)):
        series = []
        for ri, rho in enumerate((0.12, 0.28, 0.46, 0.65, 0.82)):
            means = [
                sample(rho, temp, 200 + 50*ti + 5*ri + rep, burn, steps)[1]["pressure"].mean()
                for rep in range(reps)
            ]
            row = (temp, rho, np.mean(means), np.std(means, ddof=1)/np.sqrt(reps), rho*temp)
            series.append(row)
        rows.extend(series)
        _, rho, p, se, ideal = np.array(series).T
        artist = ax.errorbar(rho, p, yerr=se, marker="o", label=f"T={temp}")
        ax.plot(rho, ideal, "--", color=artist[0].get_color(), alpha=0.55)
    ax.set(xlabel="Плотность ρ", ylabel="Давление P")
    ax.legend(title="Пунктир: ρT")
    save_plot(directory, "02_eos", figure)
    save_csv(directory, "eos", "T,rho,P,SE,P_ideal", rows)
    return rows


def diffusion(directory, burn, steps, reps):
    rows = []
    figure, (ax, summary) = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ri, rho in enumerate((0.25, 0.60)):
        series = []
        for ti, temp in enumerate((0.7, 1.0, 1.5)):
            coefficients, trajectories, drifts, temperatures = [], [], [], []
            for rep in range(reps):
                config, run = sample(rho, temp, 400 + 50*ri + 5*ti + rep, burn, steps//4)
                nve = integrate_nve(run["positions"][-1], run["velocities"][-1], run["box"],
                                    steps*2, config.dt, config.cutoff, 20)
                msd = lagged_msd(nve["unwrapped_positions"], max_lag=len(nve["time"])//3)
                time = nve["time"][:len(msd)]
                fit = slice(len(time)//2, None)
                coefficients.append(np.polyfit(time[fit], msd[fit], 1)[0]/4)
                trajectories.append(msd)
                energy = nve["total_energy"]
                drifts.append(np.ptp(energy)/config.n_particles)
                temperatures.append(np.mean(nve["temperature"]))
            avg = np.mean(trajectories, axis=0)
            save_csv(directory, f"msd_{ri+1}_{ti+1}", "time,msd", zip(time, avg))
            row = (rho, temp, np.mean(temperatures), np.mean(coefficients),
                   np.std(coefficients, ddof=1)/np.sqrt(reps), max(drifts))
            rows.append(row)
            series.append(row)
            ax.plot(time, avg, label=f"ρ={rho}, T={temp}")
        _, temp, _, coefficient, se, _ = np.array(series).T
        summary.errorbar(temp, coefficient, yerr=se, marker="o", label=f"ρ={rho}")
    ax.set(xlabel="Время запаздывания", ylabel="MSD")
    ax.axvspan(time[len(time)//2], time[-1], color="0.5", alpha=0.12)
    summary.set(xlabel="Температура подготовки", ylabel="D")
    ax.legend(fontsize=8)
    summary.legend()
    save_plot(directory, "03_diffusion", figure)
    save_csv(directory, "diffusion", "rho,T_target,T_NVE,D,SE,max_energy_span_per_particle", rows)
    return rows


def statistics(directory, burn, steps, reps):
    figure, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    rho, target = 0.46, 1.2
    runs = [sample(rho, target, 600 + rep, burn, 2*steps)[1] for rep in range(reps)]
    v = np.concatenate([run["velocities"] for run in runs])
    energy = np.array([run["total_energy"] for run in runs])
    temp = np.array([run["temperature"] for run in runs])
    n = v.shape[1]
    sigma2 = target * (1 - 1/n)
    speed = np.linalg.norm(v, axis=-1).ravel()
    vx = v[..., 0].ravel()
    metrics = (temp.mean(), np.mean(temp.var(axis=1)), energy.mean(),
               np.mean(energy.var(axis=1))/target**2/n, vx.var(), sigma2)
    for index, (ax, values, label) in enumerate(zip(
        axes[0], (speed, vx), ("Модуль скорости", "Компонента vₓ"),
    )):
        observed, edges, _ = ax.hist(values, bins=40, density=True, alpha=0.6)
        grid = np.linspace(edges[0], edges[-1], 300)
        theory = np.exp(-grid**2/(2*sigma2))
        theory *= grid/sigma2 if index == 0 else 1/np.sqrt(2*np.pi*sigma2)
        ax.plot(grid, theory, label="Теория")
        ax.set(xlabel=label, ylabel="Плотность вероятности")
        ax.legend()
        save_csv(directory, f"velocity_hist_{index}", "left,right,pdf",
                 zip(edges[:-1], edges[1:], observed))
    time = np.arange(temp.shape[1])*0.04
    for ax, values, label in zip(axes[1], (temp, energy/n), ("T", "E/N")):
        ax.plot(time, values[0], lw=0.8)
        ax.set(xlabel="Время", ylabel=label)
    save_plot(directory, "04_statistics", figure)
    save_csv(directory, "statistics", "T_mean,T_var,E_mean,Cv_per_particle,vx_var,theory_vx_var",
             [metrics])
    save_csv(directory, "fluctuations", "replicate,time,T,E",
             ((i+1, t, te, en) for i in range(reps)
              for t, te, en in zip(time, temp[i], energy[i])))
    return metrics


def nonequilibrium(directory, burn, steps, reps, animate):
    config = MDConfig(6, 6, 0.35, 0.5, dt=0.004)
    target = 1.5
    temperatures, energies, indices = [], [], []
    for index in range(reps):
        config = replace(config, seed=800+index)
        heating = relaxation(config, target, steps, burn, gamma=1.0)
        colours = mixing(config, steps, burn)
        temperatures.append(heating["temperature"])
        energies.append(heating["total_energy"]/config.n_particles)
        indices.append(colours["mixing_index"])
    time = heating["time"]
    temp, energy, mix = (np.mean(samples, axis=0)
                         for samples in (temperatures, energies, indices))
    threshold = target - (target-temp[0])/np.e
    above = np.flatnonzero(temp >= threshold)
    crossing = float(time[above[0]]) if len(above) else None
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, values, label in zip(axes, (temp, energy, mix), ("T", "E/N", "Индекс смешивания")):
        ax.plot(time, values)
        ax.set(xlabel="Время", ylabel=label)
    axes[0].axhline(target, ls="--", color="0.5")
    axes[0].axhline(threshold, ls=":", color="0.5")
    axes[-1].set_ylim(0, 1.05)
    save_plot(directory, "05_nonequilibrium", figure)
    figure, axes = plt.subplots(1, 3, figsize=(9, 3), layout="constrained")
    for ax, frame in zip(axes, (0, len(time)//4, len(time)-1)):
        ax.scatter(*colours["positions"][frame].T, c=colours["labels"], cmap="coolwarm", s=18)
        ax.set(xlim=(0, colours["box"][0]), ylim=(0, colours["box"][1]), aspect="equal",
               title=f"t = {time[frame]:.2f}", xlabel="x", ylabel="y")
    save_plot(directory, "06_mixing_snapshots", figure)
    save_csv(directory, "nonequilibrium", "time,T,E_per_particle,mixing_index",
             zip(time, temp, energy, mix))
    if animate:
        from animations.mixing import save_mixing
        save_mixing(colours, directory / "mixing.gif")
    tail = len(time)//4
    return temp[0], np.mean(temp[-tail:]), crossing, mix[0], np.mean(mix[-tail:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--quick", action="store_true", help="Short pipeline smoke check")
    parser.add_argument("--animate", action="store_true", help="Include a mixing GIF")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    burn, steps, reps = (100, 200, 2) if args.quick else (2500, 4000, 4)
    results = []
    for experiment in (phase, equation_of_state, diffusion, statistics):
        print(experiment.__name__, flush=True)
        parameters = (burn, steps) if experiment is phase else (burn, steps, reps)
        results.append(experiment(args.out, *parameters))
    print("nonequilibrium", flush=True)
    results.append(nonequilibrium(args.out, burn, steps, reps, args.animate))
    from scripts.report import write_report
    write_report(args.out, burn, steps, reps, *results)
    print(f"Results saved in {args.out}", flush=True)


if __name__ == "__main__":
    main()


