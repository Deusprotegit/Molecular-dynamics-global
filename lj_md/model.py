"""2D Lennard-Jones molecular dynamics in reduced LJ units."""
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class MDConfig:
    nx: int = 10
    ny: int = 12
    density: float = 0.5
    temperature: float = 1.0
    dt: float = 0.002
    cutoff: float = 2.5
    seed: Optional[int] = 12345

    @property
    def n_particles(self):
        return self.nx * self.ny


def initialize_lattice(nx, ny, density, temperature, seed=None):
    if nx < 2 or ny < 2 or density <= 0 or temperature < 0:
        raise ValueError("Invalid lattice or thermodynamic parameters")
    n = nx * ny
    area = n / density
    lx = np.sqrt(area * nx / (ny * np.sqrt(3) / 2))
    ly = area / lx
    box = np.array([lx, ly])
    dx, dy = lx / nx, ly / ny
    pos = np.array([[(i + 0.5 * (j % 2)) * dx % lx, (j + 0.5) * dy % ly]
                    for j in range(ny) for i in range(nx)], dtype=float)
    rng = np.random.default_rng(seed)
    vel = rng.normal(0, np.sqrt(temperature), (n, 2))
    vel -= vel.mean(axis=0)
    dof = 2 * n - 2
    if temperature > 0:
        vel *= np.sqrt(dof * temperature / np.sum(vel**2))
    return pos, vel, box


def compute_forces(pos, box, cutoff=2.5):
    """Return forces, force-shifted potential energy, and sum(i<j) r_ij.F_ij."""
    if cutoff <= 0:
        raise ValueError("cutoff must be positive")
    if cutoff > 0.5 * float(np.min(box)):
        raise ValueError("cutoff must not exceed half the shortest box side")
    n = len(pos)
    dr = pos[:, None, :] - pos[None, :, :]
    dr -= box * np.rint(dr / box)
    r2 = np.sum(dr**2, axis=-1)
    i, j = np.triu_indices(n, 1)
    mask = (r2[i, j] < cutoff**2) & (r2[i, j] > 0)
    i, j = i[mask], j[mask]
    if len(i) == 0:
        return np.zeros_like(pos), 0.0, 0.0
    rij = dr[i, j]
    r = np.sqrt(r2[i, j])
    inv = 1 / r
    inv6, inv12 = inv**6, inv**12
    rc_inv = 1 / cutoff
    uc = 4 * (rc_inv**12 - rc_inv**6)
    fc = 24 * (2 * rc_inv**12 - rc_inv**6) / cutoff
    f = 24 * (2 * inv12 - inv6) * inv - fc
    pair_force = (f * inv)[:, None] * rij
    forces = np.zeros_like(pos)
    np.add.at(forces, i, pair_force)
    np.add.at(forces, j, -pair_force)
    u = 4 * (inv12 - inv6) - uc + (r - cutoff) * fc
    return forces, float(u.sum()), float(np.sum(f * r))


def kinetic_energy(vel):
    return float(0.5 * np.sum(vel**2))


def temperature(vel):
    n = len(vel)
    dof = 2 * n - 2
    if dof <= 0:
        raise ValueError("Not enough degrees of freedom")
    v = vel - vel.mean(axis=0)
    return float(np.sum(v**2) / dof)


def pressure(vel, virial, area):
    """Instantaneous 2D pressure: (K + W/2)/A.

    The center-of-mass velocity is removed consistently with temperature(),
    so K is computed from peculiar velocities rather than N*T. This retains
    the finite-size correction associated with the removed two COM degrees
    of freedom.
    """
    if area <= 0:
        raise ValueError("area must be positive")
    peculiar = np.asarray(vel, dtype=float) - np.mean(vel, axis=0)
    kinetic_term = 0.5 * np.sum(peculiar**2) / area
    return float(kinetic_term + virial / (2.0 * area))


def integrate_nve(pos, vel, box, steps, dt=0.002, cutoff=2.5, record_every=10):
    if steps < 1 or dt <= 0 or record_every < 1:
        raise ValueError("Invalid integration parameters")
    pos, vel = np.array(pos, float, copy=True), np.array(vel, float, copy=True)
    unwrapped = pos.copy()
    forces, potential, virial = compute_forces(pos, box, cutoff)
    area = float(np.prod(box))
    times, temps, pressures, energies, frames, unwrapped_frames, velocity_frames = [], [], [], [], [], [], []
    for step in range(steps + 1):
        if step % record_every == 0 or step == steps:
            times.append(step * dt)
            temps.append(temperature(vel))
            pressures.append(pressure(vel, virial, area))
            energies.append(kinetic_energy(vel) + potential)
            frames.append(pos.copy())
            unwrapped_frames.append(unwrapped.copy())
            velocity_frames.append(vel.copy())
        if step == steps:
            break
        vel += 0.5 * forces * dt
        dr = vel * dt
        unwrapped += dr
        pos = (pos + dr) % box
        forces, potential, virial = compute_forces(pos, box, cutoff)
        vel += 0.5 * forces * dt
    return {
        "time": np.asarray(times), "temperature": np.asarray(temps),
        "pressure": np.asarray(pressures), "total_energy": np.asarray(energies),
        "positions": np.asarray(frames),
        "unwrapped_positions": np.asarray(unwrapped_frames),
        "velocities": np.asarray(velocity_frames),
        "final_positions": pos, "final_velocities": vel, "box": np.asarray(box)
    }


def mean_squared_displacement(unwrapped_trajectory):
    traj = np.asarray(unwrapped_trajectory, float)
    if traj.ndim != 3 or traj.shape[2] != 2:
        raise ValueError("Expected (frames, particles, 2) trajectory")
    delta = traj - traj[0]
    return np.mean(np.sum(delta**2, axis=2), axis=1)


def diffusion_coefficient(time, msd, fit_fraction=0.5):
    time, msd = np.asarray(time, float), np.asarray(msd, float)
    if time.ndim != 1 or msd.shape != time.shape or len(time) < 4:
        raise ValueError("time and msd must be 1D arrays of length >= 4")
    if not 0 < fit_fraction < 1:
        raise ValueError("fit_fraction must be between 0 and 1")
    start = max(1, min(len(time) - 2, int(len(time) * (1 - fit_fraction))))
    slope, _ = np.polyfit(time[start:], msd[start:], 1)
    return float(max(0.0, slope / 4.0))


def radial_distribution_function(pos, box, density, bins=80):
    """Single-frame 2D RDF from unique particle pairs."""
    if density <= 0 or bins < 2:
        raise ValueError("density must be positive and bins >= 2")
    n = len(pos)
    dr = pos[:, None, :] - pos[None, :, :]
    dr -= box * np.rint(dr / box)
    distances = np.sqrt(np.sum(dr**2, axis=-1))[np.triu_indices(n, 1)]
    edges = np.linspace(0, 0.5 * np.min(box), bins + 1)
    hist, _ = np.histogram(distances, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    shell_area = 2 * np.pi * centers * (edges[1] - edges[0])
    return centers, 2 * hist / (n * density * shell_area)


def simulate_nve(config, steps=5000, record_every=10):
    pos, vel, box = initialize_lattice(
        config.nx, config.ny, config.density, config.temperature, config.seed
    )
    return integrate_nve(pos, vel, box, steps, config.dt, config.cutoff, record_every)


def integrate_langevin(
    positions,
    velocities,
    box,
    steps,
    temperature_target,
    gamma=1.0,
    dt=0.002,
    cutoff=2.5,
    record_every=10,
    seed=None,
):
    """Integrate Langevin dynamics with the BAOAB splitting scheme.

    Reduced units are assumed (mass = k_B = 1). The O step applies the
    exact Ornstein-Uhlenbeck velocity update. The random increments are
    projected to zero center-of-mass momentum, matching temperature()'s
    use of 2N-2 degrees of freedom.
    """
    if steps < 1 or temperature_target < 0 or gamma < 0:
        raise ValueError("Invalid steps, target temperature, or gamma")
    if dt <= 0 or record_every < 1:
        raise ValueError("dt and record_every must be positive")

    pos = np.array(positions, dtype=float, copy=True)
    vel = np.array(velocities, dtype=float, copy=True)
    box = np.asarray(box, dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 2 or vel.shape != pos.shape:
        raise ValueError("positions and velocities must have shape (N, 2)")
    if box.shape != (2,) or np.any(box <= 0):
        raise ValueError("box must contain two positive side lengths")

    rng = np.random.default_rng(seed)
    unwrapped = pos.copy()
    forces, potential, virial = compute_forces(pos, box, cutoff)
    area = float(np.prod(box))
    c = np.exp(-gamma * dt)
    noise_scale = np.sqrt((1.0 - c * c) * temperature_target)

    times, temps, pressures, energies = [], [], [], []
    frames, unwrapped_frames, velocity_frames = [], [], []

    for step in range(steps + 1):
        if step % record_every == 0 or step == steps:
            times.append(step * dt)
            temps.append(temperature(vel))
            pressures.append(pressure(vel, virial, area))
            energies.append(kinetic_energy(vel) + potential)
            frames.append(pos.copy())
            unwrapped_frames.append(unwrapped.copy())
            velocity_frames.append(vel.copy())

        if step == steps:
            break

        # B: half kick from conservative forces.
        vel += 0.5 * dt * forces

        # A: half drift.
        half_drift = 0.5 * dt * vel
        pos = (pos + half_drift) % box
        unwrapped += half_drift

        # O: exact Langevin thermostat step.
        random_kick = rng.normal(size=vel.shape)
        random_kick -= random_kick.mean(axis=0)
        vel = c * vel + noise_scale * random_kick

        # A: second half drift.
        half_drift = 0.5 * dt * vel
        pos = (pos + half_drift) % box
        unwrapped += half_drift

        # B: second half kick using forces at the new positions.
        forces, potential, virial = compute_forces(pos, box, cutoff)
        vel += 0.5 * dt * forces

    return {
        "time": np.asarray(times),
        "temperature": np.asarray(temps),
        "pressure": np.asarray(pressures),
        "total_energy": np.asarray(energies),
        "positions": np.asarray(frames),
        "unwrapped_positions": np.asarray(unwrapped_frames),
        "velocities": np.asarray(velocity_frames),
        "final_positions": pos,
        "final_velocities": vel,
        "box": box.copy(),
    }


def equilibrate_langevin(
    config,
    steps=10000,
    gamma=1.0,
    record_every=100,
    thermostat_seed=None,
):
    """Initialize a lattice and equilibrate it with a Langevin thermostat."""
    pos, vel, box = initialize_lattice(
        config.nx, config.ny, config.density, config.temperature, config.seed
    )
    return integrate_langevin(
        pos,
        vel,
        box,
        steps=steps,
        temperature_target=config.temperature,
        gamma=gamma,
        dt=config.dt,
        cutoff=config.cutoff,
        record_every=record_every,
        seed=config.seed if thermostat_seed is None else thermostat_seed,
    )


def radial_distribution_function_average(trajectory, box, density, bins=80):
    """Average the 2D radial distribution function over saved frames."""
    trajectory = np.asarray(trajectory, dtype=float)
    if trajectory.ndim != 3 or trajectory.shape[2] != 2 or len(trajectory) < 1:
        raise ValueError("trajectory must have shape (frames, particles, 2)")
    if density <= 0 or bins < 2:
        raise ValueError("density must be positive and bins >= 2")

    n = trajectory.shape[1]
    r_max = 0.5 * float(np.min(box))
    edges = np.linspace(0.0, r_max, bins + 1)
    dr_bin = edges[1] - edges[0]
    centers = 0.5 * (edges[:-1] + edges[1:])
    shell_area = 2.0 * np.pi * centers * dr_bin
    accumulated = np.zeros(bins, dtype=float)

    upper = np.triu_indices(n, k=1)
    for frame in trajectory:
        delta = frame[:, None, :] - frame[None, :, :]
        delta -= box * np.rint(delta / box)
        distances = np.sqrt(np.sum(delta**2, axis=-1))[upper]
        hist, _ = np.histogram(distances, bins=edges)
        accumulated += hist

    # Expected number of unordered pairs in a shell for an ideal gas:
    # frames * N * rho * shell_area / 2.
    g_r = 2.0 * accumulated / (len(trajectory) * n * density * shell_area)
    return centers, g_r


def hexatic_order_parameter(positions, box, neighbor_cutoff=1.5):
    """Return per-particle and global 2D sixfold bond-orientational order.

    psi6(i) = average_j exp(6 i theta_ij) over neighbors within cutoff.
    The global value is the mean absolute local order, useful for tracking
    local sixfold structure; it is not by itself a universal phase label.
    """
    positions = np.asarray(positions, dtype=float)
    box = np.asarray(box, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions must have shape (N, 2)")
    if neighbor_cutoff <= 0 or neighbor_cutoff > 0.5 * np.min(box):
        raise ValueError("neighbor_cutoff must be positive and <= half box side")

    delta = positions[:, None, :] - positions[None, :, :]
    delta -= box * np.rint(delta / box)
    distances = np.sqrt(np.sum(delta**2, axis=-1))
    angles = np.arctan2(delta[:, :, 1], delta[:, :, 0])
    n = len(positions)
    local = np.zeros(n, dtype=complex)

    for i in range(n):
        neighbors = (distances[i] > 0.0) & (distances[i] < neighbor_cutoff)
        count = int(np.count_nonzero(neighbors))
        if count:
            local[i] = np.mean(np.exp(6j * angles[i, neighbors]))

    return local, float(np.mean(np.abs(local)))


def phase_point_observables(result, density, bins=80, neighbor_cutoff=1.5):
    """Summarize one simulated state point without forcing a phase label."""
    positions = result["positions"]
    box = result["box"]
    times = result["time"]
    msd = mean_squared_displacement(result["unwrapped_positions"])
    d_est = diffusion_coefficient(times, msd) if len(times) >= 4 else float("nan")
    g_r, rdf = radial_distribution_function_average(
        positions, box, density=density, bins=bins
    )
    psi_local, psi6 = hexatic_order_parameter(
        positions[-1], box, neighbor_cutoff=neighbor_cutoff
    )
    return {
        "mean_temperature": float(np.mean(result["temperature"])),
        "mean_pressure": float(np.mean(result["pressure"])),
        "diffusion_coefficient": d_est,
        "hexatic_order": psi6,
        "rdf_r": g_r,
        "rdf_g": rdf,
        "msd": msd,
        "time": times,
        "local_psi6": psi_local,
    }


def scan_phase_points(
    temperatures,
    densities,
    nx=8,
    ny=8,
    equilibration_steps=5000,
    production_steps=10000,
    dt=0.002,
    gamma=1.0,
    cutoff=2.5,
    record_every=20,
    seed=12345,
):
    """Run a reproducible T-rho grid and return observables for each state.

    The routine records physical indicators (P, D, g(r), |psi6|) rather than
    assigning gas/liquid/solid labels using arbitrary universal thresholds.
    """
    from dataclasses import replace

    points = []
    for ti, target_t in enumerate(temperatures):
        for ri, rho in enumerate(densities):
            cfg = MDConfig(
                nx=nx, ny=ny, density=float(rho),
                temperature=float(target_t), dt=dt, cutoff=cutoff,
                seed=int(seed + ti * 100003 + ri * 1009),
            )
            pos, vel, box = initialize_lattice(
                cfg.nx, cfg.ny, cfg.density, cfg.temperature, cfg.seed
            )
            eq = integrate_langevin(
                pos, vel, box, steps=equilibration_steps,
                temperature_target=cfg.temperature, gamma=gamma,
                dt=cfg.dt, cutoff=cfg.cutoff, record_every=equilibration_steps,
                seed=cfg.seed + 1,
            )
            production = integrate_nve(
                eq["final_positions"], eq["final_velocities"], box,
                steps=production_steps, dt=cfg.dt, cutoff=cfg.cutoff,
                record_every=record_every,
            )
            observables = phase_point_observables(
                production, density=cfg.density, bins=80,
                neighbor_cutoff=min(1.5, 0.49 * float(np.min(box))),
            )
            observables.update({
                "target_temperature": cfg.temperature,
                "density": cfg.density,
                "box": box.copy(),
            })
            points.append(observables)
    return points


def equation_of_state(
    temperatures,
    densities,
    nx=8,
    ny=8,
    equilibration_steps=5000,
    production_steps=15000,
    dt=0.001,
    gamma=1.0,
    cutoff=2.5,
    record_every=10,
    seed=24680,
):
    """Measure the 2D Lennard-Jones equation of state on a T-rho grid.

    Each state point is equilibrated with BAOAB Langevin dynamics and sampled
    in the canonical ensemble. Returns mean pressure, standard error,
    compressibility factor Z=P/(rho*T), and the ideal-gas reference P_id=rho*T.
    For T=0, Z is returned as NaN because its definition divides by T.
    """
    temperatures = np.asarray(temperatures, dtype=float)
    densities = np.asarray(densities, dtype=float)
    if temperatures.ndim != 1 or densities.ndim != 1:
        raise ValueError("temperatures and densities must be one-dimensional")
    if len(temperatures) == 0 or len(densities) == 0:
        raise ValueError("temperature and density grids must not be empty")
    if np.any(temperatures < 0) or np.any(densities <= 0):
        raise ValueError("temperatures must be >= 0 and densities > 0")
    if production_steps < 1 or equilibration_steps < 0:
        raise ValueError("invalid number of simulation steps")

    shape = (len(temperatures), len(densities))
    mean_p = np.empty(shape)
    stderr_p = np.empty(shape)
    mean_t = np.empty(shape)
    z_factor = np.full(shape, np.nan)
    ideal_p = np.empty(shape)

    for it, target_t in enumerate(temperatures):
        for ir, rho in enumerate(densities):
            point_seed = int(seed + it * 100003 + ir * 1009)
            pos, vel, box = initialize_lattice(
                nx, ny, float(rho), float(target_t), seed=point_seed
            )
            if equilibration_steps:
                eq = integrate_langevin(
                    pos, vel, box, steps=equilibration_steps,
                    temperature_target=float(target_t), gamma=gamma,
                    dt=dt, cutoff=cutoff,
                    record_every=equilibration_steps,
                    seed=point_seed + 1,
                )
                pos, vel = eq["final_positions"], eq["final_velocities"]

            sample = integrate_langevin(
                pos, vel, box, steps=production_steps,
                temperature_target=float(target_t), gamma=gamma,
                dt=dt, cutoff=cutoff, record_every=record_every,
                seed=point_seed + 2,
            )
            p_values = sample["pressure"]
            t_values = sample["temperature"]
            mean_p[it, ir] = np.mean(p_values)
            stderr_p[it, ir] = (
                np.std(p_values, ddof=1) / np.sqrt(len(p_values))
                if len(p_values) > 1 else np.nan
            )
            mean_t[it, ir] = np.mean(t_values)
            ideal_p[it, ir] = float(rho * target_t)
            if target_t > 0:
                z_factor[it, ir] = mean_p[it, ir] / (rho * target_t)

    return {
        "temperatures": temperatures,
        "densities": densities,
        "mean_temperature": mean_t,
        "mean_pressure": mean_p,
        "pressure_stderr": stderr_p,
        "ideal_pressure": ideal_p,
        "compressibility_factor": z_factor,
    }


def diffusion_study(
    temperatures,
    densities,
    nx=8,
    ny=8,
    equilibration_steps=5000,
    production_steps=20000,
    dt=0.002,
    gamma=1.0,
    cutoff=2.5,
    record_every=10,
    replicas=3,
    fit_fraction=0.5,
    seed=13579,
):
    """Estimate 2D self-diffusion on a temperature-density grid.

    Each replica is equilibrated with Langevin BAOAB dynamics, then a
    production trajectory is recorded. The Einstein relation in 2D is
    D = (1/4) d(MSD)/dt. Independent replicas provide a simple estimate
    of the between-run standard error; this is not a substitute for
    finite-size and sampling-convergence checks.
    """
    temperatures = np.asarray(temperatures, dtype=float)
    densities = np.asarray(densities, dtype=float)
    if temperatures.ndim != 1 or densities.ndim != 1:
        raise ValueError("temperatures and densities must be one-dimensional")
    if len(temperatures) == 0 or len(densities) == 0:
        raise ValueError("temperature and density grids must not be empty")
    if np.any(temperatures < 0) or np.any(densities <= 0):
        raise ValueError("temperatures must be >= 0 and densities > 0")
    if production_steps < 3 or equilibration_steps < 0 or replicas < 1:
        raise ValueError("invalid step count or replicas")
    if record_every < 1 or dt <= 0:
        raise ValueError("record_every and dt must be positive")
    if not 0 < fit_fraction < 1:
        raise ValueError("fit_fraction must be between 0 and 1")

    shape = (len(temperatures), len(densities))
    mean_d = np.full(shape, np.nan)
    stderr_d = np.full(shape, np.nan)
    mean_t = np.full(shape, np.nan)
    all_points = []

    for it, target_t in enumerate(temperatures):
        for ir, rho in enumerate(densities):
            replica_msd = []
            replica_d = []
            replica_times = []
            replica_temps = []
            box = None

            for rep in range(replicas):
                point_seed = int(seed + it * 100003 + ir * 1009 + rep * 97)
                pos, vel, box = initialize_lattice(
                    nx, ny, float(rho), float(target_t), seed=point_seed
                )
                if equilibration_steps:
                    eq = integrate_langevin(
                        pos, vel, box, steps=equilibration_steps,
                        temperature_target=float(target_t), gamma=gamma,
                        dt=dt, cutoff=cutoff,
                        record_every=equilibration_steps,
                        seed=point_seed + 1,
                    )
                    pos, vel = eq["final_positions"], eq["final_velocities"]

                production = integrate_langevin(
                    pos, vel, box, steps=production_steps,
                    temperature_target=float(target_t), gamma=gamma,
                    dt=dt, cutoff=cutoff, record_every=record_every,
                    seed=point_seed + 2,
                )
                times = production["time"]
                msd = mean_squared_displacement(production["unwrapped_positions"])
                d_value = diffusion_coefficient(times, msd, fit_fraction=fit_fraction)
                replica_times.append(times)
                replica_msd.append(msd)
                replica_d.append(d_value)
                replica_temps.append(float(np.mean(production["temperature"])))

            d_values = np.asarray(replica_d, dtype=float)
            mean_d[it, ir] = float(np.mean(d_values))
            stderr_d[it, ir] = (
                float(np.std(d_values, ddof=1) / np.sqrt(replicas))
                if replicas > 1 else np.nan
            )
            mean_t[it, ir] = float(np.mean(replica_temps))
            # All replicas use identical recording settings and therefore
            # share the same time grid.
            mean_msd = np.mean(np.asarray(replica_msd), axis=0)
            all_points.append({
                "target_temperature": float(target_t),
                "density": float(rho),
                "mean_temperature": mean_t[it, ir],
                "diffusion_coefficient": mean_d[it, ir],
                "diffusion_stderr": stderr_d[it, ir],
                "replica_diffusion": d_values,
                "time": replica_times[0],
                "msd": mean_msd,
                "replica_msd": np.asarray(replica_msd),
                "box": box.copy(),
            })

    return {
        "temperatures": temperatures,
        "densities": densities,
        "mean_temperature": mean_t,
        "diffusion_coefficient": mean_d,
        "diffusion_stderr": stderr_d,
        "points": all_points,
    }


def velocity_distribution(velocities, bins=60, temperature_value=None):
    """Return sampled 2D speed/component PDFs and Maxwell-Boltzmann references."""
    velocities = np.asarray(velocities, dtype=float)
    if velocities.ndim not in (2, 3) or velocities.shape[-1] != 2:
        raise ValueError("velocities must have shape (N, 2) or (frames, N, 2)")
    if bins < 2:
        raise ValueError("bins must be >= 2")
    samples = velocities.reshape(-1, 2)
    speeds = np.linalg.norm(samples, axis=1)
    if temperature_value is None:
        centered = samples - samples.mean(axis=0)
        dof = max(1, 2 * len(samples) - 2)
        temperature_value = float(np.sum(centered**2) / dof)
    if temperature_value <= 0:
        raise ValueError("temperature_value must be positive")
    edges = np.linspace(0.0, max(float(np.max(speeds)), 4.0*np.sqrt(temperature_value)), bins+1)
    hist, edges = np.histogram(speeds, bins=edges, density=True)
    centers = 0.5*(edges[:-1]+edges[1:])
    maxwell = (centers/temperature_value)*np.exp(-centers**2/(2*temperature_value))
    comp_edges = np.linspace(float(np.min(samples)), float(np.max(samples)), bins+1)
    comp_hist, comp_edges = np.histogram(samples.ravel(), bins=comp_edges, density=True)
    comp_centers = 0.5*(comp_edges[:-1]+comp_edges[1:])
    gaussian = np.exp(-comp_centers**2/(2*temperature_value))/np.sqrt(2*np.pi*temperature_value)
    return {"speed":centers,"speed_pdf":hist,"maxwell_pdf":maxwell,
            "component":comp_centers,"component_pdf":comp_hist,
            "gaussian_pdf":gaussian,"temperature":float(temperature_value)}


def thermodynamic_fluctuations(result, boltzmann=1.0):
    """Analyze canonical energy and kinetic-temperature fluctuations.

    Cv = Var(E)/(k_B*T^2). Saved frames are correlated, so uncertainty
    estimates require a separate autocorrelation/block analysis.
    """
    if boltzmann <= 0:
        raise ValueError("boltzmann must be positive")
    energy=np.asarray(result["total_energy"],dtype=float)
    temp=np.asarray(result["temperature"],dtype=float)
    if energy.ndim!=1 or temp.shape!=energy.shape or len(energy)<2:
        raise ValueError("result must contain matching 1D energy and temperature arrays")
    if not np.all(np.isfinite(energy)) or not np.all(np.isfinite(temp)):
        raise ValueError("trajectory observables must be finite")
    mean_t=float(np.mean(temp))
    if mean_t<=0:
        raise ValueError("mean temperature must be positive")
    var_t=float(np.var(temp,ddof=1)); var_e=float(np.var(energy,ddof=1))
    n=int(result["velocities"].shape[1]) if "velocities" in result else None
    dof=2*n-2 if n is not None else None
    expected=2*mean_t**2/dof if dof and dof>0 else float("nan")
    return {"mean_temperature":mean_t,"temperature_variance":var_t,
            "expected_kinetic_temperature_variance":expected,
            "mean_total_energy":float(np.mean(energy)),"total_energy_variance":var_e,
            "heat_capacity_fluctuation":var_e/(boltzmann*mean_t**2),"samples":len(energy)}
