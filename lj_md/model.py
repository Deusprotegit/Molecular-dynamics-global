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
    if area <= 0:
        raise ValueError("area must be positive")
    return float(len(vel) / area * temperature(vel) + virial / (2 * area))


def integrate_nve(pos, vel, box, steps, dt=0.002, cutoff=2.5, record_every=10):
    if steps < 1 or dt <= 0 or record_every < 1:
        raise ValueError("Invalid integration parameters")
    pos, vel = np.array(pos, float, copy=True), np.array(vel, float, copy=True)
    unwrapped = pos.copy()
    forces, potential, virial = compute_forces(pos, box, cutoff)
    area = float(np.prod(box))
    times, temps, pressures, energies, frames, unwrapped_frames = [], [], [], [], [], []
    for step in range(steps + 1):
        if step % record_every == 0 or step == steps:
            times.append(step * dt)
            temps.append(temperature(vel))
            pressures.append(pressure(vel, virial, area))
            energies.append(kinetic_energy(vel) + potential)
            frames.append(pos.copy())
            unwrapped_frames.append(unwrapped.copy())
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
    frames, unwrapped_frames = [], []

    for step in range(steps + 1):
        if step % record_every == 0 or step == steps:
            times.append(step * dt)
            temps.append(temperature(vel))
            pressures.append(pressure(vel, virial, area))
            energies.append(kinetic_energy(vel) + potential)
            frames.append(pos.copy())
            unwrapped_frames.append(unwrapped.copy())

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
