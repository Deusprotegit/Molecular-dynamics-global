import numpy as np
import pytest

from lj_md import (
    MDConfig, compute_forces, hexatic_order, initialize_lattice, integrate_langevin,
    integrate_nve, lagged_msd, mixing, mixing_index, relaxation,
)


@pytest.mark.parametrize("distance", [0.98, 1.23, 2.2, 2.51])
def test_force_is_negative_potential_gradient(distance):
    pos = np.array([[distance, 0.0], [0.0, 0.0]])
    box = np.array([10.0, 10.0])
    h = 1e-6
    offset = np.array([[h, 0.0], [0.0, 0.0]])
    force, _, _ = compute_forces(pos, box)
    gradient = (compute_forces(pos+offset, box)[1]-compute_forces(pos-offset, box)[1])/(2*h)
    assert force[0, 0] == pytest.approx(-gradient, abs=1e-6)


def test_periodic_pair_and_cutoff():
    box = np.array([8.0, 8.0])
    near = np.array([[1.1, 0.0], [0.0, 0.0]])
    across = near + np.array([[0.0, 0.0], [8.0, 0.0]])
    assert np.allclose(compute_forces(near, box)[0], compute_forces(across, box)[0])
    force, energy, virial = compute_forces(np.array([[2.5, 0.0], [0.0, 0.0]]), box)
    assert not force.any()
    assert energy == virial == 0


def test_overlaps_are_rejected():
    with pytest.raises(ValueError, match="Overlapping"):
        compute_forces(np.zeros((2, 2)), np.array([8.0, 8.0]))


def test_nve_conservation():
    pos, vel, box = initialize_lattice(6, 6, 0.5, 0.9, seed=10)
    run = integrate_nve(pos, vel, box, 1500, dt=0.002)
    assert np.ptp(run["total_energy"])/len(pos) < 0.002
    assert np.allclose(run["velocities"].sum(axis=1), 0, atol=1e-10)
    assert np.allclose(run["unwrapped_positions"] % box, run["positions"], atol=1e-10)


@pytest.mark.parametrize("langevin", [False, True])
def test_velocity_snapshots(langevin):
    pos, vel, box = initialize_lattice(4, 4, 0.35, 0.5, 1)
    if langevin:
        run = integrate_langevin(pos, vel, box, 11, 0.5, record_every=5, seed=2)
    else:
        run = integrate_nve(pos, vel, box, 11, record_every=5)
    assert run["velocities"].shape == (4, 16, 2)
    assert np.array_equal(run["velocities"][0], vel)
    assert np.array_equal(run["velocities"][-1], run["final_velocities"])


def test_time_origin_msd_for_constant_velocity():
    trajectory = np.zeros((10, 4, 2))
    trajectory[:, :, 0] = 2 * np.arange(10)[:, None]
    assert np.array_equal(lagged_msd(trajectory, 4), 4*np.arange(5)**2)


def test_triangular_lattice_has_sixfold_order():
    pos, _, box = initialize_lattice(6, 6, 0.8, 0)
    assert hexatic_order(pos, box) == pytest.approx((1, 1))


def test_equal_group_fractions_and_segregation():
    pos = np.array([[1., 1.], [2., 2.], [4., 1.], [5., 2.]])
    box = np.array([6., 6.])
    assert mixing_index(pos, box, [1, 1, 0, 0]) == 0
    assert mixing_index(pos, box, [1, 0, 1, 0]) == 1
    with pytest.raises(ValueError):
        mixing_index(pos, box, [1]*4)


def test_mixing_labels_follow_original_particles():
    config = MDConfig(6, 6, 0.35, 0.5, seed=8)
    run = mixing(config, steps=50, equilibration_steps=30)
    assert run["mixing_index"][0] == 0
    assert np.array_equal(run["labels"], run["positions"][0, :, 0] < run["box"][0]/2)
    assert np.all((0 <= run["mixing_index"]) & (run["mixing_index"] <= 1))


def test_relaxation_reproducibility_and_heating():
    config = MDConfig(6, 6, 0.35, 0.2, dt=0.004, seed=8)
    first = relaxation(config, 2.0, 1200, 800)
    second = relaxation(config, 2.0, 1200, 800)
    assert np.array_equal(first["temperature"], second["temperature"])
    assert np.mean(first["temperature"][-20:]) > first["temperature"][0] + 0.8
