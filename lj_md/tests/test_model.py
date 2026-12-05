import numpy as np
from lj_md.model import (
    MDConfig, initialize_lattice, compute_forces, temperature, pressure,
    integrate_nve, integrate_langevin, mean_squared_displacement, diffusion_coefficient,
)


def test_initialization_and_temperature():
    p, v, box = initialize_lattice(5, 6, 0.5, 1.2, seed=7)
    assert p.shape == (30, 2) and v.shape == (30, 2) and box.shape == (2,)
    assert np.allclose(v.mean(axis=0), 0, atol=1e-12)
    assert np.isclose(temperature(v), 1.2)


def test_newtons_third_law():
    p, _, box = initialize_lattice(4, 4, 0.3, 1, seed=3)
    f, u, w = compute_forces(p, box)
    assert np.allclose(f.sum(axis=0), 0, atol=1e-10)
    assert np.isfinite(u) and np.isfinite(w)


def test_pressure_virial_factor():
    v = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
    expected = (4 / 10) * (4 / 6) + 12 / 20
    assert np.isclose(pressure(v, 12, 10), expected)


def test_nve_output():
    p, v, box = initialize_lattice(4, 4, 0.25, 0.5, seed=10)
    out = integrate_nve(p, v, box, 20, dt=0.001, record_every=5)
    assert len(out["time"]) == 5
    assert np.isfinite(out["total_energy"]).all()
    assert out["final_positions"].shape == (16, 2)


def test_msd_and_diffusion():
    t = np.linspace(0, 10, 101)
    assert np.allclose(mean_squared_displacement(np.stack(
        [np.zeros((2, 2)), np.ones((2, 2))])), [0, 2])
    assert np.isclose(diffusion_coefficient(t, t), 0.25)


def test_config_count():
    assert MDConfig(nx=3, ny=7).n_particles == 21



def test_langevin_is_reproducible_with_seed():
    p, v, box = initialize_lattice(4, 4, 0.4, 1.0, seed=2)
    a = integrate_langevin(p, v, box, 30, 1.0, gamma=1.2,
                           dt=0.001, record_every=10, seed=91)
    b = integrate_langevin(p, v, box, 30, 1.0, gamma=1.2,
                           dt=0.001, record_every=10, seed=91)
    assert np.allclose(a["final_positions"], b["final_positions"])
    assert np.allclose(a["final_velocities"], b["final_velocities"])


def test_langevin_temperature_stays_finite_and_positive():
    p, v, box = initialize_lattice(5, 5, 0.35, 0.8, seed=12)
    out = integrate_langevin(p, v, box, 300, 0.8, gamma=1.0,
                             dt=0.001, record_every=10, seed=13)
    assert np.isfinite(out["temperature"]).all()
    assert np.all(out["temperature"] >= 0)
    assert out["final_positions"].shape == (25, 2)


def test_langevin_rejects_negative_friction():
    p, v, box = initialize_lattice(3, 3, 0.3, 1.0, seed=1)
    try:
        integrate_langevin(p, v, box, 10, 1.0, gamma=-0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("Negative gamma must raise ValueError")
