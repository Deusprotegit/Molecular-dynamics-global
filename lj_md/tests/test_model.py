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
    expected = (0.5 * 4 / 10) + 12 / 20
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



def test_pressure_uses_peculiar_kinetic_energy():
    v = np.array([[2., 0.], [0., 0.], [0., 2.], [0., 0.]])
    shifted = v + np.array([10., -4.])
    assert np.isclose(pressure(v, 0.0, 8.0), pressure(shifted, 0.0, 8.0))


def test_rdf_average_is_finite():
    from lj_md.model import radial_distribution_function_average
    p, v, box = initialize_lattice(4, 4, 0.25, 0.5, seed=5)
    trajectory = np.stack([p, p.copy()])
    r, g = radial_distribution_function_average(trajectory, box, 0.25, bins=20)
    assert r.shape == g.shape == (20,)
    assert np.isfinite(g).all()


def test_hexatic_order_is_bounded():
    from lj_md.model import hexatic_order_parameter
    p, _, box = initialize_lattice(6, 6, 0.6, 0.5, seed=5)
    local, global_order = hexatic_order_parameter(
        p, box, neighbor_cutoff=min(1.5, 0.49 * min(box))
    )
    assert local.shape == (36,)
    assert 0.0 <= global_order <= 1.0


def test_force_cutoff_minimum_image_guard():
    p, _, box = initialize_lattice(4, 4, 0.2, 1.0, seed=5)
    try:
        compute_forces(p, box, cutoff=float(min(box)))
    except ValueError:
        pass
    else:
        raise AssertionError("Cutoff beyond half box must be rejected")



def test_equation_of_state_grid_shapes_and_finite_values():
    from lj_md.model import equation_of_state
    result = equation_of_state(
        temperatures=[1.0], densities=[0.2, 0.3],
        nx=3, ny=3, equilibration_steps=5, production_steps=20,
        dt=0.0005, record_every=5, seed=111,
    )
    assert result["mean_pressure"].shape == (1, 2)
    assert result["compressibility_factor"].shape == (1, 2)
    assert np.isfinite(result["mean_pressure"]).all()
    assert np.isfinite(result["ideal_pressure"]).all()


def test_equation_of_state_rejects_negative_temperature():
    from lj_md.model import equation_of_state
    try:
        equation_of_state([-1.0], [0.2], nx=3, ny=3,
                          equilibration_steps=0, production_steps=5)
    except ValueError:
        pass
    else:
        raise AssertionError("Negative temperature must be rejected")


def test_diffusion_study_small_grid():
    from lj_md import diffusion_study

    result = diffusion_study(
        temperatures=[1.0],
        densities=[0.2],
        nx=3,
        ny=3,
        equilibration_steps=2,
        production_steps=12,
        dt=0.001,
        cutoff=2.0,
        record_every=2,
        replicas=2,
        seed=7,
    )
    assert result["diffusion_coefficient"].shape == (1, 1)
    assert result["diffusion_stderr"].shape == (1, 1)
    point = result["points"][0]
    assert point["msd"].shape == point["time"].shape
    assert point["replica_msd"].shape[0] == 2
    assert point["diffusion_coefficient"] >= 0


def test_diffusion_study_rejects_bad_grid():
    from lj_md import diffusion_study
    import pytest

    with pytest.raises(ValueError):
        diffusion_study(temperatures=[-1.0], densities=[0.2], replicas=1)



def test_velocity_snapshots_are_recorded():
    p,v,box=initialize_lattice(3,3,0.3,1.0,seed=3)
    out=integrate_langevin(p,v,box,10,1.0,dt=0.001,record_every=5,seed=4)
    assert out["velocities"].shape==(3,9,2)
    assert np.isfinite(out["velocities"]).all()


def test_velocity_distribution_shapes_and_normalization():
    from lj_md import velocity_distribution
    rng=np.random.default_rng(42)
    result=velocity_distribution(rng.normal(size=(100,40,2)),bins=40,temperature_value=1.0)
    assert result["speed"].shape==(40,)
    assert result["speed_pdf"].shape==result["maxwell_pdf"].shape
    assert np.isfinite(result["gaussian_pdf"]).all()
    integral=np.sum(result["speed_pdf"])*(result["speed"][1]-result["speed"][0])
    assert 0.8<integral<1.2


def test_thermodynamic_fluctuation_analysis():
    from lj_md import thermodynamic_fluctuations
    p,v,box=initialize_lattice(3,3,0.3,1.0,seed=3)
    out=integrate_langevin(p,v,box,20,1.0,dt=0.001,record_every=2,seed=4)
    stats=thermodynamic_fluctuations(out)
    assert stats["samples"]==len(out["time"])
    assert stats["heat_capacity_fluctuation"]>=0
    assert stats["expected_kinetic_temperature_variance"]>0


def test_thermodynamic_fluctuations_rejects_bad_data():
    from lj_md import thermodynamic_fluctuations
    import pytest
    with pytest.raises(ValueError):
        thermodynamic_fluctuations({"total_energy":np.array([1.0]),"temperature":np.array([1.0])})
