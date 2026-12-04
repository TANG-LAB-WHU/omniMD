use omnimd_core::{consts::K_BOLTZMANN, units, DegreesOfFreedom};
use omnimd_ml_contract::{Evaluation, Frame, ModelMetadata, Potential, Result, Units};
use omnimd_mlmd::{
    advance_replicas, initialize_velocities, prepare_velocities, system_from_frame, Checkpoint,
    Ensemble, EnsembleState, MlipDynamics, MlipReplicas, VelocityInitialization,
};
use omnimd_sim::md::{CSVRThermostat, Thermostat};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn frame(n: usize) -> Frame {
    Frame {
        positions: (0..n)
            .map(|i| [0.1 + i as f64 * 0.02, -0.08, 0.07])
            .collect(),
        species: vec!["H".into(); n],
        cell: None,
        units: Units::EvAngstrom,
    }
}
fn init(seed: u64) -> VelocityInitialization {
    VelocityInitialization {
        temperature_kelvin: 300.,
        seed,
        rescale_to_temperature: true,
    }
}
struct Oscillator {
    meta: ModelMetadata,
}
impl Oscillator {
    fn new() -> Self {
        Self {
            meta: ModelMetadata {
                type_map: vec!["H".into()],
                cutoff: 4.,
                backend: "synthetic-anisotropic-oscillator".into(),
                precision: "float64".into(),
                units: Units::EvAngstrom,
            },
        }
    }
}
impl Potential for Oscillator {
    fn metadata(&self) -> &ModelMetadata {
        &self.meta
    }
    fn eval(&mut self, frame: &Frame) -> Result<Evaluation> {
        let stiffness = [1., 1.7, 2.3];
        Ok(Evaluation {
            energy: frame
                .positions
                .iter()
                .map(|x| {
                    (0..3)
                        .map(|a| 0.5 * stiffness[a] * x[a] * x[a])
                        .sum::<f64>()
                })
                .sum(),
            forces: frame
                .positions
                .iter()
                .map(|x| std::array::from_fn(|a| -stiffness[a] * x[a]))
                .collect(),
            virial: std::array::from_fn(|a| {
                std::array::from_fn(|b| {
                    -frame
                        .positions
                        .iter()
                        .map(|x| x[a] * stiffness[b] * x[b])
                        .sum::<f64>()
                })
            }),
            units: Units::EvAngstrom,
        })
    }
}
fn dynamics(n: usize) -> MlipDynamics<Oscillator> {
    let mut system = system_from_frame(&frame(n), &vec![1.; n], &vec![[0.; 3]; n]).unwrap();
    initialize_velocities(&mut system, &init(17), false).unwrap();
    MlipDynamics::new(system, Oscillator::new(), 0.1).unwrap()
}
fn ensemble() -> Ensemble {
    Ensemble::NvtCsvr {
        temperature_kelvin: 300.,
        tau_fs: 0.5,
        seed: 987,
    }
}

#[test]
fn thermal_initialization_is_seeded_and_counts_com_dof() {
    let f = frame(3);
    let mut a = system_from_frame(&f, &[1., 2., 3.], &[[0.; 3]; 3]).unwrap();
    let mut b = a.clone();
    initialize_velocities(&mut a, &init(42), true).unwrap();
    initialize_velocities(&mut b, &init(42), true).unwrap();
    assert_eq!(a.particles().velocity, b.particles().velocity);
    assert_eq!(a.degrees_of_freedom(), 6);
    assert!((a.temperature() - 300.).abs() < 1e-9);
    for axis in 0..3 {
        let momentum: f64 = a
            .particles()
            .iter()
            .map(|p| p.mass * p.velocity[axis])
            .sum();
        assert!(momentum.abs() < 1e-15);
    }
    initialize_velocities(&mut b, &init(43), true).unwrap();
    assert_ne!(a.particles().velocity, b.particles().velocity);
    let mut one = system_from_frame(&frame(1), &[1.], &[[0.; 3]]).unwrap();
    assert!(initialize_velocities(&mut one, &init(1), true).is_err());
    let bad = VelocityInitialization {
        temperature_kelvin: 0.,
        ..init(1)
    };
    assert!(initialize_velocities(&mut one, &bad, false).is_err());
    assert!(Ensemble::NvtCsvr {
        temperature_kelvin: 300.,
        tau_fs: 0.01,
        seed: 1
    }
    .validate(0.1)
    .is_err());
}

#[test]
fn csvr_one_step_kinetic_moments_and_negative_scale() {
    // Independent one-step trials detect correlated R1/chi-square noise; no autocorrelation.
    let theta = K_BOLTZMANN * 300.;
    let c = (-1.0_f64).exp();
    let b = (1. - c) * theta / 2.;
    for dof in [1, 2, 3, 6] {
        let n = (dof + 2) / 3;
        let mut system = system_from_frame(&frame(n), &vec![1.; n], &vec![[0.; 3]; n]).unwrap();
        system.simulated_degrees_of_freedom = DegreesOfFreedom::Frozen(3 * n - dof);
        let initial = dof as f64 * theta / 2.;
        let speed = (2. * initial).sqrt();
        let mut thermostat =
            CSVRThermostat::from_rng(300., 1., Box::new(ChaCha8Rng::seed_from_u64(1234)));
        let mut sum = 0.;
        let mut sum2 = 0.;
        let mut negative = 0;
        let samples = 25000;
        for _ in 0..samples {
            for v in system.particles_mut().velocity {
                *v = [0.; 3].into();
            }
            system.particles_mut().velocity[0][0] = speed;
            thermostat.apply(&mut system);
            let k = system.kinetic_energy();
            sum += k;
            sum2 += k * k;
            if system.particles().velocity[0][0] < 0. {
                negative += 1;
            }
        }
        let mean = sum / samples as f64;
        let variance = sum2 / samples as f64 - mean * mean;
        let expected_mean = c * initial + dof as f64 * b;
        let expected_var = 4. * c * initial * b + 2. * dof as f64 * b * b;
        println!(
            "CSVR DOF {dof}: mean ratio {}, conditional variance ratio {}",
            mean / expected_mean,
            variance / expected_var
        );
        assert!((mean / expected_mean - 1.).abs() < 0.02);
        assert!((variance / expected_var - 1.).abs() < 0.06);
        if dof == 1 {
            assert!(negative > 100);
        }
    }
}

#[test]
fn csvr_checkpoint_restores_rng_and_heat_exactly() {
    let mut uninterrupted = dynamics(2);
    let mut state = EnsembleState::new(ensemble(), 0.1).unwrap();
    for _ in 0..20 {
        state.advance(&mut uninterrupted).unwrap();
    }
    let digest = "a".repeat(64);
    let mut checkpoint = Checkpoint::capture(&uninterrupted, digest.clone());
    checkpoint.ensemble_state = Some(state.clone());
    let encoded = serde_json::to_string(&checkpoint).unwrap();
    let decoded: Checkpoint = serde_json::from_str(&encoded).unwrap();
    let mut resumed = MlipDynamics::new(
        decoded.restore(&digest, 0.1).unwrap(),
        Oscillator::new(),
        0.1,
    )
    .unwrap();
    let mut resumed_state = decoded.ensemble_state.unwrap();
    for _ in 0..20 {
        state.advance(&mut uninterrupted).unwrap();
        resumed_state.advance(&mut resumed).unwrap();
    }
    assert_eq!(uninterrupted.frame().positions, resumed.frame().positions);
    assert_eq!(
        uninterrupted.system().particles().velocity,
        resumed.system().particles().velocity
    );
    assert_eq!(state.heat_ev, resumed_state.heat_ev);
    assert_eq!(
        serde_json::to_string(&state).unwrap(),
        serde_json::to_string(&resumed_state).unwrap()
    );
}

#[test]
fn csvr_anisotropic_oscillator_has_thermal_energy_and_configurational_scale() {
    let mut md = dynamics(1);
    let mut state = EnsembleState::new(ensemble(), 0.1).unwrap();
    let theta = K_BOLTZMANN * 300. / units::from(1., "eV").unwrap();
    let initial_effective = md.total_energy_ev();
    let mut max_effective_drift = 0.0_f64;
    let mut k = 0.;
    let mut k2 = 0.;
    let mut x2 = [0.; 3];
    let mut count = 0;
    for step in 0..100000 {
        state.advance(&mut md).unwrap();
        max_effective_drift = max_effective_drift
            .max((md.total_energy_ev() - state.heat_ev - initial_effective).abs());
        if step >= 10000 && step % 10 == 0 {
            count += 1;
            k += md.kinetic_energy_ev();
            k2 += md.kinetic_energy_ev().powi(2);
            for a in 0..3 {
                x2[a] += md.frame().positions[0][a].powi(2);
            }
        }
    }
    let mean = k / count as f64;
    let variance = k2 / count as f64 - mean * mean;
    let ratios: [f64; 3] =
        std::array::from_fn(|a| x2[a] / count as f64 * [1., 1.7, 2.3][a] / theta);
    println!("Oscillator kinetic mean ratio {}, variance ratio {}, position second-moment ratios {:?}, effective drift {} eV",
        mean/(1.5*theta),variance/(1.5*theta*theta),ratios,max_effective_drift);
    assert!((mean / (1.5 * theta) - 1.).abs() < 0.1);
    assert!((variance / (1.5 * theta * theta) - 1.).abs() < 0.15);
    for ratio in ratios {
        assert!((ratio - 1.).abs() < 0.2);
    }
    assert!(max_effective_drift < 0.001);
}

/// The oscillator, with forces of 1e300 eV/A from its `from`-th evaluation on.
struct Blowup {
    inner: Oscillator,
    calls: usize,
    from: usize,
}
impl Potential for Blowup {
    fn metadata(&self) -> &ModelMetadata {
        self.inner.metadata()
    }
    fn eval(&mut self, frame: &Frame) -> Result<Evaluation> {
        self.calls += 1;
        let mut evaluation = self.inner.eval(frame)?;
        if self.calls >= self.from {
            for force in &mut evaluation.forces {
                *force = [1e300; 3];
            }
        }
        Ok(evaluation)
    }
}

#[test]
fn a_kinetic_energy_that_overflows_fails_the_step_and_takes_it_back() {
    let mut system = system_from_frame(&frame(2), &[1.; 2], &[[0.; 3]; 2]).unwrap();
    initialize_velocities(&mut system, &init(17), false).unwrap();
    let blowup = Blowup {
        inner: Oscillator::new(),
        calls: 0,
        from: 2,
    };
    let mut md = MlipDynamics::new(system, blowup, 0.1).unwrap();
    let mut state = EnsembleState::new(ensemble(), 0.1).unwrap();
    let positions = md.frame().positions;
    let velocities = md.system().particles().velocity.to_vec();
    let (energy, forces) = (md.evaluation().energy, md.evaluation().forces.clone());
    let kept = serde_json::to_string(&state).unwrap();
    // The second kick by forces of 1e300 eV/A overflows the kinetic energy
    // before the thermostat: an error, where it was a panic.
    let error = state.advance(&mut md).unwrap_err().to_string();
    assert!(error.contains("positive finite kinetic energy"), "{error}");
    assert_eq!(md.frame().positions, positions);
    assert_eq!(md.system().particles().velocity, &velocities[..]);
    assert_eq!(md.system().step, 0);
    assert_eq!(md.evaluation().energy.to_bits(), energy.to_bits());
    assert_eq!(md.evaluation().forces, forces);
    assert_eq!(serde_json::to_string(&state).unwrap(), kept);
}

#[test]
fn velocities_whose_kinetic_energy_overflows_are_refused_not_a_panic() {
    let velocities = [[1e200, 0., 0.], [0.; 3]];
    let mut system = system_from_frame(&frame(2), &[1.; 2], &velocities).unwrap();
    let error = prepare_velocities(&mut system, false)
        .unwrap_err()
        .to_string();
    assert!(error.contains("nonfinite kinetic state"), "{error}");
    let state = EnsembleState::new(ensemble(), 0.1).unwrap();
    let error = state.validate_system(&system).unwrap_err().to_string();
    assert!(error.contains("kinetic energy is not finite"), "{error}");
}

#[test]
fn heat_that_overflows_its_sum_leaves_the_state_as_it_was() {
    // Velocities of 1e150 A/fs: a finite kinetic energy of about 1e302 eV,
    // about a fifth of which the thermostat takes out in one step: far more
    // than half an ulp of f64::MAX.
    let velocities = [[1e150, 0., 0.], [0., 1e150, 0.]];
    let mut system = system_from_frame(&frame(2), &[1.; 2], &velocities).unwrap();
    prepare_velocities(&mut system, false).unwrap();
    let mut md = MlipDynamics::new(system, Oscillator::new(), 0.1).unwrap();
    let mut state = EnsembleState::new(ensemble(), 0.1).unwrap();
    state.heat_ev = -f64::MAX;
    let kept = serde_json::to_string(&state).unwrap();
    let error = state.advance(&mut md).unwrap_err().to_string();
    assert!(
        error.contains("accumulated thermostat heat overflow"),
        "{error}"
    );
    // The state is as it was, random stream and all; the system has stepped,
    // as EnsembleState::advance documents.
    assert_eq!(serde_json::to_string(&state).unwrap(), kept);
    assert_eq!(md.system().step, 1);
}

/// Changes the charge and the mass of the first particle and the step
/// counter: more than velocities.
struct Meddler;
impl Thermostat for Meddler {
    fn apply(&mut self, system: &mut omnimd_core::System) {
        system.particles_mut().charge[0] += 1.;
        system.particles_mut().mass[0] *= 2.;
        system.step += 7;
    }
}

/// Adds a particle.
struct Adder;
impl Thermostat for Adder {
    fn apply(&mut self, system: &mut omnimd_core::System) {
        system.add_molecule(omnimd_core::Molecule::new(omnimd_core::Particle::new("H")));
    }
}

#[test]
fn a_thermostat_is_held_to_the_velocities_and_taken_back() {
    let mut md = dynamics(2);
    let positions = md.frame().positions;
    let velocities = md.system().particles().velocity.to_vec();
    let masses = md.system().particles().mass.to_vec();
    let charges = md.system().particles().charge.to_vec();
    let error = md
        .step_with_thermostat(&mut Meddler)
        .unwrap_err()
        .to_string();
    assert!(error.contains("thermostat changed more"), "{error}");
    assert_eq!(md.frame().positions, positions);
    assert_eq!(md.system().particles().velocity, &velocities[..]);
    assert_eq!(md.system().particles().mass, &masses[..]);
    assert_eq!(md.system().particles().charge, &charges[..]);
    assert_eq!(md.system().step, 0);
    // The dynamics goes on as before.
    md.step().unwrap();
    assert_eq!(md.system().step, 1);
}

#[test]
fn a_thermostat_that_adds_a_particle_fails_every_step_without_a_panic() {
    let mut md = dynamics(2);
    let error = md.step_with_thermostat(&mut Adder).unwrap_err().to_string();
    assert!(error.contains("thermostat changed more"), "{error}");
    assert_eq!(md.system().size(), 3, "undo cannot take a particle away");
    let error = md.step().unwrap_err().to_string();
    assert!(error.contains("number of particles changed"), "{error}");
}

/// Changes one thing besides the velocities.
struct Meddle(fn(&mut omnimd_core::System));
impl Thermostat for Meddle {
    fn apply(&mut self, system: &mut omnimd_core::System) {
        (self.0)(system)
    }
}

#[test]
fn each_thing_a_thermostat_must_leave_is_checked_and_put_back() {
    let cases: [(&str, fn(&mut omnimd_core::System)); 6] = [
        ("a name", |s| s.particles_mut().name[0] = "O".into()),
        ("a kind", |s| {
            s.particles_mut().kind[0] = omnimd_core::ParticleKind(99)
        }),
        ("a charge", |s| s.particles_mut().charge[1] = -0.5),
        ("a mass", |s| s.particles_mut().mass[1] = 3.0),
        ("the degrees of freedom", |s| {
            s.simulated_degrees_of_freedom = DegreesOfFreedom::Frozen(3)
        }),
        ("the step", |s| s.step += 1),
    ];
    for (what, change) in cases {
        let mut md = dynamics(2);
        let before = md.system().clone();
        let positions = md.frame().positions;
        let error = md
            .step_with_thermostat(&mut Meddle(change))
            .unwrap_err()
            .to_string();
        assert!(error.contains("thermostat changed more"), "{what}: {error}");
        let after = md.system();
        let (p, q) = (before.particles(), after.particles());
        assert_eq!(p.name, q.name, "{what}");
        assert_eq!(p.kind, q.kind, "{what}");
        assert_eq!(p.charge, q.charge, "{what}");
        assert_eq!(p.mass, q.mass, "{what}");
        assert_eq!(p.velocity, q.velocity, "{what}");
        assert_eq!(
            before.simulated_degrees_of_freedom, after.simulated_degrees_of_freedom,
            "{what}"
        );
        assert_eq!(after.step, 0, "{what}");
        assert_eq!(md.frame().positions, positions, "{what}");
        md.step().unwrap();
    }
}

#[test]
fn a_thermostat_that_installs_an_interaction_is_refused_and_the_dynamics_stops() {
    let mut md = dynamics(2);
    let install = Meddle(|s| {
        let lj = omnimd_core::LennardJones {
            sigma: 1.0,
            epsilon: 0.1,
        };
        s.set_pair_potential(
            ("H", "H"),
            omnimd_core::PairInteraction::new(Box::new(lj), 2.0),
        );
    });
    let mut install = install;
    let error = md
        .step_with_thermostat(&mut install)
        .unwrap_err()
        .to_string();
    assert!(error.contains("thermostat changed more"), "{error}");
    // As documented: the interaction stays, and every later step fails.
    let error = md.step().unwrap_err().to_string();
    assert!(error.contains("classical/global potentials"), "{error}");
}

/// Scales the velocities by 1e200: a finite kinetic energy before, an
/// infinite one after.
struct Boost;
impl Thermostat for Boost {
    fn apply(&mut self, system: &mut omnimd_core::System) {
        for velocity in system.particles_mut().velocity {
            *velocity *= 1e200;
        }
    }
}

#[test]
fn heat_that_overflows_after_the_thermostat_fails_the_step_and_takes_it_back() {
    let mut md = dynamics(2);
    let positions = md.frame().positions;
    let velocities = md.system().particles().velocity.to_vec();
    let error = md.step_with_thermostat(&mut Boost).unwrap_err().to_string();
    assert!(error.contains("nonfinite heat"), "{error}");
    assert_eq!(md.frame().positions, positions);
    assert_eq!(md.system().particles().velocity, &velocities[..]);
    assert_eq!(md.system().step, 0);
}

#[test]
fn replicas_check_every_state_before_any_takes_its_step() {
    let mut calm = system_from_frame(&frame(2), &[1.; 2], &[[0.; 3]; 2]).unwrap();
    initialize_velocities(&mut calm, &init(17), false).unwrap();
    let fast = [[1e150, 0., 0.], [0., 1e150, 0.]];
    let mut hot = system_from_frame(&frame(2), &[1.; 2], &fast).unwrap();
    prepare_velocities(&mut hot, false).unwrap();
    let mut md = MlipReplicas::new(vec![calm, hot], Oscillator::new(), 0.1).unwrap();
    let mut states = vec![
        EnsembleState::new(ensemble(), 0.1).unwrap(),
        EnsembleState::new(ensemble(), 0.1).unwrap(),
    ];
    states[1].heat_ev = -f64::MAX;
    let kept: Vec<String> = states
        .iter()
        .map(|s| serde_json::to_string(s).unwrap())
        .collect();
    let error = advance_replicas(&mut states, &mut md)
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("replica 1: accumulated thermostat heat overflow"),
        "{error}"
    );
    // No state has taken the step, the first included; the systems have
    // stepped, as advance_replicas documents.
    for (state, kept) in states.iter().zip(&kept) {
        assert_eq!(&serde_json::to_string(state).unwrap(), kept);
    }
    assert_eq!(md.view(0).system().step, 1);
    assert_eq!(md.view(1).system().step, 1);
}

#[test]
fn sampled_velocities_that_overflow_are_refused_before_the_rescaling() {
    // A mass whose reciprocal is not finite: the sampled velocity is not
    // either, and the rescaling would have summed it with an assertion.
    for rescale in [true, false] {
        let mut system = system_from_frame(&frame(2), &[1e-310, 1.], &[[0.; 3]; 2]).unwrap();
        let settings = VelocityInitialization {
            rescale_to_temperature: rescale,
            ..init(17)
        };
        let error = initialize_velocities(&mut system, &settings, false)
            .unwrap_err()
            .to_string();
        assert!(error.contains("nonfinite kinetic state"), "{error}");
    }
}
