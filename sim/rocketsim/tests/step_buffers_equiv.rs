// Bit-exact equivalence checks for RocketSim 0.3.6's perf knobs, from the same starting
// state (arena clones + seeded kickoffs), so no cross-arena RNG ordering can interfere:
// 1. step_tick_with_buffers vs step_tick must give identical states and events
// 2. Light vs Balanced broadphase mem mode must give identical states and events
use std::path::Path;

use rocketsim::{Arena, ArenaConfig, ArenaMemWeightMode, ArenaStepBuffers, CarBodyConfig, CarControls, GameMode, Team};

const TICKS: usize = 12_000; // 100 seconds of game time
const RESET_AT: [usize; 3] = [4_000, 8_000, 11_000]; // Kickoff resets mid-run

fn controls_for(tick: usize) -> CarControls {
	// Deterministic pattern that drives, jumps, flips, boosts and drifts
	let phase = tick % 480;
	CarControls {
		throttle: 1.0,
		steer: ((tick / 60) % 3) as f32 - 1.0,
		pitch: -1.0,
		yaw: 0.0,
		roll: 0.0,
		jump: phase < 30 || (120..126).contains(&phase),
		boost: phase % 90 < 45,
		handbrake: phase % 240 < 20,
	}
}

fn make_arena(mem_weight_mode: ArenaMemWeightMode) -> Arena {
	let mut arena = Arena::new_with_config(ArenaConfig::new(GameMode::Soccar).with_mem_weight_mode(mem_weight_mode));
	arena.add_car(Team::Blue, CarBodyConfig::OCTANE);
	arena.add_car(Team::Orange, CarBodyConfig::OCTANE);
	arena.reset_to_random_kickoff(Some(7));
	arena
}

fn compare(plain: &Arena, other: &Arena, what: &str, tick: usize) {
	assert_eq!(
		format!("{:?}", plain.get_ball_state()),
		format!("{:?}", other.get_ball_state()),
		"ball state differs at tick {tick} ({what})"
	);
	for i in 0..plain.num_cars() {
		assert_eq!(
			format!("{:?}", plain.get_car_state(i)),
			format!("{:?}", other.get_car_state(i)),
			"car {i} state differs at tick {tick} ({what})"
		);
	}
}

#[test]
fn step_buffers_match_plain_step_bitexactly() {
	rocketsim::init(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes"), true).unwrap();
	let mut plain = make_arena(ArenaMemWeightMode::Balanced);
	let mut buffered = plain.clone();
	let mut buffers = ArenaStepBuffers::new();

	for tick in 0..TICKS {
		let controls = controls_for(tick);
		for i in 0..plain.num_cars() {
			plain.set_car_controls(i, controls);
			buffered.set_car_controls(i, controls);
		}
		if RESET_AT.contains(&tick) {
			plain.reset_to_random_kickoff(Some(99 + tick as u64));
			buffered.reset_to_random_kickoff(Some(99 + tick as u64));
		}

		let plain_events: Vec<_> = plain.step_tick().iter().map(|e| format!("{e:?}")).collect();
		let buffered_events: Vec<_> = buffered.step_tick_with_buffers(&mut buffers).iter().map(|e| format!("{e:?}")).collect();
		assert_eq!(plain_events, buffered_events, "events differ at tick {tick} (buffers)");

		compare(&plain, &buffered, "buffers", tick);
	}
}

#[test]
fn light_mode_matches_balanced_bitexactly() {
	rocketsim::init(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../collision_meshes"), true).unwrap();
	let mut balanced = make_arena(ArenaMemWeightMode::Balanced);
	let mut light = make_arena(ArenaMemWeightMode::Light);

	for tick in 0..TICKS {
		let controls = controls_for(tick);
		for i in 0..balanced.num_cars() {
			balanced.set_car_controls(i, controls);
			light.set_car_controls(i, controls);
		}
		if RESET_AT.contains(&tick) {
			balanced.reset_to_random_kickoff(Some(99 + tick as u64));
			light.reset_to_random_kickoff(Some(99 + tick as u64));
		}

		let balanced_events: Vec<_> = balanced.step_tick().iter().map(|e| format!("{e:?}")).collect();
		let light_events: Vec<_> = light.step_tick().iter().map(|e| format!("{e:?}")).collect();
		assert_eq!(balanced_events, light_events, "events differ at tick {tick} (light mode)");

		compare(&balanced, &light, "light mode", tick);
	}
}
