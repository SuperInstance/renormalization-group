use renormalization_group::block_spin::*;
use renormalization_group::critical_surface::*;
use renormalization_group::fixed_point::*;
use renormalization_group::flow::*;

struct Linear(Vec<Vec<f64>>);
impl FlowEquation for Linear {
    fn flow_step(&self, p: &[f64], _: usize) -> Vec<f64> {
        self.0
            .iter()
            .map(|row| row.iter().zip(p).map(|(a, x)| a * x).sum())
            .collect()
    }
    fn dim(&self) -> usize {
        self.0.len()
    }
}

struct Square;
impl FlowEquation for Square {
    fn flow_step(&self, p: &[f64], _: usize) -> Vec<f64> {
        vec![p[0] * p[0]]
    }
    fn dim(&self) -> usize {
        1
    }
}

fn relevant(m: [[f64; 2]; 2]) -> usize {
    let flow = Linear(m.iter().map(|r| r.to_vec()).collect());
    analyze_stability(&flow, &[0.0, 0.0]).n_relevant()
}

#[test]
fn eigenvalues_are_those_of_the_jacobian() {
    assert_eq!(relevant([[0.5, 10.0], [0.0, 0.5]]), 0);
    assert_eq!(relevant([[0.0, -2.0], [2.0, 0.0]]), 2);
    assert_eq!(relevant([[-3.0, 0.0], [0.0, 0.5]]), 1);
    // Trace and determinant: (x - 3)(x - 0.5).
    assert_eq!(relevant([[2.0, 1.0], [1.5, 1.5]]), 1);
}

#[test]
fn direction_index_is_the_parameter() {
    let flow = Linear(vec![vec![0.5, 0.0], vec![0.0, 4.0]]);
    let fp = analyze_stability(&flow, &[0.0, 0.0]);
    assert_eq!(fp.classify_direction(0), DirectionClass::Irrelevant);
    assert_eq!(fp.classify_direction(1), DirectionClass::Relevant);
}

#[test]
fn bisection_finds_the_boundary() {
    let got = find_critical_point(&Square, &[3.0], &[0.1], 0, 3, 1e-6, 60);
    assert!((got[0] - 1.0).abs() < 1e-5, "{got:?}");
}

#[test]
fn bisection_without_a_boundary_is_not_known() {
    let got = find_critical_point(&Square, &[3.0], &[2.0], 0, 10, 1e-6, 60);
    assert!(got[0].is_nan(), "{got:?}");
}

#[test]
fn nan_is_no_phase() {
    let got = determine_phase(&Square, &[f64::NAN], 0, 3).phase;
    assert_ne!(got, FleetPhase::Critical);
    assert_ne!(got, FleetPhase::Disordered);
}

#[test]
fn wrong_parameter_count_does_not_panic() {
    let flow = Ising1DFlow::new(2.0);
    analyze_stability(&flow, &[0.1]);
    flow.flow_step(&[], 0);
    WilsonFisherFlow::new(3.0, 1, 0.1).flow_step(&[1.0], 0);
    assert!(!is_near_fixed_point(&flow, &[], 1e-3));
    assert!(find_fixed_point(&flow, &[0.0], 5, 1e-3).is_none());
}

#[test]
fn uneven_positions_do_not_panic() {
    let agent = |id, position| Agent {
        id,
        position,
        belief: f64::NAN,
        constraint: 1.0,
    };
    let agents = [agent(0, vec![0.0, 1.0]), agent(1, vec![2.0])];
    let blocks = BlockTransform::new(1, 2).transform(&agents, BlockingStrategy::MajorityRule);
    assert!(blocks[0].mean_belief.is_nan() && blocks[0].center[1].is_nan());
}

#[test]
fn nothing_checked_is_not_converged() {
    assert!(!has_converged(&[], 1.0, 0));
}
