//! # Fixed-Point Detection and Stability Analysis
//!
//! Linearize the RG flow around fixed points. Eigenvalues of the
//! linearized flow determine relevant vs irrelevant directions.

use crate::flow::FlowEquation;
use crate::linalg;
use serde::{Deserialize, Serialize};

/// A fixed point of the RG flow.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FixedPoint {
    /// Location in parameter space
    pub location: Vec<f64>,
    /// Eigenvalues of the stability matrix at this fixed point
    pub eigenvalues: Vec<f64>,
    /// Whether each direction is stable (irrelevant = true, relevant = false)
    pub stable: Vec<bool>,
    /// Names/labels for the parameters
    pub param_names: Vec<String>,
}

impl FixedPoint {
    /// Classify a direction as relevant (eigenvalue > 1), irrelevant (< 1),
    /// or marginal (≈ 1).
    pub fn classify_direction(&self, index: usize) -> DirectionClass {
        if index >= self.eigenvalues.len() {
            return DirectionClass::Marginal;
        }
        let ev = self.eigenvalues[index];
        if ev.is_nan() {
            DirectionClass::Unknown
        } else if ev.abs() > 1.0 + 1e-6 {
            DirectionClass::Relevant
        } else if ev.abs() < 1.0 - 1e-6 {
            DirectionClass::Irrelevant
        } else {
            DirectionClass::Marginal
        }
    }

    /// Count the number of relevant directions.
    pub fn n_relevant(&self) -> usize {
        self.eigenvalues
            .iter()
            .filter(|&&ev| ev.abs() > 1.0 + 1e-6)
            .count()
    }

    /// Count the number of irrelevant directions.
    pub fn n_irrelevant(&self) -> usize {
        self.eigenvalues
            .iter()
            .filter(|&&ev| ev.abs() < 1.0 - 1e-6)
            .count()
    }

    /// The number of relevant directions equals the codimension of the
    /// critical surface.
    pub fn codimension(&self) -> usize {
        self.n_relevant()
    }
}

/// Classification of RG flow directions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DirectionClass {
    /// Eigenvalue > 1: grows under RG (destabilizes at large scale)
    Relevant,
    /// Eigenvalue < 1: shrinks under RG (irrelevant at large scale)
    Irrelevant,
    /// Eigenvalue ≈ 1: needs higher-order analysis
    Marginal,
    /// The eigenvalue could not be computed.
    Unknown,
}

/// Find a fixed point by iterating the flow equation.
/// Returns None if the iteration doesn't converge.
pub fn find_fixed_point(
    flow_eq: &dyn FlowEquation,
    initial_guess: &[f64],
    max_iter: usize,
    tolerance: f64,
) -> Option<FixedPoint> {
    let mut current = initial_guess.to_vec();

    for _ in 0..max_iter {
        let next = flow_eq.flow_step(&current, 0);
        let delta: f64 = next
            .iter()
            .zip(current.iter())
            .map(|(n, c)| (n - c).powi(2))
            .sum::<f64>()
            .sqrt();

        if next.len() != current.len() {
            return None;
        }
        if delta < tolerance {
            return Some(analyze_stability(flow_eq, &current));
        }
        current = next;
    }
    None
}

/// Analyze stability around a known fixed point.
/// Computes eigenvalues and classifies directions.
pub fn analyze_stability(flow_eq: &dyn FlowEquation, fixed_point: &[f64]) -> FixedPoint {
    let jac = linalg::jacobian(&|p| flow_eq.flow_step(p, 0), fixed_point, 1e-7);
    let eigenvalues = jacobian_eigenvalues(&jac, fixed_point.len());
    let stable: Vec<bool> = eigenvalues.iter().map(|&ev| ev.abs() < 1.0).collect();
    let param_names = (0..fixed_point.len())
        .map(|i| format!("param_{}", i))
        .collect();

    FixedPoint {
        location: fixed_point.to_vec(),
        eigenvalues,
        stable,
        param_names,
    }
}

/// Eigenvalues of the linearised flow.
///
/// - Triangular Jacobian: the diagonal, so eigenvalue `i` goes with parameter `i`.
/// - Otherwise 2x2 or symmetric: ordered by size, and tied to no one parameter.
///   A complex pair is given as its modulus, twice.
/// - Anything else, or a Jacobian that is not square and finite: NaN.
fn jacobian_eigenvalues(jac: &[Vec<f64>], n: usize) -> Vec<f64> {
    let unknown = vec![f64::NAN; n];
    if jac.len() != n
        || jac
            .iter()
            .any(|row| row.len() != n || row.iter().any(|v| !v.is_finite()))
    {
        return unknown;
    }
    let lower_zero = (0..n).all(|i| (0..i).all(|j| jac[i][j] == 0.0));
    let upper_zero = (0..n).all(|i| (0..i).all(|j| jac[j][i] == 0.0));
    if lower_zero || upper_zero {
        return (0..n).map(|i| jac[i][i]).collect();
    }
    if n == 2 {
        let (a, b, c, d) = (jac[0][0], jac[0][1], jac[1][0], jac[1][1]);
        let mid = 0.5 * (a + d);
        let disc = 0.25 * (a - d) * (a - d) + b * c;
        if disc < 0.0 {
            let modulus = (a * d - b * c).abs().sqrt();
            return vec![modulus, modulus];
        }
        let mut pair = vec![mid + disc.sqrt(), mid - disc.sqrt()];
        pair.sort_by(|x, y| y.abs().total_cmp(&x.abs()));
        return pair;
    }
    let symmetric = (0..n)
        .all(|i| (0..i).all(|j| (jac[i][j] - jac[j][i]).abs() <= 1e-6 * (1.0 + jac[i][j].abs())));
    if symmetric {
        linalg::eigenvalues_symmetric(jac)
    } else {
        unknown
    }
}

/// Test if a given parameter vector is near a fixed point.
pub fn is_near_fixed_point(flow_eq: &dyn FlowEquation, params: &[f64], tolerance: f64) -> bool {
    let next = flow_eq.flow_step(params, 0);
    if next.len() != params.len() {
        return false;
    }
    let delta: f64 = next
        .iter()
        .zip(params.iter())
        .map(|(n, c)| (n - c).powi(2))
        .sum::<f64>()
        .sqrt();
    delta < tolerance
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flow::{GaussianFlow, Ising1DFlow, RGFlow};

    #[test]
    fn test_ising_1d_zero_fixed_point() {
        let flow_eq = Ising1DFlow::new(2.0);
        let fp = find_fixed_point(&flow_eq, &[0.1, 0.0], 100, 1e-10);
        assert!(fp.is_some());
        let fp = fp.unwrap();
        assert!(fp.location[0].abs() < 0.01);
    }

    #[test]
    fn test_gaussian_zero_fixed_point() {
        // The origin is trivially a fixed point (maps to itself)
        let flow_eq = GaussianFlow::new(3, 2.0);
        assert!(is_near_fixed_point(&flow_eq, &[0.0, 0.0], 1e-10));
        // Also verify via direct stability analysis
        let fp = analyze_stability(&flow_eq, &[0.0, 0.0]);
        assert!(fp.location[0].abs() < 1e-10);
        assert!(fp.location[1].abs() < 1e-10);
    }

    #[test]
    fn test_gaussian_r_is_relevant() {
        // At the Gaussian fixed point, r has eigenvalue b^2 = 4 (relevant)
        let flow_eq = GaussianFlow::new(3, 2.0);
        let fp = analyze_stability(&flow_eq, &[0.0, 0.0]);
        // Both eigenvalues should be > 1 (r: b^2=4, u: b^(4-d)=b^1=2)
        let max_eigenvalue = fp
            .eigenvalues
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(max_eigenvalue > 1.0);
        assert!(fp.n_relevant() >= 1);
    }

    #[test]
    fn test_uniform_fleet_trivial_fixed_point() {
        // Uniform fleet (all identical agents) → all parameters equal → trivial fixed point
        let flow_eq = GaussianFlow::new(3, 2.0);
        assert!(is_near_fixed_point(&flow_eq, &[0.0, 0.0], 1e-10));
    }

    #[test]
    fn test_direction_classification() {
        let fp = FixedPoint {
            location: vec![0.0, 0.0],
            eigenvalues: vec![4.0, 0.5],
            stable: vec![false, true],
            param_names: vec!["r".into(), "u".into()],
        };
        assert_eq!(fp.classify_direction(0), DirectionClass::Relevant);
        assert_eq!(fp.classify_direction(1), DirectionClass::Irrelevant);
        assert_eq!(fp.n_relevant(), 1);
        assert_eq!(fp.n_irrelevant(), 1);
        assert_eq!(fp.codimension(), 1);
    }

    #[test]
    fn test_relevant_operator_grows() {
        // Start with small perturbation in relevant direction → should grow
        let flow_eq = GaussianFlow::new(3, 2.0);
        let mut flow = RGFlow::new(vec![0.01, 0.0]); // small r
        flow.evolve(&flow_eq, 5);
        // r should have grown significantly
        assert!(flow.parameters[0] > 0.01);
    }

    #[test]
    fn test_irrelevant_operator_shrinks() {
        // In d=5, u is irrelevant for Gaussian flow
        let flow_eq = GaussianFlow::new(5, 2.0);
        let mut flow = RGFlow::new(vec![0.0, 0.1]); // small u, zero r
        flow.evolve(&flow_eq, 5);
        // u should have shrunk
        assert!(flow.parameters[1].abs() < 0.1);
    }

    #[test]
    fn test_1d_ising_no_finite_t_critical() {
        // 1D Ising: all nonzero K flow to 0 (no finite-T critical point)
        let flow_eq = Ising1DFlow::new(2.0);
        let mut flow = RGFlow::new(vec![2.0, 0.0]); // Large K (low T)
        flow.evolve(&flow_eq, 50);
        // Should flow toward K=0
        assert!(flow.parameters[0] < 1.0);
    }
}
