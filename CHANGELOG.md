# Changelog

## 0.2.0

- Stability analysis used the eigenvalues of the symmetric part of the Jacobian, not of the Jacobian. Relevance is now judged on the size of the true eigenvalues, kept in parameter order for triangular Jacobians. Unsupported cases give NaN.
- `find_critical_point` returned the first undecided midpoint. It now narrows to the boundary between phases, or returns NaN.
- `DirectionClass` and `FleetPhase` have a new `Unknown` variant.
- Wrong parameter counts, uneven positions and NaN values no longer panic or count as a phase.
- `has_converged` with nothing to check is false.
