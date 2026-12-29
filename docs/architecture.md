# Micella System Architecture & Numerical Methods

## 1. Subsystem Decomposition

`Micella` is structured as 16 cohesive Python modules under `src/micella/`, organized into six computational layers with strictly acyclic dependencies:

1. **Physical Foundation (`constants.py`, `lipids.py`, `thermodynamics.py`)**
   - Temperature- and composition-dependent ethanol-water mixture properties (Malmberg-Maryott permittivity, Grunberg-Nissan excess log-viscosity peak near `phi_EtOH = 0.45`, volumetric contraction density).
   - 13-species lipid library covering clinical ionizable cationic lipids (`DLin-MC3-DMA`, `SM-102`, `ALC-0315`, `C12-200`, `DODMA`), helper phospholipids (`DSPC`, `DOPE`, `POPC`), sterols (`Cholesterol`, `Beta-Sitosterol`), and stealth PEG-lipids (`DMG-PEG2000`, `ALC-0159`, `DSPE-PEG2000`).
   - Exact nonlinear Gouy-Chapman-Grahame surface potential solver with guarded Newton-Raphson polish and Born desolvation shift.
   - Helfrich-Canham-Evans curvature functional, Gauss-Bonnet topological checks, symmetric Bragg-Williams spinodal/binodal solver, and pH-driven `L_alpha <-> H_II` free-energy balance.

2. **Microfluidic Mixing & Nanoprecipitation (`microfluidics.py`, `assembly.py`)**
   - Rectangular-duct Fourier Poiseuille axial profile normalized to bulk velocity.
   - Analytical streamfunction curl vortex generator guaranteeing divergence-free transverse circulation (`du_x/dx + du_y/dy = 0`).
   - Sparse backward-Euler upwind finite-volume marching operator (M-matrix positivity guarantee) tracking Danckwerts segregation intensity `I_s(z)`.
   - Classical Nucleation Theory (CNT) rate coupled to a Kumar-Ramkrishna fixed-pivot Population Balance Equation (PBE) with exact lipid volume conservation and DLVO/de Gennes PEG kinetic-arrest kernels.

3. **Coarse-Grained Physics & Scattering (`coarse_grained.py`, `scattering.py`)**
   - Groot-Warren 3D Dissipative Particle Dynamics (DPD) engine in reduced units (`r_c = 1, m = 1, k_B T = 1`) with exact pairwise skew-symmetric force accumulation preserving total linear momentum to floating-point precision.
   - Dynamic endosomal pH-jump interaction matrix switching `a_HW(alpha)`, `a_HR(alpha)`, and `a_HH(alpha)`.
   - Analytical concentric core-shell SAXS/SANS form factor `P(q)` with polydispersity smearing and internal inverted-micelle Bragg peak.
   - Exact Wertheim-Thiele Percus-Yevick hard-sphere structure factor `S(q)` with Taylor small-`q` limit matching the exact compressibility rule.
   - Siegert DLS autocorrelation `g^(2)(tau)`, Cumulants fit, Tikhonov-regularized NNLS CONTIN inverse Laplace transform, Moore sine-series IFT `p(r)`, and analytical chord-length 2D cryo-TEM projection.

4. **Translational Pharmacology & Stability (`endosomal.py`, `stability.py`)**
   - ApoE serum opsonization gated by PEG-lipid desorption kinetics (`C14` vs `C18`).
   - Stiff Radau 8-state intracellular trafficking ODE (exact RNA conservation across 6 nucleic-acid compartments) coupled to protein translation, TLR3/7/8 reactogenicity braking, and 5-compartment tissue PBPK.
   - Exact event-driven Gillespie SSA capturing super-Poisson bursty single-endosome release variance.
   - Arrhenius ester hydrolysis + base/acid-catalyzed mRNA transesterification cleavage, log-sum-exp Haynes Mean Kinetic Temperature (MKT), freeze-thaw leakage, LSW Ostwald ripening, and ICH Q1E one-sided 95% lower confidence bound shelf-life extrapolation.

5. **Continuous GMP Plant & Regulatory Automation (`automation.py`)**
   - Dual-pump PID flow-rate ratio (FRR) controller.
   - Constant-volume TFF diafiltration ethanol washout coupled to Darcy / film-theory concentration-polarization flux decay.
   - Minimalist IEC 61131-3 Structured Text (ST) lexer, AST compiler, static fail-safe verifier, `TON` on-delay timer block, and deterministic `OB1` scan-cycle evaluator.
   - ISA-88 hierarchical procedural batch state machine with fail-safe abort and quarantine transitions.
   - FDA 21 CFR Part 11 / ALCOA+ append-only SHA-256 hash chain and binary Merkle tree tamper verification.

6. **Optimization, Verification & Interfaces (`optimization.py`, `benchmarks.py`, `visualizer.py`, `io_export.py`, `cli.py`)**
   - Pure-NumPy NSGA-II multi-objective QbD optimizer (`pop_size`, SBX crossover, polynomial mutation, crowding distance).
   - Saltelli-Jansen Sobol global sensitivity (`S_1`, `S_T`), Morris elementary effects (`mu*`, `sigma`), TRF nonlinear calibration with Jacobian covariance standard errors, and ICH Q8 Monte Carlo probability-of-success mapping.
   - 12 deterministic conservation, analytical-limit, and safety benchmarks.
   - Strict 7-bit ASCII terminal visualizers, JSON/CSV exporters, and 10-subcommand `argparse` CLI.

## 2. Numerical Stability & Cross-Platform Guarantees

- **Zero NumPy 1.x / 2.x incompatibilities**: Integrals use `scipy.integrate.trapezoid` instead of deprecated/renamed `np.trapz`/`np.trapezoid`.
- **Overflow / underflow guards**: Clamped `sinh`/`exp`/`log` arguments and log-sum-exp MKT accumulation at `-80 C`.
- **Positivity preservation**: Upwind M-matrix advection-diffusion operator and CFL-adaptive PBE sub-stepping guarantee strictly non-negative concentrations and particle counts.
- **Exact conservation invariants**:
  - Pairwise Newton-3rd-law accumulation in DPD (`|dP| < 1e-9`).
  - Kumar-Ramkrishna fixed-pivot weights in PBE (`|dV|/V < 1e-9`).
  - Flux-weighted inlet/outlet balance in SHM micromixer (`< 1e-3`).
  - Closed-system RNA and tissue PBPK balances in Radau ODE (`< 1e-6`).
- **7-bit ASCII guarantee**: Every `.py` source file and emitted terminal visualization uses exclusively ASCII codepoints 0-127, preventing Windows `cp1252` `UnicodeEncodeError`.
