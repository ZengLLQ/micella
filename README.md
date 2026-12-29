# Micella

[![CI](https://github.com/ZengLLQ/micella/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengLLQ/micella/actions/workflows/ci.yml)
[![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-informational.svg)](pyproject.toml)
[![Benchmarks](https://img.shields.io/badge/invariants-12%2F12%20PASS-brightgreen.svg)](#verification--conservation-benchmarks)

Lipid nanoparticle (LNP) formulation, microfluidic self-assembly, membrane curvature elasticity, small-angle scattering, endosomal escape kinetics, cold-chain stability, and continuous GMP manufacturing simulator.

`Micella` couples physical chemistry, continuum microfluidics, population-balance kinetics, coarse-grained dissipative particle dynamics, analytical scattering inversion, translational PK/PD, pharmaceutical process control (`IEC 61131-3` / `ISA-88` / `FDA 21 CFR Part 11`), and multi-objective Quality-by-Design (`ICH Q8`) optimization into a single self-contained, cross-platform package running purely on the Python standard library, `numpy`, and `scipy`.

---

## Table of Contents

- [System Architecture](#system-architecture)
- [Mathematical Formulations](#mathematical-formulations)
- [Subsystem Breakdown](#subsystem-breakdown)
- [Installation](#installation)
- [CLI Reference](#cli-reference)
- [Python SDK Walkthrough](#python-sdk-walkthrough)
- [Live Clinical Formulation Benchmark](#live-clinical-formulation-benchmark)
- [Verification & Conservation Benchmarks](#verification--conservation-benchmarks)
- [Sample 7-Bit ASCII Visualizations](#sample-7-bit-ascii-visualizations)
- [Architectural Trade-offs & Assumptions](#architectural-trade-offs--assumptions)
- [Regulatory Disclaimer & Known Limitations](#regulatory-disclaimer--known-limitations)
- [License](#license)

---

## System Architecture

```mermaid
flowchart TD
    C["constants.py<br/>SI & ethanol-water properties"] --> L["lipids.py<br/>13-lipid library & Grahame pKa"]
    C --> M["microfluidics.py<br/>3D SHM / T-junction PDE"]
    L --> T["thermodynamics.py<br/>Helfrich, binodal & L_alpha/H_II"]
    L --> A["assembly.py<br/>CNT + fixed-pivot PBE"]
    M --> A
    T --> E["endosomal.py<br/>ApoE, Radau ODE, PBPK & SSA"]
    A --> E
    L --> S["stability.py<br/>Arrhenius, MKT, LSW & ICH Q1E"]
    A --> SC["scattering.py<br/>SAXS/SANS, PY S(q), CONTIN & cryo-TEM"]
    C --> D["coarse_grained.py<br/>3D DPD + OU thermostat + pH-jump"]
    A --> AU["automation.py<br/>PID skid, TFF, PLC ST & Part 11 EBR"]
    A --> O["optimization.py<br/>NSGA-II, Jansen-Sobol, Morris & TRF"]
    E --> O
    L --> O
    L --> B["benchmarks.py<br/>12 conservation & limit checks"]
    T --> B
    M --> B
    A --> B
    D --> B
    SC --> B
    E --> B
    S --> B
    AU --> B
    B --> CLI["cli.py + visualizer.py + io_export.py"]
    O --> CLI
```

### Continuous GMP Formulation & ISA-88 Control Flow

```mermaid
sequenceDiagram
    participant Op as Batch Recipe (ISA-88)
    participant PID as Dual-Pump PID Skid
    participant PLC as IEC 61131-3 OB1 Scanner
    participant TFF as TFF Diafiltration
    participant EBR as 21 CFR Part 11 Ledger

    Op->>EBR: Append BATCH_CREATED (SHA-256)
    Op->>EBR: Append CIP_SIP & PRIME milestones
    loop Formulation scan cycles
        PID->>PLC: pressure_bar, |FRR_err|, temp_c
        alt Overpressure > 6.5 bar
            PLC->>Op: ESTOP_TRIP, pump_enable=FALSE, ABORTED_SAFE
            PLC->>EBR: Append PLC_ESTOP event
        else Nominal operation
            PID->>TFF: Mixed ethanolic LNP stream (phi_EtOH ~ 25%)
        end
    end
    TFF->>PLC: residual ethanol_pct, bubble_point_ok
    alt ethanol_pct <= 0.50% & bubble point passed
        PLC->>EBR: Append BATCH_DISPOSITION (COMPLETE)
    else residual ethanol > 0.50%
        PLC->>EBR: Append QUARANTINE_HOLD
    end
```

---

## Mathematical Formulations

### 1. Ionizable Lipid Geometry & Gouy-Chapman Apparent $\mathrm{p}K_a$ (`lipids.py`)

Hydrocarbon chains follow Tanford's volumetric and length scaling rules adjusted for cis-unsaturation kinks and branching:

$$v = \left(0.0274 + 0.0269\,n_c\right)\,n_{\text{tails}}\,f_{\text{branch}}\left(1 + 0.022\,\frac{n_{\text{db}}}{n_{\text{tails}}}\right), \qquad l_c = \left(0.154 + 0.1265\,n_c\right)\left(1 - 0.032\,\frac{n_{\text{db}}}{n_{\text{tails}}}\right)$$

The Israelachvili critical packing parameter classifies preferred self-assembled morphology:

$$P = \frac{v}{a_0(\alpha)\,l_c}$$

Surface potential $\psi_0$ is obtained by inverting the nonlinear symmetric 1:1 Gouy-Chapman-Grahame relation with guarded Newton-Raphson polish:

$$\sigma(\alpha) = \sqrt{8\,\varepsilon_0\,\varepsilon_r\,k_B T\,c_0}\,\sinh\!\left(\frac{e\psi_0}{2 k_B T}\right), \qquad \mathrm{p}K_{a,\text{eff}}(\psi_0) = \mathrm{p}K_{a,0} + \Delta\mathrm{p}K_{a,\text{Born}} - \frac{e\psi_0}{k_B T \ln 10}$$

Electrophoretic zeta potential $\zeta$ shifts outward across the de Gennes PEG mushroom-to-brush layer height $L$:

$$\tanh\!\left(\frac{e\zeta}{4 k_B T}\right) = \tanh\!\left(\frac{e\psi_0}{4 k_B T}\right)\exp\!\left(-\frac{d_s + 0.30\,L}{\lambda_D}\right)$$

### 2. Helfrich Curvature Elasticity, Spinodal/Binodal & $H_{\mathrm{II}}$ Transition (`thermodynamics.py`)

$$F_{\text{bend}} = \oint \left[\frac{\kappa}{2}\left(2H - c_0\right)^2 + \bar{\kappa} K\right] dA, \qquad \oint K\,dA = 2\pi\chi = 4\pi(1 - g)$$

Symmetric Bragg-Williams binary lipid mixing free energy ($\chi = \omega / RT$):

$$\frac{g_{\text{mix}}(x)}{RT} = x\ln x + (1-x)\ln(1-x) + \chi x(1-x)$$

with exact analytical spinodal $x(1-x) = (2\chi)^{-1}$ and Maxwell common-tangent binodal root $\ln\!\left(\frac{x}{1-x}\right) + \chi(1 - 2x) = 0$.

Endosomal fusion propensity evaluates $\Delta G(L_\alpha \to H_{\mathrm{II}})$ summing curvature bending, interstitial chain-packing frustration, PEG steric repulsion, and anionic PS/BMP ion pairing.

### 3. Staggered Herringbone Micromixer PDE (`microfluidics.py`)

Axial marching solves the steady cross-sectional advection-diffusion equation with zero-flux wall boundaries using a sparse upwind M-matrix backward-Euler operator:

$$u_z(x, y)\,\frac{\partial c}{\partial z} + u_x\,\frac{\partial c}{\partial x} + u_y\,\frac{\partial c}{\partial y} = D_{\text{eff}}\left(\frac{\partial^2 c}{\partial x^2} + \frac{\partial^2 c}{\partial y^2}\right)$$

Blinking asymmetric herringbone vortices derive from the analytical curl of $\psi(x_n, y_n) = A\sin^2(\pi y_n)\left[\sin(\pi x_n) \pm b\sin(2\pi x_n)\right]$:

$$u_x = \frac{\partial\psi}{\partial y}, \qquad u_y = -\frac{\partial\psi}{\partial x}, \qquad \frac{\partial u_x}{\partial x} + \frac{\partial u_y}{\partial y} \equiv 0$$

Danckwerts segregation intensity quantifies mixing quality across planes: $I_s(z) = \sigma_c^2 / [\bar{c}(1-\bar{c})]$, $M(z) = 1 - \sqrt{I_s(z)}$.

### 4. CNT & Kumar-Ramkrishna Fixed-Pivot Population Balance (`assembly.py`)

Classical Nucleation Theory predicts critical radius and nucleation barrier as ethanol decays:

$$r^* = \frac{2\gamma(\phi)\,v_m}{k_B T \ln S}, \qquad \Delta G^* = \frac{16\pi}{3}\frac{\gamma(\phi)^3 v_m^2}{(k_B T \ln S)^2}$$

Coalescence events redistribute merged particle volume $v = v_i + v_j$ to neighboring geometric pivots $(v_k, v_{k+1})$ via exact number- and volume-conserving weights:

$$w_{\text{lo}} + w_{\text{hi}} = 1, \qquad w_{\text{lo}} v_k + w_{\text{hi}} v_{k+1} = v_i + v_j$$

Coagulation kernels combine Brownian Smoluchowski and orthokinetic shear rates damped by Derjaguin DLVO electrostatics and Alexander-de Gennes PEG surface coverage $\theta_{\text{PEG}}(r)$, reproducing the classic inverse scaling of LNP diameter with PEG-lipid mol%.

### 5. 3D Dissipative Particle Dynamics (`coarse_grained.py`)

Conservative, dissipative, and random pairwise forces satisfy Newton's third law identically ($\mathbf{F}_{ij} = -\mathbf{F}_{ji}$) and the Groot-Warren fluctuation-dissipation theorem:

$$\mathbf{F}_{ij}^C = a_{ij}(\alpha)\left(1 - \frac{r_{ij}}{r_c}\right)\hat{\mathbf{e}}_{ij}, \qquad \sigma^2 = 2\gamma k_B T, \qquad w^D(r) = \left[w^R(r)\right]^2$$

Instead of naive explicit Euler drag updates that suffer $\mathcal{O}(\gamma\Delta t)$ heating overshoot, velocities are thermostatted via exact pairwise Ornstein-Uhlenbeck (Shardlow/Serrano) relative-velocity transitions:

$$v_{\text{rel}}' = e^{-2\gamma w^D \Delta t}\,v_{\text{rel}} + \sqrt{2 k_B T\left(1 - e^{-4\gamma w^D \Delta t}\right)}\,\xi, \qquad \xi \sim \mathcal{N}(0, 1)$$

guaranteeing exact momentum conservation ($\max\|\Delta\mathbf{P}\| \sim 10^{-14}$) and accurate kinetic temperature equilibration.

### 6. SAXS/SANS, Percus-Yevick $S(q)$ & DLS CONTIN (`scattering.py`)

Normalized spherical scattering amplitude and multi-shell intensity combine with the analytical Wertheim-Thiele Percus-Yevick hard-sphere structure factor:

$$\Phi(qR) = \frac{3[\sin(qR) - qR\cos(qR)]}{(qR)^3}, \qquad S(0) = \frac{(1-\eta)^4}{(1+2\eta)^2}$$

DLS correlograms follow the Siegert relation $g^{(2)}(\tau) = 1 + \beta |g^{(1)}(\tau)|^2$, inverted via both second-order Cumulants and Tikhonov-regularized non-negative least squares (CONTIN):

$$\min_{\mathbf{w} \ge 0}\;\|\mathbf{K}\mathbf{w} - \mathbf{g}^{(1)}\|_2^2 + \lambda^2 \|\mathbf{L}\mathbf{w}\|_2^2$$

### 7. Endosomal Escape PK/PD & Gillespie SSA (`endosomal.py`)

An 8-state stiff Radau ODE tracks bare LNP $\to$ ApoE-opsonized LNP $\to$ Early Endosome $\to$ Late Endosome $\to$ Cytosolic mRNA / Lysosomal Degradation $\to$ Protein Translation & TLR3/7/8 signal with exact nucleic-acid mass conservation, paired with a 5-compartment tissue PBPK model and event-driven Gillespie SSA capturing super-Poisson burst release variance (`Fano factor > 1`).

### 8. Cold-Chain Stability, MKT & ICH Q1E (`stability.py`)

First-order Arrhenius cleavage and ester hydrolysis integrate over piecewise cold-chain excursion logs alongside Haynes Mean Kinetic Temperature (log-sum-exp stabilized):

$$T_{\text{MKT}} = \frac{\Delta H / R}{-\ln\!\left[\sum_i w_i \exp\!\left(-\frac{\Delta H}{RT_i}\right)\right]} \ge \sum_i w_i T_i$$

and Lifshitz-Slyozov-Wagner Ostwald ripening $r^3(t) = r_0^3 + K_{\text{LSW}}(T, x_{\text{PEG}})\,t$.

### 9. TFF Diafiltration, IEC 61131-3 PLC & 21 CFR Part 11 (`automation.py`)

$$C_{\text{EtOH}}(N_V) = C_0 e^{-\sigma_R N_V}, \qquad J = \min\!\left(\frac{\mathrm{TMP}}{\mu R_m},\; k_{\text{mass}}\ln\frac{C_{\text{gel}}}{C_{\text{bulk}}}\right)$$

Compiled Structured Text interlocks evaluate deterministically each scan cycle with `TON` on-delay timers, static fail-safe verification, ISA-88 transitions, and SHA-256 hash-chained + Merkle-rooted Electronic Batch Records.

### 10. NSGA-II QbD, Jansen-Sobol & Morris Screening (`optimization.py`)

Pure-NumPy NSGA-II optimizes $(x_{\text{ion}}, x_{\text{helper}}, x_{\text{PEG}}, N/P, \text{TFR}, \text{FRR})$ jointly for target diameter/PDI, encapsulation loss, and reactogenicity-penalized protein potency, complemented by Saltelli-Jansen variance-based Sobol indices:

$$S_{1,j} = 1 - \frac{\mathbb{E}[(Y_B - Y_{AB_j})^2]}{2\,\mathrm{Var}(Y)}, \qquad S_{T,j} = \frac{\mathbb{E}[(Y_A - Y_{AB_j})^2]}{2\,\mathrm{Var}(Y)}$$

---

## Subsystem Breakdown

| Module | Primary Responsibility | Key Public API |
| :--- | :--- | :--- |
| `src/micella/constants.py` | SI constants, dielectric/viscosity/density ethanol-water laws, Debye & Bjerrum lengths | `ethanol_water_viscosity`, `debye_length_m` |
| `src/micella/lipids.py` | 13-lipid clinical database, Tanford descriptors, Grahame pKa, zeta, PEG brush | `LipidSpecies`, `Formulation`, `compute_titration_curve` |
| `src/micella/thermodynamics.py` | Helfrich curvature, Gauss-Bonnet, Bragg-Williams binodal, $L_\alpha \leftrightarrow H_{\mathrm{II}}$ | `helfrich_energy_surface`, `critical_fusion_ph` |
| `src/micella/microfluidics.py` | 3D SHM / T-junction Poiseuille + vortex streamfunction + sparse upwind PDE | `MicromixerGeometry`, `simulate_micromixer` |
| `src/micella/assembly.py` | CNT nucleation, fixed-pivot PBE, DLVO/PEG arrest kernel, mRNA loading | `AssemblyParameters`, `simulate_lnp_assembly`, `sweep_peg_fraction` |
| `src/micella/coarse_grained.py` | 3D DPD engine, pairwise OU thermostat, RDF, radial profiles, pH-jump release | `DPDConfig`, `simulate_dpd_lnp` |
| `src/micella/scattering.py` | Core-shell SAXS/SANS $P(q)$, Percus-Yevick $S(q)$, DLS CONTIN, IFT, cryo-TEM | `core_shell_form_factor`, `dls_contin_nnls`, `cryo_tem_projection` |
| `src/micella/endosomal.py` | ApoE exchange, 8-state Radau trafficking ODE, PBPK, Gillespie burst escape | `simulate_delivery_pkpd`, `gillespie_endosomal_escape` |
| `src/micella/stability.py` | Arrhenius cleavage/hydrolysis, MKT excursions, freeze-thaw, LSW, ICH Q1E | `mean_kinetic_temperature_c`, `simulate_cold_chain_stability` |
| `src/micella/automation.py` | PID skid, TFF washout, IEC 61131-3 ST compiler/PLC, ISA-88, Part 11 Merkle EBR | `compile_structured_text`, `Part11Ledger`, `simulate_lnp_plant_batch` |
| `src/micella/optimization.py` | NSGA-II QbD optimizer, Jansen-Sobol, Morris screening, TRF calibration, PoS | `run_nsga2_qbd`, `jansen_sobol_sensitivity`, `design_space_pos` |
| `src/micella/benchmarks.py` | 12 quantitative conservation, analytical-limit & safety verification checks | `run_all_benchmarks` |
| `src/micella/visualizer.py` | Strict 7-bit ASCII curves, bars, heatmaps, histograms, scatter, tables, ladder | `render_curve_ascii`, `render_plc_ladder_ascii` |
| `src/micella/io_export.py` | ASCII-clean JSON and equal-length CSV telemetry exporters | `export_json`, `export_columns_csv` |
| `src/micella/cli.py` | 10-subcommand `argparse` interface (`micella` and `python -m micella.cli`) | `build_parser`, `main` |

---

## Installation

```bash
git clone https://github.com/ZengLLQ/micella.git
cd micella
pip install -e ".[dev]"
```

Requires Python `>= 3.11`, `numpy >= 1.26`, and `scipy >= 1.11`. Zero native C/CUDA toolkits or fragile binary extensions are required.

---

## CLI Reference

```bash
micella titrate   --preset Spikevax_SM102 --ionic-strength 0.15
micella mix       --mixer SHM --tfr 12 --frr 3
micella assemble  --preset Spikevax_SM102 --t-mix 3.5 --frr 3 --sweep-peg
micella dpd       --lipids 20 --water 110 --steps 90
micella scatter   --diameter 78 --pdi 0.08 --mode SAXS
micella deliver   --preset Spikevax_SM102 --dose 10 --route IM
micella plant     --batch-id LNP-2026-001 --diavolumes 8.5 [--fault-pressure] [--fault-temp]
micella optimize  --pop 14 --gens 4 --target-dz 75 --sobol
micella benchmark
micella demo
```

All four standalone example workflows run directly:

```bash
python examples/01_clinical_lnp_benchmark.py
python examples/02_microfluidic_peg_sweep.py
python examples/03_dpd_and_scattering.py
python examples/04_plant_qbd_and_part11.py
```

---

## Python SDK Walkthrough

```python
from micella import (
    AssemblyParameters,
    DeliveryParams,
    clinical_formulation_presets,
    compute_titration_curve,
    critical_fusion_ph,
    simulate_delivery_pkpd,
    simulate_lnp_assembly,
    simulate_lnp_plant_batch,
)

sm102 = clinical_formulation_presets()["Spikevax_SM102"]
tit = compute_titration_curve(sm102)
pH_hii = critical_fusion_ph(sm102)

asm = simulate_lnp_assembly(sm102, AssemblyParameters(mixing_time_ms=3.5, flow_rate_ratio=3.0))
dlv = simulate_delivery_pkpd(
    sm102,
    DeliveryParams(
        dose_ug_mrna=10.0,
        diameter_nm=asm.final_d_z_avg_nm,
        encapsulation_efficiency_pct=asm.encapsulation_efficiency_pct,
    ),
)
batch = simulate_lnp_plant_batch(
    "GMP-SM102-01",
    expected_dz_nm=asm.final_d_z_avg_nm,
    expected_pdi=asm.final_pdi,
    expected_ee_pct=asm.encapsulation_efficiency_pct,
)
print(tit["pka_apparent"], pH_hii, asm.final_d_z_avg_nm, dlv.endosomal_escape_pct, batch.final_state)
```

---

## Live Clinical Formulation Benchmark

Actual terminal output from `python examples/01_clinical_lnp_benchmark.py`:

```text
=== Clinical LNP Formulation Multi-Physics Comparison ===
+-------------------+---------+--------+---------+-------+-------+---------+---------+------+
| Preset            | pKa_app | pH_HII | D_z(nm) | EE%   | Esc%  | Liv/Spl | T90(5C) | F_kT |
+-------------------+---------+--------+---------+-------+-------+---------+---------+------+
| Onpattro_MC3      | 6.42    | 5.88   | 75.9    | 93.2% | 3.65% | 1.69    | 273d    | 377  |
| Spikevax_SM102    | 6.68    | 6.67   | 78.2    | 99.2% | 4.90% | 1.58    | 273d    | 377  |
| Comirnaty_ALC0315 | 6.13    | 6.26   | 81.6    | 99.2% | 3.82% | 1.80    | 273d    | 377  |
| C12_200_DOPE      | 5.64    | 4.95   | 60.0    | 99.2% | 1.75% | 2.13    | 273d    | 377  |
| Stealth_DSPE_PEG  | 6.70    | 6.38   | 60.8    | 99.2% | 4.15% | 0.65    | 273d    | 377  |
+-------------------+---------+--------+---------+-------+-------+---------+---------+------+
```

Notice how `Stealth_DSPE_PEG` (long-acyl `C18` PEG lipid with slow serum desorption) exhibits dramatically reduced liver-to-spleen selectivity (`0.65` vs `1.58-1.80` for `C14` PEG formulations), while `SM-102` and `ALC-0315` cluster in the clinical `78-82 nm` window with `pH_HII` positioned directly inside the early-to-late endosomal acidification transition.

---

## Verification & Conservation Benchmarks

Actual output from `micella benchmark`:

```text
=== Micella Conservation & Physics Benchmarks (12/12 PASS) ===
+-------------------------+------------------+-----------+-----------------------+--------+
| Check                   | Metric           | Measured  | Tolerance             | Status |
+-------------------------+------------------+-----------+-----------------------+--------+
| Grahame PB Inverse      | rel_err          | 1.633e-16 | < 1e-9                | PASS   |
| Gauss-Bonnet Topology   | abs_err          | 0.0013    | < 1e-2                | PASS   |
| Binodal/Spinodal Order  | x_bi_lo          | 0.0803    | < x_sp_lo < 0.5       | PASS   |
| SHM Flux Conservation   | mass_rel_err     | 2.691e-15 | < 1e-3                | PASS   |
| PBE Mass Conservation   | vol_rel_err      | 6.728e-15 | < 1e-9                | PASS   |
| PEG Arrest Monotonicity | d_ratio_0.5/4%   | 1.9816    | > 1.25 (strictly dec) | PASS   |
| DPD Momentum Drift      | max|dP|          | 2.647e-14 | < 1e-9                | PASS   |
| DPD FDT Thermostat      | |T_kin-T_tgt|    | 0.1580    | < 0.30                | PASS   |
| Percus-Yevick S(0)      | abs_err          | 1.058e-08 | < 1e-4                | PASS   |
| DLS Cumulants+CONTIN    | rel_err          | 3.553e-16 | < 0.03                | PASS   |
| PK/PD Mass Balance      | max_rel_err      | 2.970e-11 | < 1e-6                | PASS   |
| MKT+PLC+Part11 Audit    | mkt_minus_mean_C | 37.9353   | >= 0 & safe           | PASS   |
+-------------------------+------------------+-----------+-----------------------+--------+
```

Local quality gates verified: `29/29 pytest` tests passing, `flake8` clean, `mypy` clean across all 16 source modules, `compileall` clean, and all 4 standalone examples + 10 CLI subcommands verified under strict 7-bit ASCII.

---

## Sample 7-Bit ASCII Visualizations

```text
=== Analytical 2D Cryo-TEM Projection (min=0.000, max=1.000) ===
  |                             |
  |                             |
  |       -..-==+++==-..-       |
  |     .-=+*#########*+=-.     |
  |   - =+*#%%%%@@@%%%%#*+= -   |
  |   :-+*##%%@@@@@@@%%##*+-:   |
  |   =:=*##%%%@@@@@%%%##*=:=   |
  |    =.=+*##%%%%%%%##*+=.=    |
  |      - -=++*****++=- -      |
  |           -=:::=-           |
  |                             |
   +-----------------------------+  [x vs y; ramp=' .:-=+*#%@']
```

```text
=== IEC 61131-3 PLC Interlock Ladder & Part 11 EBR ===
  |--[/] P > 6.5 bar             ----(ESTOP_TRIP)--|
  |--[ ] |FRR_err| > 0.25        ----(DIVERT_VLV)--|
  |--[ ] T > 30.0 C              ----(TEMP_ALARM)--|
  |--[ ] EtOH > 0.50 %           ----(HOLD_GATE )--|
  Final ISA-88 State : ABORTED_SAFE
  Active Trips       : OVERPRESSURE_ESTOP
  Part 11 Merkle     : 8406d818de5db11d18990082baa9e83c...
```

---

## Architectural Trade-offs & Assumptions

- **Pure vectorized NumPy/SciPy over external native binaries**: All force fields, sparse PDE solves, scattering inversions, and PLC compilers run deterministically without CUDA, GROMACS, RDKit, or OpenMM wheels, ensuring fast 6/6 multi-OS CI execution.
- **Reduced coarse-grained DPD units**: `coarse_grained.py` uses canonical reduced units ($r_c = 1, m = 1, k_B T = 1$) rather than atomistic force fields so micro-vesicle pH-jump simulations complete in sub-second runtimes.
- **Steady axial marching SHM PDE**: Parabolic marching ignores axial backward diffusion, which is physically justified at high microfluidic Peclet numbers ($Pe \gg 100$).
- **Fixed-pivot PBE discretization**: Explicit CFL sub-stepping enforces strict non-negativity and exact lipid volume conservation without linear-solver overhead per time step.

## Regulatory Disclaimer & Known Limitations

- **Research & Educational Software Only**: `Micella` is a computational modeling and decision-support suite; it is **not** a validated GxP / FDA 21 CFR Part 11 production control system, nor a substitute for physical DLS/cryo-TEM/SAXS characterization, preclinical toxicology, or clinical GMP qualification.
- **Small-sample Sobol variance**: At low CLI sample budgets (`n_samples=12-14`), Jansen total-order indices ($S_T$) can exhibit Monte Carlo sampling variance slightly exceeding `1.0` (clipped to `1.15`). Increase `n_samples >= 128` for publication-grade variance decomposition.
- **Simplified cargo/lipid electrostatics**: Interfacial mRNA neutralization uses an effective surface-bound fraction (`0.22`) rather than a full 3D Poisson-Boltzmann-Flory-Huggins mesoscopic core solver.
- **IEC 61131-3 ST subset**: The built-in PLC compiler supports boolean safety-interlock conditionals (`IF ... THEN ... END_IF;`) and `TON` on-delay timers rather than the full IEC 61131-3 grammar.
- **Single-endosome independent SSA**: Burst escape treats endosomes as conditionally independent Bernoulli/SSA events without cell-cycle synchronization or endosomal fusion cascades.

See [docs/architecture.md](docs/architecture.md) for subsystem invariants and design notes.

## License

MIT License — see [LICENSE](LICENSE).
