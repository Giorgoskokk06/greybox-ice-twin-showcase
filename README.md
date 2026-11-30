# greybox-ice-twin-showcase

**Pure-Python Mathematical Core for Physics-Informed Reciprocating Engine Diagnostics**

![Release](https://img.shields.io/badge/Release-v0.1.1-1e3a5f?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-26%2F26_Passing-0f766e?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.11_%7C_3.12-334155?style=flat-square)
![Runtime](https://img.shields.io/badge/Runtime-NumPy_%C2%B7_Pydantic_%C2%B7_PyYAML-475569?style=flat-square)
![Contract](https://img.shields.io/badge/Contract-ISO_19848_%2F_SFI_601-1e40af?style=flat-square)
![License](https://img.shields.io/badge/License-PolyForm--NC_1.0.0-334155?style=flat-square)

Reciprocating engines suffer a structural diagnostic blind spot between late threshold alarms and brittle data-driven detectors. Standard Diagnostic Trouble Codes (DTCs) trigger only after severe mechanical drift, misfire saturation, or forced derates, whereas unconstrained black-box surrogates silently absorb slow leaks and injector fouling into learned weights during single-asset retraining and extrapolate erratically under ambient or load shifts.

`greybox-ice-twin-showcase` provides the self-contained, CPU-only pure-Python mathematical core (`numpy`, `pydantic`, `pyyaml`) resolving both failure modes. It pairs a single zero-branching **ISO 19848:2018 / SFI 601** 0D Mean-Value Engine Model (MVEM) across automotive (`BMW N42B20A`) and marine (`MAN B&W 6S50ME-C9.7-TII`) plants, an $\mathcal{O}(Nr)$ orthogonal fault-subspace projector ($`\mathbf{P}_{\mathcal{F}^\perp}`$) that prevents fault masking, and a `12×8` multi-regime SVD observability gate for deterministic 8-fault disambiguation (`FM-01`..`FM-08`) with zero GPU or vehicle-bus dependencies.

[Architecture](#architecture) · [Methodology](#methodology) · [Verification](#verification) · [Maritime Transfer](#maritime-transfer) · [Quickstart](#quickstart) · [Citation & License](#citation--license)

---

## Architecture

<p align="center">
  <img src="docs/assets/showcase_architecture.svg" alt="greybox-ice-twin-showcase 4-Stage Pure-Python Architecture" width="100%" />
</p>

<p align="center"><em>Figure 1. Four-stage pure-Python signal flow from bundled ISO 19848 YAML schemas and Pydantic v2 SI contracts through the zero-branching 0D MVEM kernel, O(Nr) orthogonal projection, and 8/8 full-rank fault isolation.</em></p>

| Paradigm | Detection Horizon | Slow-Drift Masking | Fault Isolation | Physical Auditability |
| :--- | :--- | :--- | :--- | :--- |
| **Threshold DTCs** | Late (triggers after hard lambda, misfire, or thermal limits) | None, but wide deadbands hide incipient faults | Ambiguous; couples air, fuel, and sensor shifts | Low (binary trip flags without state estimates) |
| **Unconstrained Black-Box ML** | Early on stationary data; brittle under load/ambient shifts | High; retraining absorbs gradual leaks into weights | Poor; lacks structural identifiability guarantees | Opaque; no verified SFI or physical causal map |
| **Orthogonal Grey-Box Core** | Immediate residual preservation (`100%` fault energy) | Eliminated via projection onto $`\mathcal{F}^\perp`$ | Rank `8/8` ($`\kappa(\tilde{\mathbf{H}}) = 6.413`$) across `FM-01`..`FM-08` | Full; bound to ISO 19848 URIs & SFI Group 601 |

---

## Methodology

### 1. Polymorphic 0D MVEM & ISO 19848 Sub-Models

[`AbstractReciprocatingTwin`](src/greybox_showcase/iso19848_twin.py) executes four coupled cycle-averaged **0D lumped-parameter** sub-models without conditional branching on engine make, cylinder count, or stroke cycle. Input frames and plant schemas are validated by Pydantic v2 (`ISO19848TelemetryFrame`, `ReciprocatingPlantConfig`) with explicit optional-sensor contracts (`has_fuel_rail_pressure_sensor`):

- **Breathing & Trapped Charge (`SFI 601.11`):** Combines a $C^\infty$ softplus-regularized Saint-Venant and Wantzel orifice nozzle ($`\Pi_{\mathrm{crit}} = 0.5283`$, $`\epsilon_\Pi = 10^{-3}`$) with cycle-averaged trapped ingestion via a $p$-norm series conductance blend ($`k_p = 6.0`$).
- **Stoichiometric / SFOC Balance (`SFI 601.21`):** Decomposes fuel residuals across orifice leakage ($`\dot{m}_{\mathrm{leak}} \propto \sqrt{\lvert\Delta P\rvert}`$), rail-pressure droop, and per-cylinder roughness bias. Accounts for the `BMW N42B20A` uninstrumented `3.5 bar` boot-referenced returnless FPR (`+6.15%` throttled shift) versus the `800 bar` common rail on the `MAN B&W 6S50ME-C`.
- **Firing-Order IAS Harmonics (`SFI 601.31`):** Permutes cylinder angular acceleration spread $`\Delta\omega_k`$ along firing order into discrete Fourier harmonics ($`0.5`$-order, $`1.0`$-order, and firing pulsation) under Gate 4 bounds (`0.8 rad/s²` automotive vs. `0.25 rad/s²` marine).
- **Two-Node Thermal Balance (`SFI 601.41`):** Tracks coolant and oil enthalpy nodes through clean conductances scaled by online fouling factors $`\theta_{\mathrm{foul}} = (UA)_{\mathrm{act}} / (UA)_{\mathrm{clean}}`$, raising a fouling alert below `0.65`.

### 2. $\mathcal{O}(Nr)$ Orthogonal Fault-Subspace Projection

Training an unconstrained polynomial or ML surrogate directly on raw airflow residuals allows slow unmetered leaks or sensor drift to be absorbed into the learned weights. [`FaultSubspaceProjector`](src/greybox_showcase/orthogonal_projector.py) prevents fault masking by construction using a 3D physical fault basis $`\mathbf{F}`$, column-normalized twice-iterated reduced QR factorization ($`\mathbf{Q}_F \in \mathbb{R}^{N \times r}`$, $`r \le 3`$), and $`\mathcal{O}(Nr)`$ matrix-free projection:

```math
\begin{aligned}
r_{\mathrm{raw}}(t) &= \dot{m}_{\mathrm{meas}}(t) - \dot{m}_{\mathrm{calc}}(t), \qquad
\mathbf{F} = \left[\mathbf{1},\; \dot{\mathbf{m}}_{\mathrm{calc}},\; \sqrt{\frac{\max(\Delta \mathbf{P}, 0)}{P_{\mathrm{ref}}}}\right] \in \mathbb{R}^{N \times 3} \\[4pt]
\mathbf{P}_{\mathcal{F}^\perp} &= \mathbf{I}_N - \mathbf{Q}_F \mathbf{Q}_F^\top, \qquad
\mathbf{g}_\perp(\mathbf{x}) = \mathbf{\Phi}(\mathbf{x})\mathbf{w} - \mathbf{f}(\mathbf{x})^\top (\mathbf{F}^+ \mathbf{\Phi}\mathbf{w}), \qquad
\lVert\mathbf{P}_{\mathcal{F}} \mathbf{g}_\perp\rVert_2 < 10^{-10}
\end{aligned}
```

with $`P_{\mathrm{ref}} = 50{,}000\,\mathrm{Pa}`$. At inference, [`OrthogonalPolySurrogate`](src/greybox_showcase/orthogonal_projector.py) strips the least-squares fault readout $`\mathbf{f}(\mathbf{x})^\top \mathbf{c}`$, guaranteeing zero energy in $`\mathcal{F}`$ (measured $`4.94 \times 10^{-20}`$) and `100%` preservation of linear fault signatures.

### 3. Multi-Regime Observability & 8-Fault Disambiguation

Single-regime Valvetronic idle (`700 RPM`, `0.35 mm`, `50 mbar`) leaves the 8-fault Jacobian rank-deficient ($`\mathrm{rank} = 4/8`$, $`\kappa = \infty`$). Stacking four excitation regimes (`KOEO`, `VALVETRONIC_50MBAR`, `ACTIVE_THROTTLED_500MBAR`, `COLD_WARMUP`) in [`observability.py`](src/greybox_showcase/observability.py) yields a `12×8` analytical Jacobian $`\mathbf{H}`$ matching central finite differences ($`\max\lvert\mathbf{J}_{\mathrm{fd}} - \mathbf{H}\rvert = 0.00`$) and restoring full column rank (`rank = 8/8`, $`\kappa(\tilde{\mathbf{H}}) = 6.4131 < 50.0`$). [`FaultIsolationEngine`](src/greybox_showcase/observability.py) then separates all eight canonical faults deterministically:

| ID | Fault Mode | SFI | Symmetry | Separating Physical Criterion |
| :---: | :--- | :---: | :---: | :--- |
| **FM-01** | Unmetered air / CCV leak | `601.11` | Symmetric | Vacuum switch `50 → 500 mbar` scales leak by $`\sqrt{10} \approx 3.162\times`$ |
| **FM-02** | MAF gain drift | `601.11` | Symmetric | Constant $`r_{\mathrm{MAF}} / \dot{m}_{\mathrm{calc}}`$, invariant (`1.00×`) to `50 → 500 mbar` switch |
| **FM-03** | MAF zero-offset drift | `601.11` | Symmetric | Fails KOEO gate: $`V_{\mathrm{HFM}} \notin [0.97, 1.03]\,\mathrm{V}`$ or MAF $`> 0.5\,\mathrm{kg/h}`$ |
| **FM-04** | Fuel pressure droop | `601.21` | Symmetric | $`r_{\mathrm{MAF}} \approx 0`$ while symmetric trim rises with fuel demand |
| **FM-05** | Single-injector fouling | `601.21` | Asymmetric | Bank split (`> 3%`) and roughness persist at `9.7 mm` lift |
| **FM-06** | Valvetronic lever wear | `601.11` | Asymmetric | Micro-lift roughness (`> 0.8 rad/s²` at `0.35 mm`) vanishes at `9.7 mm` |
| **FM-07** | Sticky VANOS solenoid | `601.11` | Symmetric | Error `> 0.8 °CRK` or slew `< 80 °CRK/s` at $`T_{\mathrm{oil}} \ge 80^\circ\mathrm{C}`$ |
| **FM-08** | Thermostat vs. fouling | `601.41` | None | Stuck thermostat tracks coolant at `PWM = 0`; fouling hits $`\theta_{\mathrm{rad}} < 0.65`$ |

---

## Verification

<p align="center">
  <img src="docs/assets/showcase_verification.svg" alt="greybox-ice-twin-showcase Verification Figure" width="100%" />
</p>

<p align="center"><em>Figure 2. Reproducible benchmark verification generated directly from <code>src/greybox_showcase/</code> via <code>scripts/generate_showcase_figures.py</code>. <b>(a)</b> <code>OrthogonalPolySurrogate</code> (<code>||P_F g_⊥||₂ = 8.20e-20</code>) preserves a 5% unmetered intake leak (<code>FM-01</code>, <code>-1.2 kg/h</code>) absorbed by an unconstrained polynomial surrogate. <b>(b)</b> Normalized singular values comparing single-regime idle (<code>rank = 4/8</code>, <code>σ₅..σ₈ = 0</code>) against 4-regime excitation (<code>rank = 8/8</code>, <code>κ(H̃) = 6.413 &lt; 50</code>, <code>σ₈/σ₁ = 0.156</code>). <b>(c)</b> Deterministic excitation ratios separating <code>FM-01</code> (<code>3.16×</code>), <code>FM-02</code> (<code>1.00×</code>), and <code>FM-06</code> (<code>0.07×</code>), paired with ISO 19848 dimensionless parity (<code>0.905</code> composite score).</em></p>

All checks execute deterministically on CPU in `< 1 s` via `pytest -v` and `python3 scripts/run_showcase_demo.py`:

| Verification Metric | Verified Result | Gate / Reference | Source Module |
| :--- | :--- | :--- | :--- |
| **Unit, Parity & Packaging Suite** | `26 / 26` passing (`0.62 s`) | `0` failures, `0` skips | [`tests/`](tests/) |
| **ISO 19848 Transferability Score** | `0.905` (`BMW N42B20A ↔ MAN B&W 6S50ME-C`) | `>= 0.85` structural parity | [`iso19848_twin.py`](src/greybox_showcase/iso19848_twin.py) |
| **4-Regime Jacobian Observability** | `rank = 8/8`, $`\kappa(\tilde{\mathbf{H}}) = 6.4131`$ | `rank = 8/8`, $`\kappa < 50.0`$ | [`observability.py`](src/greybox_showcase/observability.py) |
| **Finite-Difference Jacobian Parity** | $`\max\lvert\mathbf{J}_{\mathrm{fd}} - \mathbf{H}\rvert = 0.00\text{e}+00`$ | Exact analytical match | [`observability.py`](src/greybox_showcase/observability.py) |
| **Projector Idempotence Error** | $`\lVert\mathbf{P}^2 - \mathbf{P}\rVert_F = 6.56\text{e}-15`$ | `< 1.0e-12` | [`orthogonal_projector.py`](src/greybox_showcase/orthogonal_projector.py) |
| **Projector Orthogonality Error** | $`\lVert\mathbf{P}\mathbf{F}\rVert_F = 6.28\text{e}-15`$ | `< 1.0e-12` | [`orthogonal_projector.py`](src/greybox_showcase/orthogonal_projector.py) |
| **Surrogate Fault-Subspace Norm** | $`\lVert\mathbf{P}_{\mathcal{F}}\mathbf{g}_\perp\rVert_2 = 4.94\text{e}-20`$ | `< 1.0e-10` | [`orthogonal_projector.py`](src/greybox_showcase/orthogonal_projector.py) |

---

## Maritime Transfer

YAML plant schemas isolate geometry, thermal capacitances, and sensor contracts so the same `AbstractReciprocatingTwin` kernel runs unchanged across three orders of magnitude in displacement (`1.995 L` vs. `2,356.2 L`):

| Sub-Model | SFI Code | BMW N42B20A (4-Stroke Otto) | MAN B&W 6S50ME-C9.7-TII (2-Stroke Diesel) |
| :--- | :---: | :--- | :--- |
| **Air path & trapping** | `601.11` | Valvetronic lift (`0.3–9.7 mm`) + Double VANOS | Hydraulic VVA (`5.0–120.0 mm`) + scavenge ports (`320 kPa`) |
| **Stoichiometric / SFOC** | `601.21` | Mechanical `3.5 bar` boot-ref FPR (`has_fuel_rail_pressure_sensor: false`) | `800 bar` common rail (`has_fuel_rail_pressure_sensor: true`) |
| **Crankshaft harmonics** | `601.31` | 60-2 target wheel, firing `[1, 3, 4, 2]`, Gate 4 `< 0.8 rad/s²` | Torsional pickup, firing `[1, 5, 3, 4, 2, 6]`, Gate 4 `< 0.25 rad/s²` |
| **Thermal & fouling** | `601.41` | 2-node block/oil (`92 kJ/K`, `18.5 kJ/K`) | Jacket water + plate cooler (`4.8 MJ/K`, `1.9 MJ/K`) |

Full dimensionless Mach, Strouhal, cooling-timescale, and ISO 19848 channel-URI mappings appear in [`docs/MARITIME_TRANSFERABILITY_ISO19848.md`](docs/MARITIME_TRANSFERABILITY_ISO19848.md).

---

## Quickstart

```bash
git clone https://github.com/Giorgoskokk06/greybox-ice-twin-showcase.git
cd greybox-ice-twin-showcase

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest -v
python3 scripts/run_showcase_demo.py
```

<details>
<summary><strong>Repository Layout</strong></summary>

```text
greybox-ice-twin-showcase/
├── CITATION.cff                             # CFF 1.2.0 metadata (version: 0.1.1)
├── LICENSE                                  # PolyForm Noncommercial License 1.0.0
├── NOTICE                                   # Trademark and scope notices
├── pyproject.toml                           # Pure-Python runtime: numpy, pydantic, pyyaml
├── config/
│   ├── bmw_n42b20a.yaml                     # ISO 19848 automotive plant schema
│   ├── maritime_man_bw_6s50me_c.yaml        # ISO 19848 marine propulsion schema
│   └── fault_isolation_matrix.yaml          # 8-fault residual & SFI 601 matrix
├── docs/
│   ├── assets/                              # Vector figures (showcase_architecture.svg, showcase_verification.svg)
│   └── MARITIME_TRANSFERABILITY_ISO19848.md # Dimensionless similarity & ISO 19848 whitepaper
├── scripts/
│   ├── run_showcase_demo.py                 # Deterministic CLI & --json verification demo
│   └── generate_showcase_figures.py         # Optional Matplotlib SVG figure generator
├── src/greybox_showcase/
│   ├── __init__.py
│   ├── _configs/                            # Bundled YAML resources for wheel distributions
│   ├── iso19848_twin.py                     # Polymorphic 4-submodel 0D MVEM twin
│   ├── orthogonal_projector.py              # Reorthogonalized QR projector P_{F^perp} & surrogate
│   └── observability.py                     # 12x8 Jacobian, SVD rank gate, FaultIsolationEngine
└── tests/                                   # 26 unit, Jacobian parity, packaging & CLI tests
```

</details>

---

## Citation & License

**Author:** Giorgos Kokkaliaris — Department of Mechanical Engineering, University of West Attica (UNIWA). Citation metadata is maintained in [`CITATION.cff`](CITATION.cff) (`version: 0.1.1`).

This software is released under the **[PolyForm Noncommercial License 1.0.0](LICENSE)** (see [`NOTICE`](NOTICE) for trademark disclaimers). Academic research, university evaluation, and personal educational or portfolio execution are permitted; commercial usage requires a separate written license from the author.
