# Cavity Optomechanics & QED Non-Markovian Bosonic Dynamics

A two-tier theoretical and computational pipeline for a general two-mode ($N=2$) bosonic dimer (with/without Kerr nonlinearity) coupled to a structured bosonic thermal bath that studies : The phase-space Gaussian / TCL2 benchmarks with Wigner stochastic vs. quantum CP-divisibility witnesses and finite-temperature thermofield-purified TEDOPA mapped to 1D MPS/TEBD time evolution.

![CI](https://github.com/chitrak-chatterjee-physics/Cavity_Optomechanics_QED_Transmission/actions/workflows/ci.yml/badge.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

![Summary of Wigner negativity, divisibility witnesses, and system-bath entanglement entropy](assets/summary.png)

## Physical problem
We study $N$ coupled bosonic modes, $N=2$ by default, of frequencies $\omega_j$, hopping $J_{jk}$, single-mode squeezing $g_j$, two-mode squeezing $\lambda_{jk}$, and optional normal-ordered Kerr nonlinearity $\chi_j$, modelled by the hamiltonian:

$$\hat{H}_S = \sum_{j=1}^N \omega_j \hat{a}_j^\dagger \hat{a}_j + \sum_{j<k} J_{jk}(\hat{a}_j^\dagger \hat{a}_k + \hat{a}_k^\dagger \hat{a}_j) + \sum_{j=1}^N \frac{g_j}{2}(\hat{a}_j^2 + \hat{a}_j^{\dagger 2}) + \sum_{j<k} \lambda_{jk}(\hat{a}_j \hat{a}_k + \hat{a}_j^\dagger \hat{a}_k^\dagger) + \sum_{j=1}^N \frac{\chi_j}{2}\hat{a}_j^\dagger \hat{a}_j^\dagger \hat{a}_j \hat{a}_j$$

The system is linearly coupled to a bosonic bath via $\hat{A}_S = \sum_j c_j \hat{x}_j$ with Ohmic-family spectral density:

$$J(\omega) = \alpha\,\omega\left(\frac{\omega}{\omega_c}\right)^{s-1} e^{-\omega/\omega_c}, \qquad \omega \in [0, \omega_{\max}].$$

- **Tier 1 (Gaussian benchmark, $\chi_j = 0$):** exact normal-mode symplectic evolution and second-order time-convolutionless (TCL2 / Hu–Paz–Zhang) equations for $(\mathbf{d}(t), \boldsymbol{\sigma}(t))$, diagnosing Wigner stochastic divisibility ($\mathbf{Y}_t \ge 0$) vs. quantum CP-divisibility ($\mathbf{Y}_t + \frac{i}{2}(\boldsymbol{\Omega} - \mathbf{X}_t\boldsymbol{\Omega}\mathbf{X}_t^T) \ge 0$).
- **Tier 2 (Non-Gaussian & strong non-Markovian regime):** finite-temperature thermofield purification (ref. de Vega & Bañuls, *PRL* 2015) with effective densities $J_1(\omega)=J(\omega)[1+n(\omega)]$ and $J_2(\omega)=J(\omega)n(\omega)$, mapped via discretized Stieltjes/TEDOPA onto 1D tight-binding chains and evolved as a pure-state MPS with 2nd-order Suzuki–Trotter TEBD.

All conventions ($\hbar = k_B = 1$....) live in [CONVENTIONS.md](CONVENTIONS.md).

## Engineering and validation
Verified by `pytest -v --cov=src` (see `tests/`):
- Canonical symplectic algebra, Robertson–Schrödinger uncertainty ($\boldsymbol{\sigma} + \frac{i}{2}\boldsymbol{\Omega} \ge 0$), and analytic TMSV logarithmic negativity ($E_{\mathcal{N}} = 2r/\ln 2$).
- Exact closed beam-splitter dynamics and weak-coupling TCL2 convergence toward the exact normal-mode Gaussian trajectory.
- Analytic Markovian Lindblad divisibility limits and non-Markovian Wigner divisibility violation for a structured Ohmic bath.
- TEDOPA Jacobi-matrix spectral moments matching $\int \omega^k J_\nu(\omega)\,d\omega$ ($k=0\dots 6$) for $T=0$ and $T>0$ (Ohmic and super-Ohmic).
- 2nd-order Suzuki–Trotter TEBD convergence across three step sizes (`dt`, `dt/2`, `dt/4`).
- Tier 2 thermofield-TEDOPA-MPS cross-validated against Tier 1 exact Gaussian benchmarks at $T=0$ and $T>0$ for both single-mode and symmetric two-mode bath coupling.
- Displaced-parity Wigner function verified against a brute-force `expm` oracle to `1e-12`, analytic Gaussian Wigner profiles, Fock $|1\rangle$ negativity, and Kerr-induced Wigner negativity.

## Quickstart : To Run this on one's own machine

```bash
pip install -e ".[dev]"
pytest -v
```

Run the two-tier pipeline from Python using [configs/default.yaml](configs/default.yaml) or [configs/non_markovian_kerr.yaml](configs/non_markovian_kerr.yaml):

```python
from cavity_qed_nm import load_config, run_pipeline
from cavity_qed_nm.plotting import plot_benchmark_and_witnesses

cfg = load_config("configs/non_markovian_kerr.yaml")
result = run_pipeline(cfg)
plot_benchmark_and_witnesses(result, save_path="assets/summary.png")
```

## Layout
- `src/cavity_qed_nm/` — `constants.py`, `config.py`, `model.py`, `gaussian.py`, `divisibility.py`, `tedopa.py`, `mps_tebd.py`, `observables.py`, `pipeline.py`, `plotting.py`
- `tests/` — invariant, oracle, convergence, and cross-validation tests
- `configs/` — YAML parameter files (`default.yaml`, `non_markovian_kerr.yaml`)
- `notebooks/` — exploratory analysis and figure generation
- `assets/` — summary figures

## Roadmap
- Future extension: cavity optomechanics radiation-pressure coupling and QED transmission spectrum modules built on top of `cavity_qed_nm`.

## Coding Assistance 
The author used Gemini Helium for coding assistance.

## Citation and license
See [CITATION.cff](CITATION.cff). 
The project is licensed under the MIT license. See [LICENSE](LICENSE) for further details.
