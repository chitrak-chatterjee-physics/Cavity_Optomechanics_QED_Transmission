# Design Proposal: Cavity Optomechanics & QED Transmission Extension

> Status: **Design draft** — awaiting review before implementation.
> Builds directly on `cavity_qed_nm` and obeys [CONVENTIONS.md](../CONVENTIONS.md) ($\hbar = k_B = 1$, $[\hat{x}_j, \hat{p}_k] = i\delta_{jk}$).

## 1. Motivation & Goal
Extend the existing two-mode bosonic + structured-bath pipeline (`cavity_qed_nm`) with two focused modules that connect directly to observable **cavity optomechanics** and **circuit/cavity QED transmission spectra**:

1. `src/cavity_qed_nm/optomechanics.py` — steady-state bistability, exact linearized radiation-pressure mapping onto `SystemConfig`, and nonlinear radiation-pressure operator for MPS/TEBD.
2. `src/cavity_qed_nm/transmission.py` — Gardiner–Collett input–output scattering matrix $\mathbf{S}(\omega)$, Optomechanically Induced Transparency (OMIT), structured-bath non-Markovian self-energy $\Sigma_B(\omega)$, and Tier 2 two-time response spectra.

## 2. Physical Models & Conventions

### 2.1 Cavity Optomechanics Hamiltonian (Rotating Frame)
For an optical mode $\hat{a}$ driven at $\omega_L$ ($\Delta_0 = \omega_c - \omega_L$, drive amplitude $E$) coupled via radiation pressure $g_0$ to a mechanical mode $\hat{b}$ ($\omega_m$):

$$\hat{H}_{\text{OM}}^{\text{rot}} = \Delta_0 \hat{a}^\dagger \hat{a} + \omega_m \hat{b}^\dagger \hat{b} - g_0 \hat{a}^\dagger \hat{a} (\hat{b} + \hat{b}^\dagger) + i E (\hat{a}^\dagger - \hat{a}).$$

With cavity decay $\kappa = \kappa_1 + \kappa_2 + \kappa_{\text{int}}$ and mechanical damping $\gamma_m$, the semiclassical steady state $(\alpha_s, q_s, p_s)$ solves the cubic equation:

$$\alpha_s = \frac{E}{\kappa/2 + i\Delta}, \qquad \Delta = \Delta_0 - \frac{2 g_0^2 |\alpha_s|^2}{\omega_m}, \qquad q_s = \frac{\sqrt{2}\,g_0 |\alpha_s|^2}{\omega_m}, \qquad p_s = 0.$$

Choosing the laser phase so $\alpha_s \in \mathbb{R}_{>0}$ defines the real linearized coupling $G = g_0 \alpha_s$, giving the quadratic fluctuation Hamiltonian:

$$\hat{H}_{\text{lin}} = \Delta\,\delta\hat{a}^\dagger\delta\hat{a} + \omega_m\,\delta\hat{b}^\dagger\delta\hat{b} - G(\delta\hat{a} + \delta\hat{a}^\dagger)(\delta\hat{b} + \delta\hat{b}^\dagger).$$

**Exact reuse of existing `cavity_qed_nm` machinery:** $\hat{H}_{\text{lin}}$ maps with zero modifications onto `SystemConfig`:
- `frequencies = (Delta, omega_m)`
- `hopping = ((0.0, -G), (-G, 0.0))`
- `two_mode_squeezing = ((0.0, -G), (-G, 0.0))`
- `bath_coupling = (0.0, 1.0)` (mechanical mode in structured thermal bath) or `(c_c, c_m)`

For the **strong single-photon nonlinear regime** ($g_0 \gtrsim \kappa$), the bare term $-g_0 \hat{a}^\dagger\hat{a}(\hat{b} + \hat{b}^\dagger) = -\sqrt{2}\,g_0\,\hat{n}_a \hat{x}_b$ replaces `h_ss` on the adjacent `(s0, s1)` bond in `mps_tebd.py` — preserving the exact same 2nd-order Suzuki–Trotter geometry.

### 2.2 Input–Output Theory & Transmission Spectrum
With two optical feed ports ($\kappa_1, \kappa_2$) and internal loss ($\kappa_{\text{int}}$), input–output relations in the frequency domain ($\hat{f}[\omega] = \int e^{+i\omega t}\hat{f}(t)\,dt$) give:

$$\hat{a}_{\text{out}, j}[\omega] = \hat{a}_{\text{in}, j}[\omega] - \sqrt{\kappa_j}\,\delta\hat{a}[\omega], \qquad j \in \{1, 2\}.$$

For linearized drift matrix $\mathbf{A}_{\text{eff}} = \boldsymbol{\Omega}\mathbf{H}_R - \frac{1}{2}\operatorname{diag}(\kappa, \kappa, \gamma_m, \gamma_m)$ (or with structured mechanical bath self-energy $\Sigma_B(\omega)$):

$$\boldsymbol{\chi}_R(\omega) = (-i\omega\mathbf{I}_4 - \mathbf{A}_{\text{eff}})^{-1}, \qquad S_{21}^{\text{probe}}(\omega) = -\sqrt{\kappa_1\kappa_2}\,\chi_{aa}(\omega).$$

In the Markovian red-detuned limit ($\Delta \approx \omega_m$), the analytical OMIT formula provides an exact benchmark:

$$S_{21}(\omega) = \frac{-\sqrt{\kappa_1\kappa_2}}{\kappa/2 - i(\omega - \Delta) + \dfrac{G^2}{\gamma_m/2 - i(\omega - \omega_m)}}.$$

*(Note: include the counter-rotating Stokes pole $\frac{1}{\gamma_m/2 + i(\omega + \omega_m)}$ when comparing against the full non-RWA quadrature susceptibility $\boldsymbol{\chi}_R(\omega)$.)*

### 2.3 Structured-Bath Self-Energy & Non-Markovian Sidebands
Replacing constant $\gamma_m/2$ on the mechanical mode with the exact one-sided bath susceptibility from $J(\omega)$:

$$\Sigma_B(\omega) = \mathcal{P}\!\int_0^{\omega_{\max}} d\omega'\,\frac{J(\omega')}{\omega - \omega'} - i\pi J(\omega)$$

(using the quadrature-coupling normalization matching `CONVENTIONS.md`) introduces frequency-dependent optical-spring shifts and non-Lorentzian sidebands in $T(\omega) = |S_{21}(\omega)|^2$, directly linking the Wigner divisibility witness $\lambda_{\min}(\mathbf{Y}_t)$ to measurable transmission lineshapes.

### 2.4 Tier 2 Nonlinear / Non-Gaussian Transmission
Two complementary options for Kerr-cavity / single-photon optomechanics in `mps_tebd.py`:
1. **Weak-probe linear response:** add a tiny coherent probe $i\epsilon_p(\hat{a}^\dagger e^{-i\omega_p t} - \text{h.c.})$ and extract $S_{21}(\omega_p)$ from the steady-state oscillation amplitude of $\langle \hat{a}(t)\rangle$.
2. **Two-time correlation spectrum (quantum regression / exact MPS):** compute $g^{(1)}(\tau) = \langle \hat{a}^\dagger(t_0 + \tau)\hat{a}(t_0)\rangle$ by applying $\hat{a}$ to the MPS at $t_0$ and overlapping against the evolved state, then FFT to obtain emission/transmission spectra.

## 3. Proposed Module Layout & Verification Plan

| File | Responsibility | Key Invariants / Tests |
|---|---|---|
| `src/cavity_qed_nm/optomechanics.py` | `OptomechanicsConfig`, `find_steady_states()` (all real roots + bistability flag), `linearized_system_config()`, `routh_hurwitz_stable()`, `radiation_pressure_pair_hamiltonian()` | Cubic residual $< 10^{-12}$; bistability branch count (1 vs. 3 roots); stability boundary matches eigenvalues of $\mathbf{A}_{\text{eff}}$; $\hat{H}_{\text{lin}}$ reproduces exact $-G(\delta a + \delta a^\dagger)(\delta b + \delta b^\dagger)$ |
| `src/cavity_qed_nm/transmission.py` | `scattering_matrix()`, `transmission_spectrum()`, `bath_self_energy()`, `omit_analytic_transmission()`, `mps_emission_spectrum()` | Unitarity $|S_{11}|^2 + |S_{21}|^2 = 1$ for $\kappa_{\text{int}} = 0$; bare Lorentzian limit ($G=0$); exact OMIT transparency dip at $\omega = \omega_m$; Kramers–Kronig consistency of $\Sigma_B(\omega)$ |
| `configs/optomechanics_omit.yaml` | Red-detuned resolved-sideband OMIT preset | Loaded cleanly by `load_config` |
| `configs/optomechanics_non_markovian.yaml` | Strong mechanical non-Markovianity + single-photon Kerr/OM preset | Cross-validates Tier 1 vs. Tier 2 at $g_0/\kappa \ll 1$ |

## 4. Open Decisions to Confirm Before Implementing
1. **Optical bath model:** keep optical ports ($\kappa_1, \kappa_2$) Markovian input–output while the *mechanical* bath is structured Ohmic/TEDOPA (standard experimental regime), or also allow structured optical waveguides?
2. **Default nonlinear model:** prioritize **single-photon radiation pressure** ($-g_0 \hat{a}^\dagger\hat{a}(\hat{b}+\hat{b}^\dagger)$) or **driven Kerr-cavity QED transmission** ($\chi \hat{a}^{\dagger 2}\hat{a}^2 + iE(\hat{a}^\dagger - \hat{a})$) first (or both)?
3. **Stability handling:** for blue-detuned parametric driving ($\Delta < 0$), return an explicit stability flag + growth rate from Routh–Hurwitz rather than silently computing an invalid steady-state spectrum?
