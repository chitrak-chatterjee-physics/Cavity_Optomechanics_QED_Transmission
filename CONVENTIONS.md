# Physics & Mathematical Conventions

> Single source of truth for this repository. Do not mix conventions across modules.

## 1. Unit System
- **Internal Computation Units:** Natural units ($\hbar = k_B = 1$). Frequencies, energies, temperatures, and inverse times all share the same dimensionless unit set by the reference cavity frequency $\omega_0 = 1$ (unless overridden in config).
- **I/O & Config Units:** All parameters in `configs/*.yaml` are in these internal dimensionless units ($\hbar = k_B = 1$).

## 2. Mode, Quadrature & Symplectic Conventions
- **System Modes:** $N$ coupled bosonic modes (default $N = 2$ for the general two-mode Gaussian system).
- **Canonical Commutation Relations:** $[\hat{a}_j, \hat{a}_k^\dagger] = \delta_{jk}$, $[\hat{a}_j, \hat{a}_k] = 0$.
- **Quadrature Ordering:**
  $$\hat{\mathbf{R}} = (\hat{x}_1, \hat{p}_1, \dots, \hat{x}_N, \hat{p}_N)^T$$
  with
  $$\hat{x}_j = \frac{\hat{a}_j + \hat{a}_j^\dagger}{\sqrt{2}}, \qquad \hat{p}_j = -i\frac{\hat{a}_j - \hat{a}_j^\dagger}{\sqrt{2}}, \qquad [\hat{x}_j, \hat{p}_k] = i\delta_{jk}.$$
- **Symplectic Form:** $[\hat{R}_j, \hat{R}_k] = i\Omega_{jk}$ with
  $$\boldsymbol{\Omega} = \bigoplus_{j=1}^N \begin{pmatrix} 0 & 1 \\ -1 & 0 \end{pmatrix}.$$
- **Gaussian Moments:**
  $$d_j(t) = \langle \hat{R}_j \rangle, \qquad \sigma_{jk}(t) = \frac{1}{2}\langle \{\hat{R}_j - d_j, \hat{R}_k - d_k\} \rangle.$$
  In this convention, the vacuum state has $\boldsymbol{\sigma}_{\text{vac}} = \frac{1}{2}\mathbf{I}_{2N}$, and the Robertson–Schrödinger uncertainty relation is $\boldsymbol{\sigma} + \frac{i}{2}\boldsymbol{\Omega} \ge 0$.
- **Wigner Function Normalization:**
  - In quadrature coordinates $\mathbf{r} = (x_1, p_1, \dots, x_N, p_N)^T$:
    $$W(\mathbf{r}, t) = \frac{\exp\!\left[-\frac{1}{2}(\mathbf{r} - \mathbf{d}(t))^T \boldsymbol{\sigma}(t)^{-1} (\mathbf{r} - \mathbf{d}(t))\right]}{(2\pi)^N \sqrt{\det\boldsymbol{\sigma}(t)}}, \qquad \int W(\mathbf{r}, t)\,d^{2N}r = 1.$$
  - Single-mode displaced parity representation with $\alpha = (x + ip)/\sqrt{2}$ ($d^2\alpha = \frac{1}{2}\,dx\,dp$):
    $$W(x, p, t) = \frac{1}{\pi}\operatorname{Tr}\!\left[\hat{\rho}_S(t)\,\hat{D}(\alpha)(-1)^{\hat{a}^\dagger \hat{a}}\hat{D}^\dagger(\alpha)\right] = \frac{1}{2} W_\alpha(\alpha, t),$$
    where $W_\alpha(\alpha, t) = \frac{2}{\pi}\operatorname{Tr}[\dots]$ integrates to $1$ over $d^2\alpha$.
- **Divisibility Witnesses (Infinitesimal Map $\boldsymbol{\sigma}(t+\Delta t) = \mathbf{X}_t \boldsymbol{\sigma}(t)\mathbf{X}_t^T + \mathbf{Y}_t$):**
  - Classical **Wigner stochastic divisibility:** $\mathbf{Y}_t \ge 0$ ($\lambda_{\min}(\mathbf{Y}_t) \ge 0$).
  - Quantum **CP-divisibility:** $\mathbf{Y}_t + \frac{i}{2}(\boldsymbol{\Omega} - \mathbf{X}_t\boldsymbol{\Omega}\mathbf{X}_t^T) \ge 0$.
  - Generator form for $\dot{\boldsymbol{\sigma}} = \mathbf{A}(t)\boldsymbol{\sigma} + \boldsymbol{\sigma}\mathbf{A}(t)^T + \mathbf{D}(t)$: $\mathbf{X}_t = \mathbf{I} + \mathbf{A}(t)\Delta t + O(\Delta t^2)$, $\mathbf{Y}_t = \mathbf{D}(t)\Delta t + O(\Delta t^2)$, and the CP-divisibility rate matrix is $\mathbf{C}_{\text{CP}}(t) = \mathbf{D}(t) - \frac{i}{2}(\mathbf{A}(t)\boldsymbol{\Omega} + \boldsymbol{\Omega}\mathbf{A}(t)^T)$.

## 3. Hamiltonian, Bath & Time-Evolution Conventions
- **Time-Evolution Operator:** $\hat{U}(dt) = \exp(-i\hat{H}\,dt)$ ($\hbar = 1$).
- **System Hamiltonian (General $N$-mode, default $N = 2$):**
  $$\hat{H}_S = \sum_{j=1}^N \omega_j \hat{a}_j^\dagger \hat{a}_j + \sum_{j < k} J_{jk}(\hat{a}_j^\dagger \hat{a}_k + \hat{a}_k^\dagger \hat{a}_j) + \sum_{j=1}^N \frac{g_j}{2}(\hat{a}_j^2 + \hat{a}_j^{\dagger 2}) + \sum_{j < k} \lambda_{jk}(\hat{a}_j \hat{a}_k + \hat{a}_j^\dagger \hat{a}_k^\dagger) + \sum_{j=1}^N \frac{\chi_j}{2}\hat{a}_j^\dagger \hat{a}_j^\dagger \hat{a}_j \hat{a}_j.$$
  Quadratic terms satisfy $\hat{H}_{\text{quad}} = \frac{1}{2}\hat{\mathbf{R}}^T \mathbf{H}_R \hat{\mathbf{R}} + \text{const}$, giving $\mathbf{A}_S = \boldsymbol{\Omega}\mathbf{H}_R$.
- **Bath & Linear Coupling:**
  $$\hat{H}_B = \int_0^{\omega_{\max}} d\omega\,\omega\,\hat{b}_\omega^\dagger \hat{b}_\omega, \qquad \hat{H}_{\text{int}} = \hat{A}_S \otimes \int_0^{\omega_{\max}} d\omega\,\sqrt{J(\omega)}(\hat{b}_\omega + \hat{b}_\omega^\dagger),$$
  with $\hat{A}_S = \sum_{j=1}^N c_j \hat{x}_j = \mathbf{c}_R^T \hat{\mathbf{R}}$ and Ohmic-family spectral density
  $$J(\omega) = \alpha\,\omega\left(\frac{\omega}{\omega_c}\right)^{s-1} e^{-\omega/\omega_c}, \qquad \omega \in [0, \omega_{\max}].$$
- **Thermofield Effective Spectral Densities (de Vega & Bañuls, PRL 2015):**
  $$J_1(\omega) = J(\omega)[1 + n(\omega)], \qquad J_2(\omega) = J(\omega)\,n(\omega), \qquad n(\omega) = \frac{1}{e^{\beta\omega} - 1}, \qquad \beta = \frac{1}{T}.$$
  Because $\hat{H}_{\text{aux}} = -\int_0^{\omega_{\max}} d\omega\,\omega\,\hat{d}_\omega^\dagger \hat{d}_\omega$, Chain 1 enters $\hat{H}_{\text{tot}}$ with $+\alpha_n^{(1)}, +t_n^{(1)}$ and Chain 2 enters with $-\alpha_n^{(2)}, -t_n^{(2)}$; both couple via $+\kappa_0^{(\nu)}\hat{A}_S(\hat{c}_{0,\nu} + \hat{c}_{0,\nu}^\dagger)$.
- **Grid Indexing:** Always pass `indexing="ij"` explicitly to `np.meshgrid`.
- **Phase-Space Integration:** Quadrature integrals over $(x, p)$ use uniform grids with composite trapezoidal rule; Wigner negativity volume is $\mathcal{N}_W = \iint |W(x, p)|\,dx\,dp - 1$.

## 4. Cavity Optomechanics & Input–Output Transmission Conventions
- **Rotating-Frame Optomechanics Hamiltonian ($\hbar = 1$, laser drive at $\omega_L$, $\Delta_0 = \omega_c - \omega_L$):**
  $$\hat{H}_{\text{OM}}^{\text{rot}} = \Delta_0 \hat{a}^\dagger \hat{a} + \omega_m \hat{b}^\dagger \hat{b} - g_0 \hat{a}^\dagger \hat{a}(\hat{b} + \hat{b}^\dagger) + i E(\hat{a}^\dagger - \hat{a}),$$
  with $\hat{b} + \hat{b}^\dagger = \sqrt{2}\,\hat{q}$. Choosing laser phase such that steady-state $\alpha_s \in \mathbb{R}_{>0}$ gives $G = g_0 \alpha_s$ and linearized fluctuation Hamiltonian $\hat{H}_{\text{lin}} = \Delta\,\delta\hat{a}^\dagger\delta\hat{a} + \omega_m\,\delta\hat{b}^\dagger\delta\hat{b} - G(\delta\hat{a}+\delta\hat{a}^\dagger)(\delta\hat{b}+\delta\hat{b}^\dagger)$.
- **Driven Kerr-Cavity QED Hamiltonian (rotating frame of drive $\omega_L$):**
  $$\hat{H}_{\text{Kerr}}^{\text{rot}} = \Delta_0 \hat{a}^\dagger \hat{a} + \frac{\chi}{2}\hat{a}^\dagger\hat{a}^\dagger\hat{a}\hat{a} + i E(\hat{a}^\dagger - \hat{a}).$$
  *(Note: normal-ordered $\frac{\chi}{2}\hat{a}^{\dagger 2}\hat{a}^2$ matches Section 3; to specify an unhalved $\chi_{\text{raw}}\hat{a}^{\dagger 2}\hat{a}^2$ term, pass $\chi = 2\chi_{\text{raw}}$.)*
- **Input–Output Fourier Convention:**
  $$\hat{f}[\omega] = \int_{-\infty}^{+\infty} e^{+i\omega t}\,\hat{f}(t)\,dt, \qquad \hat{a}_{\text{out}, j}[\omega] = \hat{a}_{\text{in}, j}[\omega] - \sqrt{\kappa_j}\,\delta\hat{a}[\omega],$$
  with total cavity linewidth $\kappa = \kappa_1 + \kappa_2 + \kappa_{\text{int}}$.
- **Susceptibility & Transmission:** $\boldsymbol{\chi}_R(\omega) = (-i\omega\mathbf{I} - \mathbf{A}_{\text{eff}})^{-1}$, $S_{21}(\omega) = -\sqrt{\kappa_1\kappa_2}\,\chi_{aa}(\omega)$, and $T(\omega) = |S_{21}(\omega)|^2$.
- **Structured Mechanical Bath Self-Energy (matching $\hat{H}_{\text{int}} = \hat{q} \otimes \int \sqrt{J(\omega)}(\hat{b}_\omega + \hat{b}_\omega^\dagger)\,d\omega$):**
  $$\Sigma_B(\omega) = \mathcal{P}\!\int_0^{\omega_{\max}} d\omega'\,\frac{J(\omega')}{\omega - \omega'} - i\pi J(\omega).$$
- **Instability Policy:** Linearized steady-state spectra require $\max_k \operatorname{Re}\lambda_k(\mathbf{A}_{\text{eff}}) < 0$; unstable regimes always report `is_stable=False` and `max_growth_rate > 0`.


