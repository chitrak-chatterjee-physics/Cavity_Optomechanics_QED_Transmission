# AGENTS.md — Repository Standards & Guardrails

## 1. Project Context
- **Domain:** Computational Quantum Optics / Open Quantum Systems / Tensor Networks
- **Purpose:** Two-tier simulation of a general two-mode ($N=2$) bosonic system (with optional Kerr nonlinearity) in a structured bosonic bath: (1) exact phase-space Gaussian benchmarks, TCL2 (Hu–Paz–Zhang) dynamics, and Wigner stochastic vs. quantum CP-divisibility witnesses; (2) finite-temperature thermofield-purified TEDOPA star-to-chain mapping evolved with MPS/TEBD to extract Wigner negativity and system–bath entanglement entropy.
- **Physics Conventions:** Strictly obey `CONVENTIONS.md` in all equations, grids, and units.

## 2. Repository Architecture
- `src/<package_name>/` — All core physics, numerical solvers, data loaders, and plotting helpers. Must be installable via `pip install -e ".[dev]"`.
- `tests/` — Automated `pytest` suite (unit tests + physical invariant tests).
- `notebooks/` — Lightweight `.ipynb` files ONLY for exploratory runs and generating figures by importing from `src/`. Never define core algorithms inside notebooks.
- `configs/` — YAML/JSON parameter files. Never hardcode hyperparameters or local file paths in source code.
- `data/` — Git-ignored. Tiny (<1 MB) test fixtures go in `tests/fixtures/`.

## 3. Code & Scientific Rigor Rules
- **Type & Shape Safety:** Annotate all public functions with Python type hints. For numerical arrays, use `jaxtyping` + `@jaxtyped(typechecker=beartype)` to catch silent NumPy/JAX broadcasting bugs at runtime. Start single-dimension shape strings with a space (`Float[np.ndarray, " n"]`) so ruff does not raise F821.
- **Docstrings:** Use NumPy-style docstrings documenting **physical units**, coordinate conventions, and array shapes.
- **Reproducibility:** Stochastic routines must accept an explicit `seed: int` using `np.random.default_rng(seed)` (or framework equivalent). No global mutable RNG state.
- **Grid Indexing:** Always pass `indexing="ij"` explicitly to `np.meshgrid`. Never rely on default `'xy'` indexing.
- **Complex-to-Real Safety:** Never silence imaginary residuals with `.real` without first asserting `np.max(np.abs(x.imag)) < 1e-12` (or a solver tolerance documented before the test is run).
- **Paths & Constants:** Use `pathlib.Path` for paths and `scipy.constants` (or `src/<pkg>/constants.py`) for physical constants.

## 4. Anti-Reward-Hacking Rules (Strict)
- NEVER relax `rtol`/`atol`, skip tests, or edit human-authored benchmark fixtures in `tests/` to make a failing test pass.
- If an invariant or analytical benchmark test fails, fix the solver implementation or stop and report the discrepancy to the user.

## 5. Verification Gates (Definition of Done)
Before finishing any task, run and confirm zero errors on the gates below. If a tool is unavailable, say which gate did not run; never report it as passed.
- `ruff check . && ruff format --check .`
- `mypy src/`
- `pytest -v`

## 6. Git Hygiene
- Never commit raw datasets, checkpoints, `.env` files, or large embedded notebook outputs.
- Use clear, imperative commit messages (e.g., `Add Strang-splitting solver with norm conservation test`).

## 7. Confidentiality
- Treat all research in this repository as private.
- Never push, publish, change repository visibility, create hosted links, or send code, results, or conjectures to any external service without the user's explicit approval.
- Web searches use generic queries only, with no unpublished results, conjectures, coined terminology, or research direction. For anything in the research area, show the exact query first.
- Never put unpublished results in a brief to a delegated agent, and give delegated agents no web access.
- If unsure whether something leaves the machine or account, ask.
