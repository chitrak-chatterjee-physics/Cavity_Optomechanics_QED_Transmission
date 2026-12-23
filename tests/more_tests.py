import numpy as np
from cavity_qed_nm.transmission import (bath_self_energy, omit_analytic_transmission, optomechanics_transmission_spectrum,_kerr_liouvillian, kerr_cavity_transmission_spectrum)# Replace with your actual function


def test_density_matrix_properties():
  # Example: Run your solver with simple test parameters
  rho = your_function_name()

  # 1. Check Trace = 1
  assert np.isclose(np.trace(rho), 1.0, atol=1e-10), "Trace must equal 1"

  # 2. Check Hermiticity (rho == rho^\dagger)
  assert np.allclose(
      rho, rho.conj().T, atol=1e-10
  ), "Density matrix must be Hermitian"

  # 3. Check eigenvalues are non-negative (physical state)
  eigenvalues = np.linalg.eigvalsh(rho)
  assert np.all(eigenvalues >= -1e-10), "Eigenvalues cannot be negative"
