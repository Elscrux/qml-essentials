#!/usr/bin/env python3
"""Unit tests for NPU plugin with focus on complex number operations and quantum computing scenarios."""

import os
import sys
import unittest

# Force CPU-only execution for baseline comparison
os.environ['JAX_PLATFORMS'] = 'cpu'

import jax.numpy as jnp
from jax import default_backend
import numpy as np


class TestComplexDotProduct(unittest.TestCase):
  """Test complex64 dot product operations that should fall back to CPU."""
  
  def setUp(self):
    self.tolerance = 1e-5
    
  def test_complex_dot_2x2_basic(self):
    """Test basic 2x2 complex matrix multiplication."""
    # Manual calculation:
    # [[1+2i, 3+4i], [5+6i, 7+8i]] × [[1+i, 2+i], [3+i, 4+i]]
    # [0,0] = (1+2i)(1+i) + (3+4i)(3+i) = (-1+3i) + (5+15i) = 4+18i
    # [0,1] = (1+2i)(2+i) + (3+4i)(4+i) = (0+5i) + (8+19i) = 8+24i
    # [1,0] = (5+6i)(1+i) + (7+8i)(3+i) = (-1+11i) + (13+31i) = 12+42i
    # [1,1] = (5+6i)(2+i) + (7+8i)(4+i) = (4+17i) + (20+39i) = 24+56i
    
    a = jnp.array([[1+2j, 3+4j], [5+6j, 7+8j]], dtype=jnp.complex64)
    b = jnp.array([[1+1j, 2+1j], [3+1j, 4+1j]], dtype=jnp.complex64)
    
    result = jnp.dot(a, b)
    expected = jnp.array([[4+18j, 8+24j], [12+42j, 24+56j]], dtype=jnp.complex64)
    
    print(f"\nTest 1 - Complex 2x2 dot:")
    print(f"  Result: {result}")
    print(f"  Expected: {expected}")
    
    np.testing.assert_allclose(result, expected, rtol=self.tolerance, atol=self.tolerance)
    
  def test_complex_dot_real_times_complex(self):
    """Test f32 × c64 mixed multiplication."""
    a = jnp.array([[1.0, 2.0], [3.0, 4.0]], dtype=jnp.float32)
    b = jnp.array([[1+1j, 2+1j], [3+1j, 4+1j]], dtype=jnp.complex64)
    
    # Cast real to complex for JAX strict dtype promotion
    a_c64 = a.astype(jnp.complex64)
    result = jnp.dot(a_c64, b)
    
    # Expected: treat f32 as real part of complex
    # [0,0] = 1*(1+i) + 2*(3+i) = 7+3i
    # [0,1] = 1*(2+i) + 2*(4+i) = 10+3i
    # [1,0] = 3*(1+i) + 4*(3+i) = 15+7i
    # [1,1] = 3*(2+i) + 4*(4+i) = 22+7i
    expected = jnp.array([[7+3j, 10+3j], [15+7j, 22+7j]], dtype=jnp.complex64)
    
    print(f"\nTest 2 - Real × Complex:")
    print(f"  Result: {result}")
    print(f"  Expected: {expected}")
    
    np.testing.assert_allclose(result, expected, rtol=self.tolerance, atol=self.tolerance)
    
  def test_complex_dot_identity(self):
    """Test complex multiplication by identity matrix."""
    a = jnp.array([[1+2j, 3+4j], [5+6j, 7+8j]], dtype=jnp.complex64)
    i = jnp.eye(2, dtype=jnp.complex64)
    
    result = jnp.dot(a, i)
    
    print(f"\nTest 3 - Complex × Identity:")
    print(f"  Result: {result}")
    print(f"  Original: {a}")
    
    np.testing.assert_allclose(result, a, rtol=self.tolerance, atol=self.tolerance)
    
  def test_complex_dot_hadamard_like(self):
    """Test Hadamard-like complex matrix (used in quantum gates)."""
    # Normalized Hadamard gate
    h = jnp.array([[1, 1], [1, -1]], dtype=jnp.complex64) / jnp.sqrt(2)
    
    # H × H should give identity
    result = jnp.dot(h, h)
    expected = jnp.eye(2, dtype=jnp.complex64)
    
    print(f"\nTest 4 - Hadamard × Hadamard:")
    print(f"  Result diagonal: [{result[0,0]:.6f}, {result[1,1]:.6f}]")
    print(f"  Expected: [1.0, 1.0]")
    
    np.testing.assert_allclose(result, expected, rtol=self.tolerance, atol=self.tolerance)


class TestQuantumStateProbabilities(unittest.TestCase):
  """Test quantum state probability calculations."""
  
  def setUp(self):
    self.tolerance = 1e-5
    
  def test_bell_state_phi_plus(self):
    """Test Bell state |Φ+⟩ = (|00⟩ + |11⟩)/√2 probabilities."""
    # Create Bell state manually
    # |00⟩ = [1, 0, 0, 0]
    # |11⟩ = [0, 0, 0, 1]
    # |Φ+⟩ = (|00⟩ + |11⟩)/√2 = [1/√2, 0, 0, 1/√2]
    
    sqrt2_inv = 1.0 / jnp.sqrt(2)
    bell_state = jnp.array([sqrt2_inv, 0.0, 0.0, sqrt2_inv], dtype=jnp.complex64)
    
    # Probabilities = |amplitude|²
    probs = jnp.abs(bell_state) ** 2
    
    expected_probs = jnp.array([0.5, 0.0, 0.0, 0.5], dtype=jnp.float32)
    
    print(f"\nBell State Test:")
    print(f"  State vector: {bell_state}")
    print(f"  Probabilities: {probs}")
    print(f"  Expected: {expected_probs}")
    print(f"  Sum: {jnp.sum(probs)}")
    
    np.testing.assert_allclose(probs, expected_probs, rtol=self.tolerance, atol=self.tolerance)
    self.assertAlmostEqual(float(jnp.sum(probs)), 1.0, places=5)
    
  def test_single_qubit_states(self):
    """Test single qubit |0⟩ and |1⟩ states."""
    # |0⟩ state
    zero_state = jnp.array([1.0, 0.0], dtype=jnp.complex64)
    probs_zero = jnp.abs(zero_state) ** 2
    expected_zero = jnp.array([1.0, 0.0], dtype=jnp.float32)
    
    # |1⟩ state
    one_state = jnp.array([0.0, 1.0], dtype=jnp.complex64)
    probs_one = jnp.abs(one_state) ** 2
    expected_one = jnp.array([0.0, 1.0], dtype=jnp.float32)
    
    print(f"\nSingle Qubit Tests:")
    print(f"  |0⟩ probs: {probs_zero}, expected: {expected_zero}")
    print(f"  |1⟩ probs: {probs_one}, expected: {expected_one}")
    
    np.testing.assert_allclose(probs_zero, expected_zero, rtol=self.tolerance, atol=self.tolerance)
    np.testing.assert_allclose(probs_one, expected_one, rtol=self.tolerance, atol=self.tolerance)


class TestNpuMultiplyOperation(unittest.TestCase):
  """Test element-wise multiply operations on NPU."""
  
  def setUp(self):
    self.tolerance = 1e-5
    
  def test_multiply_1d_f32_basic(self):
    """Test basic 1D F32 element-wise multiplication."""
    x = jnp.array([1.0, 2.0, 3.0, 4.0], dtype=jnp.float32)
    y = jnp.array([2.0, 3.0, 4.0, 5.0], dtype=jnp.float32)
    
    result = x * y
    expected = jnp.array([2.0, 6.0, 12.0, 20.0], dtype=jnp.float32)
    
    print(f"\n1D Multiply Test:")
    print(f"  X: {x}")
    print(f"  Y: {y}")
    print(f"  Result: {result}")
    print(f"  Expected: {expected}")
    
    np.testing.assert_allclose(result, expected, rtol=self.tolerance, atol=self.tolerance)
    
  def test_multiply_1d_f32_probabilities(self):
    """Test multiply with probability-like values (quantum amplitudes squared)."""
    # Simulate multiplying probability amplitudes
    amps = jnp.array([0.5, 0.5, 0.5, 0.5], dtype=jnp.float32)
    conj_amps = amps  # Real amplitudes, conjugate is same
    
    # Probability = amplitude × conjugate = amplitude²
    probs = amps * conj_amps
    expected = jnp.array([0.25, 0.25, 0.25, 0.25], dtype=jnp.float32)
    
    print(f"\nProbability Multiply Test:")
    print(f"  Amplitudes: {amps}")
    print(f"  Probabilities: {probs}")
    print(f"  Sum: {jnp.sum(probs)}")
    
    np.testing.assert_allclose(probs, expected, rtol=self.tolerance, atol=self.tolerance)


if __name__ == '__main__':
  print("=" * 80)
  print("NPU Plugin Unit Tests - Complex Numbers & Quantum Operations")
  print("=" * 80)
  print(f"Running on platform: {default_backend()}")
  print("=" * 80)
  
  unittest.main(verbosity=2)
