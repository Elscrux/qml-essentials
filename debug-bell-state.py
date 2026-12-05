import numpy as np
import qml_essentials.jaqsi as js
import qml_essentials.operations as op

# Test individual gate operations to trace the |11⟩ amplitude

print("=" * 60)
print("BELL STATE CIRCUIT DEBUG")
print("=" * 60)

def bell_circuit():
    """H on q0, then CNOT(0,1) creates Bell state |Φ+⟩ = (|00⟩ + |11⟩)/√2"""
    op.H(wires=0)
    print(f"After H on q0:")
    # At this point: (|00⟩ + |01⟩)/√2
    # Amplitudes: [0.707, 0.707, 0, 0]
    
    op.CX(wires=[0, 1])
    print(f"After CNOT(0,1):")
    # Should be: (|00⟩ + |11⟩)/√2
    # Amplitudes: [0.707, 0, 0, 0.707]

obs = [op.PauliZ(wires=0), op.PauliZ(wires=1)]

jss = js.Script(bell_circuit)

# Get probability distribution
result_probs = jss.execute(type="probs", obs=obs)
print(f"\nFinal probabilities: {result_probs}")
print(f"Expected:            [0.5, 0, 0, 0.5]")
print(f"Sum of probs:        {np.sum(result_probs)}")

# Get state vector to see actual amplitudes
print("\n" + "=" * 60)
print("STATE VECTOR ANALYSIS")
print("=" * 60)

try:
    result_state = jss.execute(type="state", obs=obs)
    print(f"State vector: {result_state}")
    print(f"|00⟩ amplitude: {result_state[0]} (real={result_state[0].real:.6f}, imag={result_state[0].imag:.6f})")
    print(f"|01⟩ amplitude: {result_state[1]} (real={result_state[1].real:.6f}, imag={result_state[1].imag:.6f})")
    print(f"|10⟩ amplitude: {result_state[2]} (real={result_state[2].real:.6f}, imag={result_state[2].imag:.6f})")
    print(f"|11⟩ amplitude: {result_state[3]} (real={result_state[3].real:.6f}, imag={result_state[3].imag:.6f})")
    
    # Check if |11⟩ has any imaginary component
    amp_11 = result_state[3]
    print(f"\n|11⟩ analysis:")
    print(f"  Magnitude: {np.abs(amp_11):.6f}")
    print(f"  Phase:     {np.angle(amp_11):.6f} radians")
    print(f"  Is real part zero? {np.isclose(amp_11.real, 0)}")
    print(f"  Is imag part zero? {np.isclose(amp_11.imag, 0)}")
except Exception as e:
    print(f"Could not get state vector: {e}")
