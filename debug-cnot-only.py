import numpy as np
import qml_essentials.jaqsi as js
import qml_essentials.operations as op

print("Testing CNOT gate on |10⟩ state (should produce |11⟩)")
print("=" * 60)

# Test: Prepare |10⟩, apply CNOT, should get |11⟩
def circuit():
    op.X(wires=0)  # |00⟩ -> |10⟩
    op.CX(wires=[0, 1])  # |10⟩ -> |11⟩ (control=1, so target flips)

jss = js.Script(circuit)
state = jss.execute(type="state")
probs = jss.execute(type="probs")

print(f"State vector: {state}")
print(f"Probabilities: {probs}")
print(f"\nExpected: |11⟩ with probability 1.0")
print(f"|00⟩: {probs[0]:.6f}, |01⟩: {probs[1]:.6f}, |10⟩: {probs[2]:.6f}, |11⟩: {probs[3]:.6f}")
print(f"Sum: {np.sum(probs):.6f}")
