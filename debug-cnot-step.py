import numpy as np
import qml_essentials.jaqsi as js
import qml_essentials.operations as op

print("=" * 60)
print("STEP-BY-STEP BELL STATE CREATION")
print("=" * 60)

# Step 1: Just Hadamard on first qubit
def h_only():
    op.H(wires=0)

jss_h = js.Script(h_only)
state_h = jss_h.execute(type="state")
probs_h = jss_h.execute(type="probs")

print("\n1. After H on qubit 0:")
print(f"   State: {state_h}")
print(f"   Probs: {probs_h}")
print(f"   Expected: [0.707, 0.707, 0, 0]")
print(f"   Sum: {np.sum(probs_h):.6f}")

# Step 2: Prepare |01⟩ state manually and apply CNOT
def prep_01_then_cnot():
    # Start from |00⟩, apply X to qubit 1 to get |01⟩
    op.X(wires=1)
    print(f"\n   After X on q1 (should be |01⟩): checking...")
    op.CX(wires=[0, 1])
    print(f"   After CNOT (should stay |01⟩ since control=0): checking...")

jss_01 = js.Script(prep_01_then_cnot)
try:
    state_01 = jss_01.execute(type="state")
    probs_01 = jss_01.execute(type="probs")
    print(f"\n2. Starting from |01⟩, after CNOT:")
    print(f"   State: {state_01}")
    print(f"   Probs: {probs_01}")
    print(f"   Expected: [0, 1, 0, 0] (CNOT doesn't flip when control=0)")
except Exception as e:
    print(f"Error: {e}")

# Step 3: Test CNOT with control=1 (should flip target)
def prep_10_then_cnot():
    # Start from |00⟩, apply X to qubit 0 to get |10⟩
    op.X(wires=0)
    print(f"\n   After X on q0 (should be |10⟩): checking...")
    op.CX(wires=[0, 1])
    print(f"   After CNOT (should become |11⟩): checking...")

jss_10 = js.Script(prep_10_then_cnot)
try:
    state_10 = jss_10.execute(type="state")
    probs_10 = jss_10.execute(type="probs")
    print(f"\n3. Starting from |10⟩, after CNOT:")
    print(f"   State: {state_10}")
    print(f"   Probs: {probs_10}")
    print(f"   Expected: [0, 0, 0, 1] (CNOT flips target when control=1)")
except Exception as e:
    print(f"Error: {e}")

print("\n" + "=" * 60)
print("ANALYSIS")
print("=" * 60)
print("If step 3 shows |11⟩ = 0, then CNOT is broken for NPU")
print("If step 3 shows |11⟩ = 1, then H gate output is wrong")
