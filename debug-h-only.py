import numpy as np
import qml_essentials.jaqsi as js
import qml_essentials.operations as op

print("Test: Hadamard creates superposition correctly?")
print("=" * 60)

def h_on_q0():
    op.H(wires=0)

jss = js.Script(h_on_q0)
state = jss.execute(type="state")
probs = jss.execute(type="probs")

print(f"After H on q0:")
print(f"State: {state}")
print(f"Probs: {probs}")
print(f"Expected state: [0.707, 0.707, 0, 0]")
print(f"|00⟩ amp: {state[0]:.6f}, |01⟩ amp: {state[1]:.6f}")
print()

print("Now testing full Bell circuit:")
print("=" * 60)

def bell():
    op.H(wires=0)
    op.CX(wires=[0, 1])

jss_bell = js.Script(bell)
state_bell = jss_bell.execute(type="state")
probs_bell = jss_bell.execute(type="probs")

print(f"After CNOT:")
print(f"State: {state_bell}")
print(f"Probs: {probs_bell}")
print(f"Expected state: [0.707, 0, 0, 0.707]")
print(f"Expected probs: [0.5, 0, 0, 0.5]")
