#!/usr/bin/env python3
"""Helper script to execute quantum circuit on NPU with timing"""

import sys
import os
import json
import time

# Force NPU BEFORE any JAX imports
os.environ['JAX_PLATFORMS'] = 'npu'

import qml_essentials.jaqsi as js
import qml_essentials.operations as op

def bell_circuit():
    op.H(wires=0)
    op.CX(wires=[0, 1])

def ghz_circuit():
    op.H(wires=0)
    op.CX(wires=[0, 1])
    op.CX(wires=[0, 2])

def hadamard_chain():
    op.H(wires=0)
    op.H(wires=1)
    op.H(wires=2)

def rotation_circuit():
    op.RX(theta=float(sys.argv[2]) if len(sys.argv) > 2 else 0.785398, wires=0)  # pi/4 default

def qft_2qubit():
    op.H(wires=0)
    op.CRZ(theta=1.570796, wires=[1, 0])  # pi/2
    op.SWAP(wires=[0, 1])

if __name__ == '__main__':
    circuit_name = sys.argv[1]
    n_samples = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    
    circuits = {
        'bell': bell_circuit,
        'ghz': ghz_circuit,
        'hadamard': hadamard_chain,
        'rotation': rotation_circuit,
        'qft': qft_2qubit
    }
    
    if circuit_name not in circuits:
        print(json.dumps({'error': f'Unknown circuit: {circuit_name}'}))
        sys.exit(1)
    
    jss = js.Script(circuits[circuit_name])
    
    # Proper warm-up: execute multiple times to initialize NPU device
    print(f"Warming up NPU device...", file=sys.stderr)
    for _ in range(10):
        jss.execute(type="state")
    print(f"Warm-up complete, starting timing...", file=sys.stderr)
    
    # Time all samples (after warm-up)
    start = time.perf_counter()
    for _ in range(n_samples):
        jss.execute(type="state")
    end = time.perf_counter()
    
    total_time = end - start
    avg_time = total_time / n_samples
    
    # Get result
    state = jss.execute(type="state")
    probs = jss.execute(type="probs")
    
    result = {
        'total_time': total_time,
        'avg_time': avg_time,
        'state': [[float(s.real), float(s.imag)] for s in state],
        'probs': [float(p) for p in probs]
    }
    
    print(json.dumps(result))
