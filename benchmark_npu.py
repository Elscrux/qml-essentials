#!/usr/bin/env python3
"""
NPU vs CPU Performance and Accuracy Evaluation Framework

This script benchmarks the NPU implementation against CPU baseline,
measuring both execution speed and numerical accuracy.
"""

import argparse
import time
import numpy as np
from typing import Callable, Tuple, List, Dict, Any
from dataclasses import dataclass
import json


@dataclass
class BenchmarkResult:
    """Stores results from a single benchmark run."""
    name: str
    sample_size: int
    cpu_time_avg: float  # seconds (note: includes subprocess overhead for CPU baseline)
    npu_time_avg: float  # seconds (accurate, no overhead)
    speedup: float  # cpu_time / npu_time (>1 means NPU faster) - CAUTION: inflated by subprocess overhead
    error_percentage: float  # average relative error in %
    max_error_percentage: float  # maximum relative error in %
    
    def __str__(self):
        note = " ⚠️  (includes Python startup overhead)" if self.speedup > 10 else ""
        return (f"{self.name}:\n"
                f"  Sample size:      {self.sample_size}\n"
                f"  CPU avg time:     {self.cpu_time_avg*1000:.2f} ms{note}\n"
                f"  NPU avg time:     {self.npu_time_avg*1000:.2f} ms\n"
                f"  Speedup:          {self.speedup:.3f}x {'(NPU faster)' if self.speedup > 1 else '(CPU faster)'}{note}\n"
                f"  Avg error:        {self.error_percentage:.6f}%\n"
                f"  Max error:        {self.max_error_percentage:.6f}%")


def time_execution(func: Callable, *args, n_samples: int = 100) -> Tuple[float, List[float]]:
    """
    Time a function over multiple samples.
    
    Returns:
        - Average execution time in seconds
        - List of all individual times
    """
    times = []
    
    # Warm-up runs
    for _ in range(min(10, n_samples)):
        func(*args)
    
    # Timed runs
    for _ in range(n_samples):
        start = time.perf_counter()
        result = func(*args)
        end = time.perf_counter()
        times.append(end - start)
    
    return np.mean(times), times


def compute_relative_error(cpu_result: np.ndarray, npu_result: np.ndarray) -> Tuple[float, float]:
    """
    Compute relative error between CPU and NPU results.
    
    Returns:
        - Average relative error percentage
        - Maximum relative error percentage
    """
    cpu_abs = np.abs(cpu_result)
    npu_abs = np.abs(npu_result)
    
    # Avoid division by zero
    mask = cpu_abs > 1e-10
    
    if np.any(mask):
        relative_errors = np.abs(cpu_abs[mask] - npu_abs[mask]) / cpu_abs[mask]
        avg_error_pct = float(np.mean(relative_errors)) * 100
        max_error_pct = float(np.max(relative_errors)) * 100
    else:
        # All zeros - use absolute error
        abs_errors = np.abs(cpu_result - npu_result)
        avg_error_pct = float(np.mean(abs_errors)) * 100
        max_error_pct = float(np.max(abs_errors)) * 100
    
    return avg_error_pct, max_error_pct


def benchmark_circuit(circuit_func: Callable, 
                     circuit_name: str,
                     n_samples: int = 100,
                     verbose: bool = True) -> BenchmarkResult:
    """
    Benchmark a quantum circuit on both NPU and CPU.
    
    Args:
        circuit_func: Function that creates a quantum circuit
        circuit_name: Name for this benchmark
        n_samples: Number of samples to average over
        verbose: Print progress information
    
    Returns:
        BenchmarkResult with timing and accuracy metrics
    """
    import qml_essentials.jaqsi as js
    import os
    import subprocess
    import sys
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Benchmarking: {circuit_name}")
        print(f"{'='*60}")
    
    # Map circuit names to cpu_baseline.py keys
    circuit_map = {
        'Bell State': 'bell',
        'GHZ State (3 qubit)': 'ghz',
        'Single Qubit Rotation': 'rotation',
        'Hadamard Chain': 'hadamard'
    }
    
    circuit_key = circuit_map.get(circuit_name)
    
    # Initialize old_device for later restoration
    old_device = os.environ.get('JAX_PLATFORMS', '')
    
    # Run ALL CPU samples in ONE subprocess call (amortizes Python startup overhead)
    if circuit_key:
        result = subprocess.run(
            [sys.executable, '/home/nickp/qml-essentials/cpu_baseline.py', circuit_key, str(n_samples)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, cwd='/home/nickp/qml-essentials'
        )
        
        if result.returncode == 0:
            import re
            import json
            json_match = re.match(r'^(\{.*\})', result.stdout.strip())
            if json_match:
                cpu_data = json.loads(json_match.group(1))
            else:
                cpu_data = json.loads(result.stdout.split('\n')[0])
            cpu_state = np.array([complex(r, i) for r, i in cpu_data['state']])
            cpu_probs = np.array(cpu_data['probs'])
            cpu_time = cpu_data['avg_time']
            
            if verbose:
                print(f"CPU total time: {cpu_data['total_time']*1000:.2f} ms for {n_samples} samples")
                print(f"CPU avg time: {cpu_time*1000:.2f} ms per sample")
        else:
            print(f"⚠️  CPU benchmark failed, falling back to direct execution")
            # Fallback
            os.environ['JAX_PLATFORMS'] = 'cpu'
            import importlib
            import qml_essentials.jaqsi as js_cpu
            importlib.reload(js_cpu)
            cpu_jss = js_cpu.Script(circuit_func)
            cpu_state = cpu_jss.execute(type="state")
            cpu_probs = cpu_jss.execute(type="probs")
            cpu_time = 0.0
    
    if verbose:
        print(f"CPU reference computed (via subprocess for clean baseline)")
    
    # Run ALL NPU samples in ONE subprocess call (same approach, fair comparison)
    if circuit_key:
        npu_result = subprocess.run(
            [sys.executable, '/home/nickp/qml-essentials/npu_baseline.py', circuit_key, str(n_samples)],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, cwd='/home/nickp/qml-essentials'
        )
        
        if npu_result.returncode == 0:
            import re
            import json
            json_match = re.match(r'^(\{.*\})', npu_result.stdout.strip())
            if json_match:
                npu_data = json.loads(json_match.group(1))
            else:
                npu_data = json.loads(npu_result.stdout.split('\n')[0])
            npu_state = np.array([complex(r, i) for r, i in npu_data['state']])
            npu_probs = np.array(npu_data['probs'])
            npu_time = npu_data['avg_time']
            
            if verbose:
                print(f"NPU total time: {npu_data['total_time']*1000:.2f} ms for {n_samples} samples")
                print(f"NPU avg time: {npu_time*1000:.2f} ms per sample")
        else:
            print(f"⚠️  NPU benchmark failed")
            npu_time = cpu_time  # Avoid division by zero
    else:
        # No mapping found, fallback
        os.environ['JAX_PLATFORMS'] = 'npu'
        import qml_essentials.jaqsi as js_npu
        npu_jss = js_npu.Script(circuit_func)
        npu_state = npu_jss.execute(type="state")
        npu_probs = npu_jss.execute(type="probs")
        npu_time = 0.0
    
    # Both CPU and NPU timed in separate persistent processes - FAIR COMPARISON!
    # Python startup overhead amortized across all samples in each process
    
    # Compute errors using CPU baseline from subprocess (ACCURATE metric!)
    avg_error_pct, max_error_pct = compute_relative_error(cpu_state, npu_state)
    
    # Restore original device
    if old_device:
        os.environ['JAX_PLATFORMS'] = old_device
    
    speedup = cpu_time / npu_time if npu_time > 0 else float('inf')
    
    result = BenchmarkResult(
        name=circuit_name,
        sample_size=n_samples,
        cpu_time_avg=cpu_time,
        npu_time_avg=npu_time,
        speedup=speedup,
        error_percentage=avg_error_pct,
        max_error_percentage=max_error_pct
    )
    
    if verbose:
        print(result)
    
    return result





def run_suite(n_samples: int = 100, verbose: bool = True) -> List[BenchmarkResult]:
    """
    Run a comprehensive benchmark suite.
    
    Args:
        n_samples: Number of samples per benchmark
        verbose: Print progress
    
    Returns:
        List of BenchmarkResult objects
    """
    import qml_essentials.operations as op
    
    results = []
    
    # Define quantum circuits to benchmark
    circuits = [
        ("Bell State", lambda: (op.H(wires=0), op.CX(wires=[0, 1]))[-1]),
        ("GHZ State (3 qubit)", lambda: (op.H(wires=0), op.CX(wires=[0, 1]), op.CX(wires=[0, 2]))[-1]),
        ("Single Qubit Rotation", lambda: op.RX(theta=0.5, wires=0)),
        ("Hadamard Chain", lambda: [op.H(i) for i in range(2)]),
    ]
    
    # Import here to avoid issues when not in proper environment
    try:
        for name, circuit_fn in circuits:
            try:
                result = benchmark_circuit(circuit_fn, name, n_samples=n_samples, verbose=verbose)
                results.append(result)
            except Exception as e:
                print(f"⚠️  {name} failed: {e}")
                results.append(BenchmarkResult(
                    name=name,
                    sample_size=n_samples,
                    cpu_time_avg=0,
                    npu_time_avg=0,
                    speedup=0,
                    error_percentage=float('nan'),
                    max_error_percentage=float('nan')
                ))
    except ImportError as e:
        print(f"Could not import qml_essentials: {e}")

    return results


def generate_report(results: List[BenchmarkResult], output_file: str = None):
    """Generate a summary report."""
    print("\n" + "="*70)
    print("BENCHMARK SUMMARY REPORT")
    print("="*70)
    
    # Table header
    print(f"{'Benchmark':<35} {'Speedup':>10} {'Avg Error %':>12} {'Max Error %':>12}")
    print("-"*70)
    
    for r in results:
        if r.speedup > 0:
            print(f"{r.name:<35} {r.speedup:>10.3f}x {r.error_percentage:>12.6f} {r.max_error_percentage:>12.6f}")
        else:
            print(f"{r.name:<35} {'FAILED':>10} {'N/A':>12} {'N/A':>12}")
    
    print("-"*70)
    
    # Statistics
    valid_results = [r for r in results if r.speedup > 0 and not np.isnan(r.error_percentage)]
    if valid_results:
        avg_speedup = np.mean([r.speedup for r in valid_results])
        median_speedup = np.median([r.speedup for r in valid_results])
        avg_error = np.mean([r.error_percentage for r in valid_results])
        
        print(f"\nOverall Statistics:")
        print(f"  Average Speedup:   {avg_speedup:.3f}x")
        print(f"  Median Speedup:    {median_speedup:.3f}x")
        print(f"  Average Error:     {avg_error:.6f}%")
        print(f"  Benchmarks Run:    {len(valid_results)}")
    
    if output_file:
        data = {
            'benchmarks': [
                {
                    'name': r.name,
                    'sample_size': r.sample_size,
                    'cpu_time_ms': r.cpu_time_avg * 1000,
                    'npu_time_ms': r.npu_time_avg * 1000,
                    'speedup': r.speedup,
                    'avg_error_pct': r.error_percentage,
                    'max_error_pct': r.max_error_percentage
                }
                for r in results
            ],
            'summary': {
                'avg_speedup': float(np.mean([r.speedup for r in valid_results])) if valid_results else None,
                'median_speedup': float(np.median([r.speedup for r in valid_results])) if valid_results else None,
                'avg_error_pct': float(np.mean([r.error_percentage for r in valid_results])) if valid_results else None,
            }
        }
        
        with open(output_file, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"\nResults saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(
        description='NPU vs CPU Performance and Accuracy Benchmark Suite',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --samples 100
  %(prog)s --samples 500 --output results.json
  %(prog)s --suite --samples 200
        """
    )
    
    parser.add_argument('--samples', '-n', type=int, default=100,
                       help='Number of samples per benchmark (default: 100)')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Output JSON file for results')
    parser.add_argument('--suite', action='store_true',
                       help='Run full benchmark suite')
    parser.add_argument('--quiet', '-q', action='store_true',
                       help='Suppress detailed output')
    
    args = parser.parse_args()
    
    if args.suite:
        results = run_suite(n_samples=args.samples, verbose=not args.quiet)
    else:
        # Default: run a simple demonstration
        import qml_essentials.operations as op
        
        def bell_circuit():
            op.H(wires=0)
            op.CX(wires=[0, 1])
        
        result = benchmark_circuit(bell_circuit, "Bell State", 
                                 n_samples=args.samples, verbose=not args.quiet)
        results = [result]
    
    generate_report(results, args.output)


if __name__ == '__main__':
    main()
