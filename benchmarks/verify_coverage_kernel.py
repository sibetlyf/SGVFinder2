"""Check the native coverage kernel against the upstream Python implementation."""

import json
import random
import statistics
import time

import numpy as np
from SGVFinder2.helpers.ReadContainer import _add_read, _add_read_python
from coverage_helper import ambiguous_delta


def verify_delta():
    rng = random.Random(9204)
    reads = {}
    for rid in range(25000):
        reads[rid] = [(rng.random(), rng.randrange(20), rng.randrange(-1, 20), rng.randrange(8))
                      for _ in range(rng.randrange(2, 12))]
    pi = {did: rng.random() for did in range(8)}
    theta = {did: rng.random() for did in range(8)}

    def upstream(epsilon, use_theta):
        result = {}
        for rid, mappings in reads.items():
            if use_theta:
                weights = {(did, p1, p2): pi[did] * theta[did] * q for q, p1, p2, did in mappings}
            else:
                weights = {(did, p1, p2): pi[did] * q for q, p1, p2, did in mappings}
            denom = sum(weights.values())
            weights = {k: v for k, v in weights.items() if v / denom >= epsilon}
            denom = sum(weights.values())
            result[rid] = {k: v / denom for k, v in weights.items()}
        return result

    python_times, native_times = [], []
    for use_theta in (False, True):
        for epsilon in (1e-9, 0.2, 0.99):
            start = time.perf_counter()
            expected = upstream(epsilon, use_theta)
            python_times.append(time.perf_counter() - start)
            start = time.perf_counter()
            actual = ambiguous_delta(reads, pi, theta, epsilon, use_theta)
            native_times.append(time.perf_counter() - start)
            assert expected == actual
    return {'reads_per_run': len(reads), 'cases': len(python_times),
            'python_s': python_times, 'native_s': native_times, 'exact_match': True,
            'median_speedup': statistics.median(python_times) / statistics.median(native_times)}


def main():
    assert _add_read.__module__ == 'coverage_helper', 'Native coverage extension is not loaded'
    rng = random.Random(29729)
    geometry = [(length, bins, read_length) for length in (1000, 132000, 2000000)
                for bins in (12, 33, 102) for read_length in (75, 150)]
    cases = []
    for length, bins, read_length in geometry:
        positions = [(rng.randrange(length + read_length), rng.choice([-1, rng.randrange(length + read_length)]),
                      rng.random()) for _ in range(6000)]
        positions.extend([(0, -1, 1.), (0, length - 1, .3), (length - 1, -1, .1)])
        cases.append((length, bins, read_length, positions))

    def execute(function):
        output = []
        start = time.perf_counter()
        for length, bins, avg, positions in cases:
            cov = np.zeros(bins)
            for pos1, pos2, weight in positions:
                function(cov, pos1, pos2, avg, weight, length)
            output.append(cov)
        return output, time.perf_counter() - start

    reference_times, native_times = [], []
    max_error = 0.
    for _ in range(3):
        reference, python_time = execute(_add_read_python)
        native, native_time = execute(_add_read)
        reference_times.append(python_time)
        native_times.append(native_time)
        for a, b in zip(reference, native):
            np.testing.assert_allclose(a, b, atol=1e-10, rtol=1e-12)
            max_error = max(max_error, float(np.max(np.abs(a - b))))
    result = {'updates_per_repeat': sum(len(c[-1]) for c in cases),
              'python_s': reference_times, 'native_s': native_times, 'max_abs_error': max_error,
              'median_speedup': statistics.median(reference_times) / statistics.median(native_times),
              'ambiguous_delta': verify_delta()}
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
