"""Compare packed ICRA with the previous native-dictionary implementation."""

import argparse
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import numpy as np


def kernel_test(read_count):
    from coverage_helper import add_read, ambiguous_delta
    from packed_icra import PackedAmbiguous, simd_available
    from SGVFinder2.helpers.ReadContainer import ReadContainer

    rng = random.Random(4812)
    reads = {rid: [(rng.random(), rng.randrange(132000), rng.randrange(-1, 132000), rng.randrange(12))
                   for _ in range(rng.randrange(3, 12))] for rid in range(read_count)}
    for rid in range(0, read_count, 17):
        _, p1, p2, did = reads[rid][0]
        reads[rid].append((rng.random(), p1, p2, did))
    pi = {i: rng.random() for i in range(12)}
    theta = {i: rng.random() for i in range(12)}
    lengths = {i: 132000 + i * 1000 for i in range(12)}
    lengths[0] = 1000
    base_cov = {i: np.zeros(12 + i) for i in range(12)}
    begin = time.perf_counter()
    packed = PackedAmbiguous(reads)
    packing = time.perf_counter() - begin
    assert packed.to_dict() == reads
    scalar = PackedAmbiguous(reads, use_simd=False)
    left, right = ReadContainer(), ReadContainer()
    for container in (left, right):
        for dest in ('a', 'b', 'c', 'd'):
            container._id_from_dest(dest)
        for rid, dests in enumerate(((0, 1), (0, 2, 3), (1, 1, 2), (0, 3), (2, 3))):
            container._add_ambig(str(rid), [(1., 10 + j, -1, d) for j, d in enumerate(dests)])
    right.pack_ambiguous()
    for dests in (['a'], ['b'], ['c']):
        left.remove_dests(dests)
        right.remove_dests(dests)
        assert left._ambig_rds == right._packed.to_dict()
        assert left._did_to_uniq_rds == right._did_to_uniq_rds
        assert left._rrid_to_rid == right._rrid_to_rid
    old, new, scalar_times = [], [], []
    max_error = 0.
    for use_theta in (False, True):
        for epsilon in (1e-9, 0.2, 0.99):
            start = time.perf_counter()
            delta = ambiguous_delta(reads, pi, theta, epsilon, use_theta)
            cov = {k: v.copy() for k, v in base_cov.items()}
            for mappings in delta.values():
                for (did, p1, p2), value in mappings.items():
                    add_read(cov[did], p1, p2, 150, value, lengths[did])
            old.append(time.perf_counter() - start)
            start = time.perf_counter()
            probs = packed.probabilities(pi, theta, epsilon, use_theta)
            got = packed.coverage(base_cov, lengths, 150, probs)
            new.append(time.perf_counter() - start)
            start = time.perf_counter()
            scalar_probs = scalar.probabilities(pi, theta, epsilon, use_theta)
            scalar_cov = scalar.coverage(base_cov, lengths, 150, scalar_probs)
            scalar_times.append(time.perf_counter() - start)
            np.testing.assert_array_equal(probs, scalar_probs)
            for did in cov:
                np.testing.assert_allclose(cov[did], got[did], rtol=1e-12, atol=1e-10)
                np.testing.assert_array_equal(got[did], scalar_cov[did])
                max_error = max(max_error, float(np.max(np.abs(cov[did] - got[did]))))
            # Final output retains duplicate raw alignments, unlike iteration weights.
            names = {i: str(i) for i in range(12)}
            rids = {i: str(i) for i in reads}
            expected = []
            for rid, mappings in reads.items():
                weights = [(q, p1, p2, d, pi[d] * theta[d] * q if use_theta else pi[d] * q)
                           for q, p1, p2, d in mappings]
                denom = sum(w[4] for w in weights)
                weights = [w for w in weights if w[4] / denom >= epsilon]
                denom = sum(w[4] for w in weights)
                quals = sum(w[0] for w in weights)
                expected.append((str(rid), tuple((str(d), p1, p2, w / denom, q / quals)
                                                  for q, p1, p2, d, w in weights)))
            assert expected == packed.final_delta(pi, theta, epsilon, use_theta, rids, names)

    seen = set()

    def deep_size(item):
        if id(item) in seen:
            return 0
        seen.add(id(item))
        n = sys.getsizeof(item)
        if isinstance(item, dict):
            n += sum(deep_size(k) + deep_size(v) for k, v in item.items())
        elif isinstance(item, (tuple, list)):
            n += sum(deep_size(v) for v in item)
        return n

    return {'simd_avx2': simd_available(), 'reads': read_count, 'mappings': sum(len(m) for m in reads.values()),
            'dict_bytes': deep_size(reads), 'packed_bytes': packed.storage_bytes, 'packing_s': packing,
            'dict_times_s': old, 'packed_times_s': new, 'scalar_packed_times_s': scalar_times,
            'simd_over_scalar_speedup': statistics.median(scalar_times) / statistics.median(new),
            'median_speedup': statistics.median(old) / statistics.median(new),
            'max_abs_error': max_error, 'final_delta_exact': True, 'destination_removal_exact': True}


def end_to_end(args):
    from synthetic_benchmark import compare_outputs, measure

    root = Path(args.workdir).resolve()
    root.mkdir()
    base, packed = Path(args.baseline).resolve(), Path(args.packed).resolve()
    driver = Path(__file__).with_name('synthetic_benchmark.py').resolve()
    env = dict(os.environ, PYTHONPATH=str(base), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    subprocess.run([sys.executable, str(driver), 'generate', '--workdir', str(root), '--samples',
                    str(args.samples), '--pairs', str(args.pairs)], cwd=base, env=env, check=True)
    results = []
    for rep in range(args.repeats):
        for name, source in [('previous', base), ('packed', packed)]:
            output = root / f'{name}-{rep}'
            command = [sys.executable, str(driver), 'case', '--workdir', str(root), '--output', str(output),
                       '--workers', '4', '--threads', '1', '--samthreads', '0', '--level', '1',
                       '--batch-mode', 'direct', '--sample-map-only', '--optimized']
            measured = measure(command, source, root / f'{name}-{rep}.log')
            measured.update(json.loads((output / 'stages.json').read_text()))
            measured.update({'case': name, 'repeat': rep, 'max_smp_abs_diff':
                             compare_outputs(root / 'previous-0', output)})
            results.append(measured)
            print(json.dumps(measured), flush=True)
            Path(args.report).write_text(json.dumps({'samples': args.samples, 'pairs_per_sample': args.pairs,
                                                     'results': results}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['kernel', 'end-to-end'])
    p.add_argument('--reads', type=int, default=50000)
    p.add_argument('--workdir')
    p.add_argument('--baseline')
    p.add_argument('--packed')
    p.add_argument('--report')
    p.add_argument('--samples', type=int, default=8)
    p.add_argument('--pairs', type=int, default=24000)
    p.add_argument('--repeats', type=int, default=2)
    args = p.parse_args()
    if args.mode == 'kernel':
        result = kernel_test(args.reads)
        print(json.dumps(result, indent=2))
        if args.report:
            Path(args.report).write_text(json.dumps(result, indent=2))
    else:
        end_to_end(args)
