"""Generate synthetic paired reads and compare upstream and optimized pipelines.

Run in an isolated Linux environment with both source trees built in place.
All generated data and case outputs are written under --workdir.
"""

import argparse
import csv
import gzip
import json
import multiprocessing
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def create_inputs(root, samples, pairs):
    from SGVFinder2.createdb import create_db_from_reps

    rng = random.Random(28571)
    refs = root / 'refs'
    reads = root / 'reads'
    refs.mkdir(parents=True)
    reads.mkdir()
    shared = ''.join(rng.choices('ACGT', k=72000))
    genomes = [shared + ''.join(rng.choices('ACGT', k=60000)) for _ in range(4)]
    for idx, genome in enumerate(genomes):
        (refs / f'genome{idx}.fa').write_text(f'>genome{idx}_contig\n{genome}\n')
    db = root / 'reference'
    create_db_from_reps(str(refs), str(db))
    subprocess.run(['bowtie2-build', '--quiet', str(db) + '.fasta', str(db)], check=True)

    manifest = root / 'samples.tsv'
    complement = str.maketrans('ACGT', 'TGCA')
    with manifest.open('w', newline='') as handle:
        writer = csv.writer(handle, delimiter='\t')
        writer.writerow(['sample', 'fq1', 'fq2'])
        for sample_id in range(samples):
            sample = f'sample{sample_id:02d}'
            fq1 = reads / f'{sample}_1.fastq.gz'
            fq2 = reads / f'{sample}_2.fastq.gz'
            with gzip.open(fq1, 'wt', compresslevel=1) as r1, gzip.open(fq2, 'wt', compresslevel=1) as r2:
                for pair in range(pairs):
                    gi = rng.randrange(len(genomes))
                    genome = genomes[gi]
                    while True:
                        start = rng.randrange(len(genome) - 350)
                        if not (gi == 0 and sample_id % 2 == 0 and 97000 <= start <= 107000):
                            break
                    fragment = genome[start:start + 350]
                    first = fragment[:150]
                    second = fragment[-150:].translate(complement)[::-1]
                    rid = f'{sample}_{pair}'
                    r1.write(f'@{rid}/1\n{first}\n+\n{"I" * 150}\n')
                    r2.write(f'@{rid}/2\n{second}\n+\n{"I" * 150}\n')
            writer.writerow([sample, fq1, fq2])


def per_sample(row, db, output, threads, samthreads, level, optimized):
    from SGVFinder2 import single_file, get_sample_map
    from pandas import to_pickle

    extra = {'samtools_threads': samthreads, 'compresslevel': level} if optimized else {}
    started = time.perf_counter()
    _, delta = single_file(row['fq1'], row['fq2'], outfol=str(output / 'samples' / row['sample']),
                           dbpath=db, threads=threads, **extra)
    mapping_time = time.perf_counter() - started
    sample_map = get_sample_map(delta, db + '.dlen')
    to_pickle(sample_map, output / f"{row['sample']}.smp")
    return [mapping_time, time.perf_counter() - started - mapping_time]


def run_case(args):
    from SGVFinder2 import work_on_collection

    output = Path(args.output)
    output.mkdir()
    with (Path(args.workdir) / 'samples.tsv').open() as handle:
        rows = list(csv.DictReader(handle, delimiter='\t'))
    db = str(Path(args.workdir) / 'reference')
    sample_started = time.perf_counter()
    if args.batch_mode:
        from SGVFinder2.batch import run_samples
        run_samples(rows, db, output, args.workers, args.threads, args.samthreads, args.level,
                    args.batch_mode, sample_map_only=args.sample_map_only)
        timings = None
    else:
        arguments = [(row, db, output, args.threads, args.samthreads, args.level, args.optimized) for row in rows]
        if args.workers == 1:
            timings = [per_sample(*item) for item in arguments]
        else:
            with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                timings = [task.result() for task in [pool.submit(per_sample, *item) for item in arguments]]
    begin = time.perf_counter()
    vsgv, dsgv = work_on_collection(str(output))
    vsgv.to_pickle(output / 'vsgv.pkl')
    dsgv.to_pickle(output / 'dsgv.pkl')
    metrics = {'sample_batch_s': begin - sample_started,
               'sum_icra_s': sum(t[0] for t in timings) if timings else None,
               'sum_sample_map_s': sum(t[1] for t in timings) if timings else None,
               'collection_s': time.perf_counter() - begin, 'vsgv_shape': list(vsgv.shape),
               'dsgv_shape': list(dsgv.shape)}
    (output / 'stages.json').write_text(json.dumps(metrics))


def measure(command, source, log_path):
    import psutil

    env = os.environ.copy()
    env['PYTHONPATH'] = str(source)
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[key] = '1'
    started = time.perf_counter()
    cpu_path = Path('/sys/fs/cgroup/cpu.stat')
    cpu_before = int(cpu_path.read_text().split('usage_usec ')[1].splitlines()[0]) if cpu_path.exists() else None
    peak = 0
    with log_path.open('w') as log:
        process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=source)
        ps = psutil.Process(process.pid)
        while process.poll() is None:
            rss = 0
            for child in [ps] + ps.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            peak = max(peak, rss)
            time.sleep(0.1)
        if process.returncode != 0:
            raise RuntimeError(f'Case failed: {log_path}\n{log_path.read_text()[-4000:]}')
    cpu_after = int(cpu_path.read_text().split('usage_usec ')[1].splitlines()[0]) if cpu_path.exists() else None
    return {'wall_s': time.perf_counter() - started, 'peak_rss_mib': peak / 2**20,
            'cpu_s': (cpu_after - cpu_before) / 1e6 if cpu_before is not None else None}


def compare_outputs(reference, output):
    import numpy as np
    import pandas as pd

    largest = 0.
    paths = sorted(reference.glob('*.smp'))
    assert paths and len(paths) == len(list(output.glob('*.smp')))
    for path in paths:
        baseline = pd.read_pickle(path)
        candidate = pd.read_pickle(output / path.name)
        assert baseline.keys() == candidate.keys(), path.name
        for name in baseline:
            a = np.asarray(baseline[name])
            b = np.asarray(candidate[name])
            np.testing.assert_allclose(a, b, atol=1e-9, rtol=1e-10)
            largest = max(largest, float(np.max(np.abs(a - b))))
    for name in ('vsgv.pkl', 'dsgv.pkl'):
        a = pd.read_pickle(reference / name).sort_index().sort_index(axis=1)
        b = pd.read_pickle(output / name).sort_index().sort_index(axis=1)
        pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-9, rtol=1e-10)
    return largest


def benchmark(args):
    root = Path(args.workdir).resolve()
    here = Path(__file__).resolve()
    base = Path(args.baseline).resolve()
    opt = Path(args.optimized_source).resolve()
    if not args.reuse:
        root.mkdir()
        env = dict(os.environ, PYTHONPATH=str(base), OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
        subprocess.run([sys.executable, str(here), 'generate', '--workdir', str(root),
                        '--samples', str(args.samples), '--pairs', str(args.pairs)], env=env, check=True, cwd=base)
    cases = [
        ('upstream-serial', base, 1, 4, 3, 9, False, None, False),
        ('upstream-parallel', base, 2, 2, 1, 9, False, None, False),
        ('upstream-4', base, 4, 1, 0, 9, False, None, False),
        ('optimized-serial', opt, 1, 3, 0, 1, True, None, False),
        ('optimized-2', opt, 2, 1, 0, 1, True, None, False),
        ('optimized-4', opt, 4, 1, 0, 1, True, None, False),
        ('optimized-2-gzip9', opt, 2, 1, 0, 9, True, None, False),
        ('optimized-3', opt, 3, 1, 0, 1, True, None, False),
        ('optimized-2x2', opt, 2, 2, 0, 1, True, None, False),
        ('final-disk-4', opt, 4, 1, 0, 1, True, 'disk', False),
        ('final-direct-4', opt, 4, 1, 0, 1, True, 'direct', False),
        ('final-smp-2x2', opt, 2, 2, 1, 1, True, 'direct', True),
        ('final-smp-3', opt, 3, 1, 0, 1, True, 'direct', True),
        ('final-smp-4', opt, 4, 1, 0, 1, True, 'direct', True),
        ('final-smp-1', opt, 1, 4, 3, 1, True, 'direct', True),
    ]
    selected = set(args.only.split(',')) if args.only else {case[0] for case in cases}
    all_results = json.loads(Path(args.report).read_text())['results'] if args.reuse else []
    for repeat in range(args.start_repeat, args.start_repeat + args.repeats):
        for name, source, workers, threads, samthreads, level, optimized, batch_mode, sample_map_only in cases:
            if name not in selected:
                continue
            output = root / f'{name}-{repeat}'
            cmd = [sys.executable, str(here), 'case', '--workdir', str(root), '--output', str(output),
                   '--workers', str(workers), '--threads', str(threads), '--samthreads', str(samthreads),
                   '--level', str(level)]
            if optimized:
                cmd.append('--optimized')
            if batch_mode:
                cmd.extend(['--batch-mode', batch_mode])
            if sample_map_only:
                cmd.append('--sample-map-only')
            metrics = measure(cmd, source, root / f'{name}-{repeat}.log')
            metrics.update(json.loads((output / 'stages.json').read_text()))
            metrics.update({'case': name, 'repeat': repeat, 'workers': workers, 'threads': threads,
                            'samtools_extra': samthreads, 'gzip_level': level,
                            'batch_mode': batch_mode, 'sample_map_only': sample_map_only,
                            'intermediate_mib': sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) / 2**20,
                            'max_smp_abs_diff': compare_outputs(root / 'upstream-serial-0', output)})
            all_results.append(metrics)
            print(json.dumps(metrics), flush=True)
            Path(args.report).write_text(json.dumps({'samples': args.samples, 'pairs_per_sample': args.pairs,
                'input_bytes': sum(p.stat().st_size for p in (root / 'reads').glob('*.gz')),
                'results': all_results}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['generate', 'case', 'benchmark'])
    parser.add_argument('--workdir', required=True)
    parser.add_argument('--baseline')
    parser.add_argument('--optimized-source')
    parser.add_argument('--report')
    parser.add_argument('--samples', type=int, default=8)
    parser.add_argument('--pairs', type=int, default=16000)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--start-repeat', type=int, default=0)
    parser.add_argument('--only', help='Comma-separated benchmark case names')
    parser.add_argument('--reuse', action='store_true', help='Reuse generated input and append to the existing report')
    parser.add_argument('--output')
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--samthreads', type=int, default=0)
    parser.add_argument('--level', type=int, default=1)
    parser.add_argument('--optimized', action='store_true')
    parser.add_argument('--batch-mode', choices=('disk', 'direct'))
    parser.add_argument('--sample-map-only', action='store_true')
    arguments = parser.parse_args()
    if arguments.mode == 'generate':
        create_inputs(Path(arguments.workdir), arguments.samples, arguments.pairs)
    elif arguments.mode == 'case':
        run_case(arguments)
    else:
        benchmark(arguments)
