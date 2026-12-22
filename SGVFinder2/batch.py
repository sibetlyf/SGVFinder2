"""Run ICRA and sample-map generation for independent samples in parallel."""

import argparse
import csv
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .icra import single_file


def read_manifest(path):
    with open(path, newline='') as source:
        rows = list(csv.DictReader(source, delimiter='\t'))
    seen = set()
    for row in rows:
        name = row['sample']
        if not name or name in ('.', '..') or '/' in name or '\\' in name or name in seen:
            raise ValueError(f'Invalid or duplicate sample name: {name!r}')
        seen.add(name)
        row['fq1'] = str(Path(row['fq1']).resolve())
        row['fq2'] = str(Path(row['fq2']).resolve()) if row.get('fq2') else None
        if not Path(row['fq1']).is_file() or (row['fq2'] and not Path(row['fq2']).is_file()):
            raise FileNotFoundError(f'Missing FASTQ for {name}')
    if not rows:
        raise ValueError('Manifest contains no samples')
    return rows


def _run_sample(row, db, output, threads, samtools_threads, compresslevel, options):
    name = row['sample']
    result = output / f'{name}.smp'
    if result.is_file():
        return result
    sample_dir = output / 'samples' / name
    single_file(row['fq1'], row['fq2'], outfol=str(sample_dir), dbpath=db,
                threads=threads, samtools_threads=samtools_threads,
                compresslevel=compresslevel, sample_map_output=result, **options)
    return result


def run_samples(rows, db, output, workers, threads=1, samtools_threads=0,
                compresslevel=1, pmp_mode='direct', mmap_index=True, **options):
    if workers < 1 or threads < 1 or samtools_threads < 0:
        raise ValueError('Invalid worker or thread count')
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    db = str(Path(db).resolve())
    options = dict(options, pmp_mode=pmp_mode, mmap_index=mmap_index)
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                     'NUMEXPR_NUM_THREADS'):
        os.environ.setdefault(variable, '1')

    if workers == 1:
        return [_run_sample(row, db, output, threads, samtools_threads, compresslevel, options)
                for row in rows]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks = [pool.submit(_run_sample, row, db, output, threads, samtools_threads,
                             compresslevel, options) for row in rows]
        return [task.result() for task in tasks]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, help='TSV with sample, fq1 and optional fq2 columns')
    parser.add_argument('--db', required=True, help='Database prefix')
    parser.add_argument('--outfol', required=True)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--threads', type=int, default=1, help='Bowtie2 threads per sample')
    parser.add_argument('--samtools-threads', type=int, default=0, help='Additional compression threads per sample')
    parser.add_argument('--compresslevel', type=int, choices=range(1, 10), default=1)
    parser.add_argument('--pmp-mode', choices=('direct', 'disk'), default='direct',
                        help='Stream BAM to ICRA or keep a compressed PMP checkpoint')
    parser.add_argument('--sample-map-only', action='store_true',
                        help='Write SMP and abundance results without serializing read-level JSDEL')
    parser.add_argument('--no-mmap-index', action='store_true', help='Disable shared memory-mapped Bowtie2 index')
    parser.add_argument('--x-coverage', type=float, default=0.01)
    parser.add_argument('--rate-param', type=int, default=10)
    parser.add_argument('--consider-lengths', action='store_true')
    parser.add_argument('--use-theta', action='store_true')
    args = parser.parse_args()
    results = run_samples(read_manifest(args.manifest), args.db, args.outfol, args.workers,
                          args.threads, args.samtools_threads, args.compresslevel, args.pmp_mode,
                          not args.no_mmap_index,
                          consider_lengths=args.consider_lengths, use_theta=args.use_theta,
                          x_coverage=args.x_coverage, rate_param=args.rate_param,
                          sample_map_only=args.sample_map_only)
    print(f'Finished {len(results)} samples')


if __name__ == '__main__':
    main()
