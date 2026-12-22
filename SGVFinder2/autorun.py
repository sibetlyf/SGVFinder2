"""Linux cohort runner with measured configuration search and resumable checkpoints."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import psutil

from .batch import read_manifest


GIB = 1024 ** 3


def atomic_json(path, data):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True), encoding='utf-8')
    os.replace(temporary, path)


def resources(fraction):
    cpus = len(os.sched_getaffinity(0))
    available = psutil.virtual_memory().available
    cgroup = Path('/sys/fs/cgroup')
    memberships = Path('/proc/self/cgroup').read_text().splitlines()
    for line in memberships:
        if line.startswith('0::'):
            candidate = cgroup / line.split('::', 1)[1].lstrip('/')
            if candidate.is_dir():
                cgroup = candidate
            break
    while str(cgroup).startswith('/sys/fs/cgroup'):
        quota = cgroup / 'cpu.max'
        if quota.is_file():
            q, period = quota.read_text().split()
            if q != 'max':
                cpus = min(cpus, max(1, int(q) // int(period)))
        maximum, current = cgroup / 'memory.max', cgroup / 'memory.current'
        if maximum.is_file() and current.is_file():
            limit = maximum.read_text().strip()
            if limit != 'max':
                available = min(available, max(0, int(limit) - int(current.read_text())))
        if cgroup == Path('/sys/fs/cgroup'):
            break
        cgroup = cgroup.parent
    # Legacy cgroup v1 mounts are common on older HPC nodes.
    for membership in memberships:
        _, controllers, relative = membership.split(':', 2)
        if 'cpu' in controllers.split(','):
            for name in ('cpu', 'cpu,cpuacct', 'cpuacct,cpu'):
                directory = Path('/sys/fs/cgroup') / name / relative.lstrip('/')
                quota, period = directory / 'cpu.cfs_quota_us', directory / 'cpu.cfs_period_us'
                if quota.is_file() and period.is_file() and int(quota.read_text()) > 0:
                    cpus = min(cpus, max(1, int(quota.read_text()) // int(period.read_text())))
        if 'memory' in controllers.split(','):
            directory = Path('/sys/fs/cgroup/memory') / relative.lstrip('/')
            maximum, current = directory / 'memory.limit_in_bytes', directory / 'memory.usage_in_bytes'
            if maximum.is_file() and current.is_file():
                available = min(available, max(0, int(maximum.read_text()) - int(current.read_text())))
    return max(1, cpus), int(available * fraction)


def file_signature(path):
    path = Path(path).resolve()
    stat = path.stat()
    return [str(path), stat.st_size, stat.st_mtime_ns]


def dataset_signature(rows, db, options):
    files = [file_signature(row[key]) for row in rows for key in ('fq1', 'fq2') if row[key]]
    prefix = Path(db)
    for suffix in ('.dlen', '.dests', '.lengths'):
        files.append(file_signature(str(prefix) + suffix))
    indexes = sorted(prefix.parent.glob(prefix.name + '.*.bt2*'))
    if len(indexes) != 6:
        raise ValueError(f'Expected six Bowtie2 index files for {db}')
    files.extend(file_signature(path) for path in indexes)
    identity = {'samples': [row['sample'] for row in rows], 'files': files, 'options': options}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def write_manifest(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['sample', 'fq1', 'fq2'], delimiter='\t', extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def sample_size(row):
    return sum(Path(row[k]).stat().st_size for k in ('fq1', 'fq2') if row[k])


def pilot_rows(rows, count, reads, directory):
    """Copy bounded prefixes of real samples, spread across input sizes."""
    directory.mkdir(exist_ok=True)
    ordered = sorted(rows, key=sample_size)
    selected = [ordered[round(i * (len(ordered) - 1) / max(1, count - 1))] for i in range(count)]
    output = []
    for idx, row in enumerate(selected):
        result = {'sample': row['sample'], 'fq2': None}
        counts = []
        for key in ('fq1', 'fq2'):
            source = row[key]
            if not source:
                continue
            target = directory / f'pilot{idx}_{key[-1]}.fastq.gz'
            opener = gzip.open if source.endswith('.gz') else open
            nlines = 0
            with opener(source, 'rb') as f, gzip.open(target, 'wb', compresslevel=1) as out:
                for line in f:
                    out.write(line)
                    nlines += 1
                    if nlines == reads * 4:
                        break
            if nlines == 0 or nlines % 4:
                raise ValueError(f'Invalid FASTQ record count in {source}')
            counts.append(nlines)
            result[key] = str(target)
        if len(set(counts)) != 1:
            raise ValueError(f'FASTQ mates have different pilot record counts for {row["sample"]}')
        output.append(result)
    return output


def configurations(cpu, worker_limit, samples, max_threads):
    maximum = min(cpu, worker_limit, samples)
    counts = sorted({1, max(1, maximum // 4), max(1, maximum // 2),
                     max(1, 3 * maximum // 4), maximum})
    return [{'workers': w, 'threads': max(1, min(max_threads, cpu // w)), 'samtools': 0} for w in counts]


def batch_command(manifest, db, output, config, options):
    command = [sys.executable, '-m', 'SGVFinder2.batch', '--manifest', str(manifest),
               '--db', db, '--outfol', str(output), '--workers', str(config['workers']),
               '--threads', str(config['threads']), '--samtools-threads', str(config['samtools']),
               '--x-coverage', str(options['x_coverage']), '--rate-param', str(options['rate_param'])]
    if not options['keep_jsdel']:
        command.append('--sample-map-only')
    if options['consider_lengths']:
        command.append('--consider-lengths')
    if options['use_theta']:
        command.append('--use-theta')
    return command


def terminate_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    # The group may still contain worker grandchildren even after its leader exits.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_measured(command, log, metric_path, limit, initial_peak=0):
    started = time.monotonic()
    peak = initial_peak
    status = 'failed'
    env = os.environ.copy()
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        env[variable] = '1'
    with log.open('a', buffering=1) as handle:
        process = subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT,
                                   env=env, start_new_session=True)
        root = psutil.Process(process.pid)
        try:
            while process.poll() is None:
                rss = 0
                try:
                    children = [root] + root.children(recursive=True)
                except psutil.NoSuchProcess:
                    children = []
                for child in children:
                    try:
                        rss += child.memory_info().rss
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                if rss > peak:
                    peak = rss
                    atomic_json(metric_path, {'status': 'running', 'peak_bytes': peak})
                if rss > limit:
                    status = 'memory-limit'
                    terminate_group(process)
                    break
                time.sleep(0.2)
            else:
                status = 'ok' if process.returncode == 0 else 'failed'
        except (KeyboardInterrupt, InterruptedError):
            status = 'interrupted'
            terminate_group(process)
            raise
        finally:
            if process.poll() is None:
                terminate_group(process)
            metrics = {'status': status, 'peak_bytes': peak, 'seconds': time.monotonic() - started,
                       'returncode': process.returncode}
            atomic_json(metric_path, metrics)
    return metrics


def collect_results(manifest, output, options):
    from pandas import read_pickle
    from .svfinder import work_on_collection

    samples = {r['sample']: read_pickle(output / (r['sample'] + '.smp')) for r in read_manifest(manifest)}
    vsgv, dsgv = work_on_collection(samples, x_coverage=options['x_coverage'],
                                    rate_param=options['rate_param'], min_samp_cutoff=options['min_samp_cutoff'])
    for name, frame in [('vsgv.pkl', vsgv), ('dsgv.pkl', dsgv)]:
        temporary = output / (name + '.tmp')
        frame.to_pickle(temporary)
        os.replace(temporary, output / name)


def run(args):
    import fcntl

    rows = read_manifest(args.manifest)
    db = str(Path(args.db).resolve())
    output = Path(args.outfol).resolve()
    output.mkdir(parents=True, exist_ok=True)
    internal = output / '.sgv-run'
    internal.mkdir(exist_ok=True)
    options = {k: getattr(args, k) for k in ('keep_jsdel', 'use_theta', 'consider_lengths',
                                             'x_coverage', 'rate_param', 'min_samp_cutoff')}
    signature = dataset_signature(rows, db, options)
    state_path = internal / 'state.json'
    with (internal / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state['signature'] != signature:
                raise ValueError('Inputs or scientific parameters changed; use a new output directory')
        else:
            if any(p.name != '.sgv-run' for p in output.iterdir()):
                raise ValueError('First autorun requires an empty output directory')
            state = {'signature': signature, 'phase': 'calibrate', 'trials': [], 'options': options}
            atomic_json(state_path, state)
        manifest = internal / 'manifest.tsv'
        write_manifest(manifest, rows)
        cpu, budget = resources(args.memory_fraction)
        if args.max_workers:
            cpu = min(cpu, args.max_workers * args.max_threads)
        state['resources'] = {'cpu_slots': cpu, 'memory_budget_bytes': budget}
        atomic_json(state_path, state)
        print(f'CPU slots={cpu}, available job RAM budget={budget / GIB:.2f} GiB', flush=True)
        if budget <= 0:
            raise RuntimeError('No available memory within the selected budget')
        if state['phase'] == 'done' and all((output / f).is_file() for f in ('vsgv.pkl', 'dsgv.pkl')):
            print('Cohort already completed', flush=True)
            return

        if 'worker_peak' not in state:
            if args.worker_memory_gib:
                state['worker_peak'] = int(args.worker_memory_gib * GIB)
            else:
                largest = max(rows, key=sample_size)
                cal_manifest = internal / 'calibration.tsv'
                write_manifest(cal_manifest, [largest])
                metrics_path = internal / 'calibration.json'
                prior_peak = json.loads(metrics_path.read_text()).get('peak_bytes', 0) if metrics_path.exists() else 0
                if (output / (largest['sample'] + '.smp')).is_file() and prior_peak:
                    measured = {'status': 'ok', 'peak_bytes': prior_peak}
                else:
                    print(f'Calibrating real largest sample: {largest["sample"]}', flush=True)
                    measured = run_measured(batch_command(cal_manifest, db, output,
                        {'workers': 1, 'threads': min(cpu, args.max_threads), 'samtools': 0}, options),
                        internal / 'calibration.log', metrics_path, budget, prior_peak)
                    measured['peak_bytes'] = max(prior_peak, measured['peak_bytes'])
                if measured['status'] != 'ok':
                    raise RuntimeError(f'Calibration {measured["status"]}; inspect calibration.log and rerun')
                state['worker_peak'] = math.ceil(measured['peak_bytes'] * 1.25)
            state['phase'] = 'tune'
            atomic_json(state_path, state)

        limit = min(cpu, args.max_workers or cpu, budget // max(1, state['worker_peak']))
        if limit < 1:
            # The measured real sample completed; allow one worker under live monitoring.
            limit = 1
        remaining = [r for r in rows if not (output / (r['sample'] + '.smp')).is_file()]
        if remaining and ('configuration' not in state or args.retune):
            count = min(len(rows), args.pilot_samples or cpu)
            candidates = configurations(cpu, min(limit, len(remaining)), count, args.max_threads)
            pilot_identity = {'count': count, 'reads': args.pilot_reads, 'candidates': candidates}
            if args.retune or state.get('pilot_identity') != pilot_identity:
                state['trials'] = []
                state['pilot_identity'] = pilot_identity
                atomic_json(state_path, state)
            probes = pilot_rows(rows, count, args.pilot_reads, internal / 'pilot-inputs')
            probe_manifest = internal / 'pilot.tsv'
            write_manifest(probe_manifest, probes)
            for config in candidates:
                if any(t['config'] == config and t['status'] == 'ok' for t in state['trials']):
                    continue
                folder = internal / f'trial-{time.time_ns()}'
                folder.mkdir()
                print(f'Testing {config}', flush=True)
                measured = run_measured(batch_command(probe_manifest, db, folder / 'results', config, options),
                                        folder / 'run.log', folder / 'metrics.json', budget)
                state['trials'].append(dict(measured, config=config, folder=str(folder)))
                atomic_json(state_path, state)
            valid = [t for t in state['trials'] if t['status'] == 'ok' and t['config'] in candidates]
            if not valid:
                raise RuntimeError('No pilot configuration completed successfully; inspect pilot logs')
            state['configuration'] = min(valid, key=lambda t: t['seconds'])['config']
            state['phase'] = 'process'
            atomic_json(state_path, state)

        if 'configuration' in state:
            # Trial results are disposable; keep metrics and logs for reproducibility.
            for trial in internal.glob('trial-*'):
                trial_output = trial / 'results'
                if trial_output.is_dir():
                    shutil.rmtree(trial_output)
            if (internal / 'pilot-inputs').is_dir():
                shutil.rmtree(internal / 'pilot-inputs')

        while remaining:
            config = dict(state['configuration'])
            config['workers'] = min(config['workers'], limit, len(remaining))
            config['threads'] = max(1, min(config['threads'], cpu // config['workers']))
            print(f'Processing {len(remaining)} unfinished samples with {config}', flush=True)
            metrics = run_measured(batch_command(manifest, db, output, config, options),
                                   internal / 'processing.log', internal / 'processing.json', budget)
            remaining = [r for r in rows if not (output / (r['sample'] + '.smp')).is_file()]
            state['completed_samples'] = len(rows) - len(remaining)
            if metrics['status'] == 'memory-limit' and config['workers'] > 1:
                limit = max(1, config['workers'] // 2)
                state['configuration'] = dict(config, workers=limit)
                atomic_json(state_path, state)
                continue
            atomic_json(state_path, state)
            if metrics['status'] != 'ok' or remaining:
                raise RuntimeError(f'Processing {metrics["status"]}; inspect processing.log and rerun')

        state['phase'] = 'collect'
        atomic_json(state_path, state)
        command = [sys.executable, '-c', 'import json,sys; from pathlib import Path; '
                   'from SGVFinder2.autorun import collect_results; '
                   'collect_results(Path(sys.argv[1]),Path(sys.argv[2]),json.loads(sys.argv[3]))',
                   str(manifest), str(output), json.dumps(options)]
        metrics = run_measured(command, internal / 'collection.log', internal / 'collection.json', budget)
        if metrics['status'] != 'ok':
            raise RuntimeError(f'Collection {metrics["status"]}; inspect collection.log and rerun')
        state['phase'] = 'done'
        state['completed_samples'] = len(rows)
        atomic_json(state_path, state)
        print(f'Completed {len(rows)} samples: {output / "vsgv.pkl"}, {output / "dsgv.pkl"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--db', required=True)
    parser.add_argument('--outfol', required=True)
    parser.add_argument('--pilot-reads', type=int, default=25000)
    parser.add_argument('--pilot-samples', type=int)
    parser.add_argument('--max-workers', type=int)
    parser.add_argument('--max-threads', type=int, default=16)
    parser.add_argument('--memory-fraction', type=float, default=0.8)
    parser.add_argument('--worker-memory-gib', type=float, help='Skip largest-sample calibration with known peak RAM')
    parser.add_argument('--retune', action='store_true')
    parser.add_argument('--keep-jsdel', action='store_true')
    parser.add_argument('--use-theta', action='store_true')
    parser.add_argument('--consider-lengths', action='store_true')
    parser.add_argument('--x-coverage', type=float, default=0.01)
    parser.add_argument('--rate-param', type=int, default=10)
    parser.add_argument('--min-samp-cutoff', type=int, default=2)
    args = parser.parse_args()
    if not (0 < args.memory_fraction <= 1) or args.pilot_reads < 1 or args.max_threads < 1 or any(
            value is not None and value <= 0 for value in (args.pilot_samples, args.max_workers, args.worker_memory_gib)):
        parser.error('Resources and pilot limits must be positive; memory fraction must be at most one')

    def interrupt(*_):
        raise InterruptedError('Termination requested')

    signal.signal(signal.SIGTERM, interrupt)
    try:
        run(args)
    except (KeyboardInterrupt, InterruptedError):
        print('Interrupted; rerun the same command to resume.', file=sys.stderr)
        return 130
    return 0


if __name__ == '__main__':
    sys.exit(main())
