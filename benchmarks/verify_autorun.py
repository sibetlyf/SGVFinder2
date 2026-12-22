"""Exercise SIGTERM, resume, complete cohort, and idempotent rerun on existing test inputs."""

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from synthetic_benchmark import compare_outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True, help='Directory from packed_benchmark end-to-end')
    p.add_argument('--output', required=True)
    p.add_argument('--report', required=True)
    args = p.parse_args()
    data, output = Path(args.data).resolve(), Path(args.output).resolve()
    launcher = Path(__file__).resolve().parent.parent / 'run-sgvfinder.sh'
    env = dict(os.environ, SGV_PYTHON=sys.executable, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    env.pop('PYTHONPATH', None)
    command = ['bash', str(launcher), '--manifest', str(data / 'samples.tsv'), '--db',
               str(data / 'reference'), '--outfol', str(output), '--pilot-reads', '12000', '--pilot-samples', '4']
    state_path = output / '.sgv-run' / 'state.json'
    log_path = output.parent / 'autorun-test.log'
    with log_path.open('w') as log:
        process = subprocess.Popen(command, env=env, cwd=output.parent, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 120
        try:
            while time.monotonic() < deadline and process.poll() is None:
                if state_path.is_file():
                    state = json.loads(state_path.read_text())
                    if state['phase'] == 'tune' and list(output.glob('*.smp')):
                        break
                time.sleep(0.2)
            else:
                raise RuntimeError(f'Runner did not reach tuning: {log_path.read_text()[-3000:]}')
            completed_before = {f.name: f.stat().st_mtime_ns for f in output.glob('*.smp')}
            process.send_signal(signal.SIGTERM)
            assert process.wait(timeout=30) == 130
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)
        subprocess.run(command, env=env, cwd=output.parent, stdout=log, stderr=subprocess.STDOUT, check=True)
        state = json.loads(state_path.read_text())
        assert state['phase'] == 'done'
        assert state['completed_samples'] == 8
        assert all((output / f).stat().st_mtime_ns == stamp for f, stamp in completed_before.items())
        largest_error = compare_outputs(data / 'previous-0', output)
        final_stamps = {f: (output / f).stat().st_mtime_ns for f in ('vsgv.pkl', 'dsgv.pkl')}
        subprocess.run(command, env=env, cwd=output.parent, stdout=log, stderr=subprocess.STDOUT, check=True)
        assert all((output / f).stat().st_mtime_ns == stamp for f, stamp in final_stamps.items())
    result = {'termination_exit': 130, 'completed_before_interrupt': len(completed_before),
              'completed_samples': state['completed_samples'], 'resume_preserved_sample_checkpoints': True,
              'configuration': state['configuration'], 'final_rerun_preserved_matrices': True,
              'max_smp_abs_diff': largest_error, 'trials': [{k: t[k] for k in ('config', 'seconds', 'peak_bytes', 'status')}
                                                         for t in state['trials']]}
    Path(args.report).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
