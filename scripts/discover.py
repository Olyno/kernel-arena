"""Generate local challengers. Measurements are advisory, never leaderboard updates."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'

import bench


# Only vary independent scheduling decisions. Never change reductions or precision.
CPU_LOOPS = {
    'short_conv': 'for (int t = 0; t < rows; ++t)',
    'wht_hadamard': 'for (int j = 0; j < step; ++j)',
}
CUDA_KNOBS = {
    'coal4_sqrtsoftplus_router': ('const int warps_per_blk = 4;', (1, 2, 3)),
    'csa2_indexer_sparse_attn': ('constexpr int HEAD_TILE = 8;', (4, 2, 1)),
}


def variants(algo, backend, source):
    if backend == 'cpu':
        anchor = CPU_LOOPS[algo]
        replacements = [f'\n#pragma GCC unroll {n}\n{anchor}' for n in (2, 4, 8)]
    else:
        anchor, values = CUDA_KNOBS[algo]
        replacements = [f'{anchor.rsplit(" ", 1)[0]} {n};' for n in values]
    if source.count(anchor) != 1:
        raise ValueError('Champion changed; review the transformation before searching')
    for replacement in replacements:
        yield source.replace(anchor, replacement)


def host_available():
    for line in Path('/proc/meminfo').read_text().splitlines():
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) * 1024
    return 0


def device_identity():
    def query(fields):
        output = subprocess.check_output(
            ['nvidia-smi', fields, '--format=csv,noheader,nounits'], text=True, timeout=5
        )
        return output.strip().splitlines()

    rows = query('--query-gpu=uuid,driver_version,name,utilization.gpu,memory.free')
    if len(rows) != 1 or query('--query-compute-apps=pid'):
        return None
    uuid, driver, name, utilization, free = map(str.strip, rows[0].split(','))
    if not utilization.isdigit() or int(utilization) > 5:
        return None
    # Unified memory devices expose host headroom instead of a separate VRAM pool.
    if 'GB10' not in name and (not free.isdigit() or int(free) < 4096):
        return None
    return uuid, driver


def check_output(out, reference, tolerances):
    finite, absolute, relative, reason = bench.compute_errors(out, reference)
    if not finite or absolute > tolerances['max_abs_err'] or relative > tolerances['rel_l2']:
        raise ValueError(f'Oracle mismatch: {reason}, abs={absolute}, rel={relative}')


def measure(algo, spec, backend, champion, candidate):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        oracle = bench.compile_c_runner(algo, spec, champion.parent.parent / 'cpu/champion.c', root, 'ref')
        if backend == 'cpu':
            runners = [oracle, bench.compile_c_runner(algo, spec, candidate, root, 'candidate')]
        else:
            runners = []
            for tag, path in [('base', champion), ('candidate', candidate)]:
                build = bench.compile_cuda_shared_runner(algo, spec, backend, path, root, tag)
                if not build['compiled'] or build.get('spills_bytes') != 0:
                    raise ValueError(f'Compilation or spill rejection: {build.get("reason")}')
                runners.append(Path(build['so_path']))

        target = bench.resolve_bench_shape(spec)
        for shape in [spec['shapes']['verify'], target]:
            inputs = bench.generate_inputs_from_spec(spec, shape)
            reference = oracle[1](oracle[0](inputs))
            outputs = []
            times = []
            for runner in runners:
                if backend == 'cpu':
                    prepare, run = runner
                    args = prepare(inputs)
                    outputs.append(run(args))
                    if shape == target:
                        elapsed, _ = bench.measure_median_us(run, args, warmup=3, iters=11)
                        times.append(elapsed)
                else:
                    result = bench.execute_cuda_runner(runner, spec, inputs, shape, 3, 11, verify_shape=shape)
                    if not result['ok'] or result['bench_shape_used'] != shape:
                        raise ValueError(result.get('reason', 'Timing shape mismatch'))
                    outputs.append(result['out'])
                    times.append(result['bench_gpu_us'])
                check_output(outputs[-1], reference, spec['tolerances'])
            if memoryview(outputs[0]).cast('B') != memoryview(outputs[1]).cast('B'):
                raise ValueError('Candidate differs from champion bits')
        if not all(math.isfinite(us) and us > 0 for us in times):
            raise ValueError('Invalid target timing')
        return {'champion_us': times[0], 'candidate_us': times[1], 'speedup': times[0] / times[1]}


def search(algo, backend, output, limit):
    category, name, directory, spec = bench.resolve_algorithm(algo)
    supported = CPU_LOOPS if backend == 'cpu' else CUDA_KNOBS
    if name not in supported:
        raise ValueError(f'No {backend} search space for {name}; choose from {sorted(supported)}')
    champion = directory / 'backends' / backend / bench.BACKEND_CHAMPION_FILE[backend]
    source = champion.read_text()
    root = output / category / name / backend
    root.mkdir(parents=True, exist_ok=True)
    candidates = []
    for code in variants(name, backend, source):
        path = root / (hashlib.sha256(code.encode()).hexdigest() + champion.suffix)
        bench._atomic_write_text(path, code)
        candidates.append(path)
    report = {'planned': [str(p) for p in candidates], 'ranked': [], 'rejected': []}
    if not limit:
        return report

    reserve = (2 if backend == 'cpu' else 8) * 1024**3
    if host_available() < reserve:
        return {**report, 'deferred': 'host memory'}
    device = platform.processor() if backend == 'cpu' else device_identity()
    if device is None:
        return {**report, 'deferred': 'device unavailable or busy'}
    compiler = (shutil.which('gcc') or shutil.which('clang')) if backend == 'cpu' else shutil.which('nvcc')
    if not compiler:
        raise RuntimeError('Compiler unavailable')
    identity = hashlib.sha256(json.dumps([platform.uname(), device, bench._get_tool_version(compiler),
                                        source, spec], sort_keys=True).encode())
    for path in [Path(bench.__file__), Path(__file__), directory / 'backends/cpu/champion.c']:
        identity.update(path.read_bytes())
    results = root / identity.hexdigest()
    results.mkdir(exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for path in candidates:
            record = results / f'{path.stem}.json'
            if record.exists():
                row = json.loads(record.read_text())
            elif limit > 0:
                if host_available() < reserve:
                    report['deferred'] = 'host memory'
                    break
                try:
                    row = measure(name, spec, backend, champion, path)
                except ValueError as exc:
                    row = {'error': str(exc)}
                bench._atomic_write_text(record, json.dumps(row))
                limit -= 1
            else:
                continue
            bucket = 'rejected' if 'error' in row else 'ranked'
            report[bucket].append({'path': str(path), **row})
    report['ranked'].sort(key=lambda row: row['speedup'], reverse=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('algo')
    parser.add_argument('output', type=Path, help='Private search directory outside the checkout')
    parser.add_argument('--backend', choices=['cpu', 'cuda_sm121'], default='cpu')
    parser.add_argument('--run', action='store_true', help='Measure one new candidate; device runs require exclusive access')
    args = parser.parse_args()
    if args.output.resolve().is_relative_to(bench.ARENA_ROOT.resolve()):
        parser.error('Choose an output directory outside the Arena checkout')
    if args.run:
        os.environ['ARENA_STRICT_PTX'] = '1'
        os.environ['OMP_NUM_THREADS'] = '1'
        os.nice(10)
    print(json.dumps(search(args.algo, args.backend, args.output, int(args.run)), indent=2))


if __name__ == '__main__':
    main()
