"""Run the RGB-only DA3 pipeline for a new desktop video job."""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from itertools import takewhile
from pathlib import Path


SCRIPTS = Path(__file__).resolve().parent
MODEL = Path('models/pretrained/depth-anything-3-small')
WINDOW_SIZE = 8
STRIDE = 6
PROCESS_RES = 350
REFERENCE_VIEW = 'saddle_balanced'
MAX_MEDIAN_ERROR = 0.15
MAX_P90_ERROR = 0.4
MAX_DEPTH_FACTOR = 2.5
MASK_SKY = True
CELL_SIZE = 0.04
MESH_PYTHON = SCRIPTS.parent / '.venv-mesh/bin/python'
VOXEL_SIZE_OVER_D = 0.02 / 0.3791218250989914
SIMPLIFY_PLANES = True


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def log(message):
    print(f'[{timestamp()}] {message}', flush=True)


def read_json(path):
    return json.loads(path.read_text())


def check_alignment(report, returncode, window_count):
    windows = report['windows']
    if len(windows) != window_count:
        raise ValueError('alignment report does not cover every reconstructed window')

    accepted = sum(1 for _ in takewhile(lambda window: window['status'] == 'accepted', windows))
    rejected = windows[accepted:]
    if returncode == 0 and report['status'] == 'ok' and not rejected:
        return None
    if not accepted:
        reason = windows[0].get('reason', 'no usable initial window')
        raise ValueError(f'alignment rejected the first window: {reason}')
    if returncode != 1 or report['status'] != 'failed' or not rejected:
        raise ValueError('alignment exit status and report disagree')

    for offset, window in enumerate(rejected):
        # A threshold failure leaves a checked prefix and blocks transform propagation.
        expected = ('previous window rejected; no unchecked transform propagation'
                    if offset else 'overlap residual threshold exceeded')
        if window['status'] != 'rejected' or window.get('reason') != expected:
            raise ValueError(f"alignment failed in window {window['index']}: {window.get('reason', window['status'])}")
    return f"Overlap residual threshold exceeded at window {rejected[0]['index'] + 1}."


def run(run_dir, run_id):
    source = run_dir / 'source/video'
    frames_json = run_dir / 'frames.json'
    image_list = run_dir / 'images.json'
    reconstruction = run_dir / 'input'
    alignment = run_dir / 'alignment.json'
    fusion = run_dir / 'fusion'
    viewer = run_dir / 'viewer.json'
    mesh_dir = run_dir / 'mesh'
    status_file = run_dir / 'status.json'
    started_at = timestamp()
    start = time.monotonic()
    durations = {}
    stage = 'prepare'

    settings = {
        'run_id': run_id,
        'source': str(source),
        'model': str(MODEL.resolve()),
        'target_sample_fps': 4,
        'window_size': WINDOW_SIZE,
        'stride': STRIDE,
        'process_res': PROCESS_RES,
        'ref_view_strategy': REFERENCE_VIEW,
        'max_median_error': MAX_MEDIAN_ERROR,
        'max_p90_error': MAX_P90_ERROR,
        'max_depth_median_factor': MAX_DEPTH_FACTOR,
        'mask_sky': MASK_SKY,
        'cell_size': CELL_SIZE,
        'voxel_size_over_d': VOXEL_SIZE_OVER_D,
        'simplify_planes': SIMPLIFY_PLANES,
        'units': 'relative',
    }
    # The exclusive settings file also prevents another worker from reusing this run.
    with (run_dir / 'settings.json').open('x') as file:
        json.dump(settings, file, indent=2)
        file.write('\n')

    def write_status(state, **details):
        status = {
            'run_id': run_id,
            'state': state,
            'stage': stage,
            'started_at': started_at,
            'updated_at': timestamp(),
            'elapsed_seconds': round(time.monotonic() - start, 3),
            'stage_durations_seconds': durations,
            **details,
        }
        temp = status_file.with_suffix('.json.tmp')
        temp.write_text(json.dumps(status, indent=2) + '\n')
        temp.replace(status_file)

    def step(name, script, *args, allow_rejection=False, python_exe=None):
        nonlocal stage
        stage = name
        write_status('running')
        log(f'Starting {stage}')
        step_start = time.monotonic()
        exe = str(python_exe) if python_exe is not None else sys.executable
        command = [exe, '-u', str(SCRIPTS / script), *map(str, args)]
        result = subprocess.run(command, stderr=subprocess.PIPE, text=True, errors='replace')
        if result.stderr:
            print(result.stderr, end='', file=sys.stderr, flush=True)
        durations[stage] = round(time.monotonic() - step_start, 3)
        log(f'{stage} finished in {durations[stage]:.3f}s (exit {result.returncode})')
        if result.returncode and not (allow_rejection and result.returncode == 1):
            error = result.stderr.strip().splitlines()
            raise RuntimeError(error[-1] if error else f'{stage} exited with code {result.returncode}')
        return result.returncode

    try:
        step('prepare', 'prepare_da3_video.py', source, run_dir)
        images = [frame['image'] for frame in read_json(frames_json)['frames']]
        if len(images) <= WINDOW_SIZE:
            raise ValueError(f'Clip yielded {len(images)} sampled frames. At least {WINDOW_SIZE + 1} are required for two overlapping windows.')
        with image_list.open('x') as file:
            json.dump(images, file)
            file.write('\n')

        step('reconstruct', 'reconstruct_da3.py', '--images-json', image_list,
             '--model', MODEL, '--output', reconstruction, '--window-size', WINDOW_SIZE,
             '--stride', STRIDE, '--process-res', PROCESS_RES, '--ref-view-strategy', REFERENCE_VIEW)
        manifest = read_json(reconstruction / 'run.json')
        window_count = len(manifest.get('windows', manifest.get('pairs', [])))
        if window_count < 2:
            raise ValueError('reconstruction did not produce two overlapping windows')

        returncode = step('align', 'align_da3.py', reconstruction, '--output', alignment,
                          '--max-median-error', MAX_MEDIAN_ERROR, '--max-p90-error', MAX_P90_ERROR,
                          '--max-depth-factor', MAX_DEPTH_FACTOR,
                          *(('--mask-sky',) if MASK_SKY else ()),
                          allow_rejection=True)
        if not alignment.is_file():
            raise RuntimeError(f'alignment exited with code {returncode} without an acceptance report')
        rejection = check_alignment(read_json(alignment), returncode, window_count)
        if rejection:
            log(rejection)

        step('fuse', 'fuse_da3.py', reconstruction, alignment, '--output-dir', fusion)
        step('export', 'export_da3_voxels.py', fusion, '--output', viewer,
             '--run-id', run_id, '--cell-size', CELL_SIZE, '--frames-json', frames_json)
        mesh_python = MESH_PYTHON if MESH_PYTHON.is_file() else sys.executable
        step('mesh', 'export_da3_mesh.py', run_dir, '--output-dir', mesh_dir,
             '--auto-scale', '--voxel-size-over-d', VOXEL_SIZE_OVER_D,
             *(('--simplify-planes',) if SIMPLIFY_PLANES else ()),
             '--run-id', run_id, python_exe=mesh_python)
        if not (mesh_dir / 'map.glb').is_file() or not (mesh_dir / 'mesh-report.json').is_file():
            raise RuntimeError('mesh stage did not publish map.glb and mesh-report.json')
        coverage = read_json(viewer)['coverage']
        partial = (coverage['accepted_windows'] < coverage['total_windows']
                   or coverage['accepted_frames'] < coverage['total_frames'])
        if partial != bool(rejection) or coverage['total_frames'] != len(images):
            raise ValueError('viewer coverage disagrees with the sampled frames or alignment')
        stage = 'done'
        state = 'partial' if partial else 'complete'
        details = {'coverage': coverage}
        if rejection:
            details['message'] = rejection
        write_status(state, **details)
        log(f'Run {state}: {viewer}')
        return 0
    except Exception as error:
        write_status('failed', message=str(error))
        log(f'{stage} failed: {error}')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path, help='Run directory containing source/video')
    parser.add_argument('--run-id', required=True, help='Identity stored in viewer and status JSON')
    args = parser.parse_args()
    return run(args.run_dir.resolve(), args.run_id)


if __name__ == '__main__':
    raise SystemExit(main())
