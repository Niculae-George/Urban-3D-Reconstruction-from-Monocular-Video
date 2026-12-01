"""Decode and select sharp, non-static RGB frames at ~4 fps using source timestamps."""

import argparse
import json
import math
import re
import shutil
import subprocess
import threading
from collections import deque
from fractions import Fraction
from pathlib import Path

import numpy as np


FRAME = re.compile(r'^\[showinfo@(source|picked) .*\] n:\s*(\d+) pts:\s*(\S+)')
TIME_BASE = re.compile(r'^\[showinfo@(?:source|picked) .*\] config in time_base: (\d+/\d+)')
SAMPLE_RATE = 4

ANALYSIS_WIDTH = 320
ANALYSIS_HEIGHT = 180
MIN_BRIGHTNESS = 25.0
MIN_CONTRAST_STD = 12.0
FADE_RAMP_RATIO = 0.55
MIN_ABS_SHARPNESS = 15.0
BLUR_MEDIAN_RATIO = 0.15
MIN_MOTION_MAD = 2.0
CRISP_RETENTION_RATIO = 0.75


def _resolve_ffmpeg() -> str:
    ffmpeg = shutil.which('ffmpeg')
    if ffmpeg:
        return ffmpeg
    from imageio_ffmpeg import get_ffmpeg_exe

    return get_ffmpeg_exe()


def _balanced_select_expr(indices: list[int]) -> str:
    """Build a balanced binary OR tree of eq(n, i) to keep FFmpeg parser depth O(log N)."""
    if not indices:
        raise ValueError('cannot build select expression for empty frame list')
    if len(indices) == 1:
        return f'eq(n,{indices[0]})'
    mid = len(indices) // 2
    return f'({_balanced_select_expr(indices[:mid])}+{_balanced_select_expr(indices[mid:])})'


def _read_exact(stream, nbytes: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < nbytes:
        chunk = stream.read(nbytes - len(chunks))
        if not chunk:
            break
        chunks.extend(chunk)
    return bytes(chunks)


def _analyze_video_frames(ffmpeg: str, video: Path) -> tuple[float, list[dict], deque[str]]:
    """Pass 1: decode gray 320x180 frames to measure timestamps, brightness, sharpness, and motion."""
    filters = (
        'setpts=PTS-STARTPTS,'
        'showinfo@source=checksum=0,'
        f'scale={ANALYSIS_WIDTH}:{ANALYSIS_HEIGHT}:flags=fast_bilinear'
    )
    command = [
        ffmpeg, '-nostdin', '-hide_banner', '-nostats', '-xerror',
        '-protocol_whitelist', 'file',
        '-i', str(video.resolve()), '-map', '0:V:0', '-vf', filters,
        '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'gray', 'pipe:1',
    ]
    diagnostics: deque[str] = deque(maxlen=10)
    timestamps: list[tuple[int, float]] = []
    stderr_errors: list[ValueError] = []

    frame_bytes = ANALYSIS_WIDTH * ANALYSIS_HEIGHT
    raw_stats: list[tuple[float, float, float, np.ndarray]] = []
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
        def _drain_stderr() -> None:
            time_base = source_pts = source_index = None
            assert process.stderr is not None
            for raw_line in process.stderr:
                line = raw_line.decode('utf-8', errors='replace')
                if match := TIME_BASE.match(line):
                    time_base = Fraction(match[1])
                elif match := FRAME.match(line):
                    kind, index_s, pts_s = match.groups()
                    if kind != 'source':
                        continue
                    if pts_s == 'NOPTS' or time_base is None:
                        stderr_errors.append(ValueError('video frame is missing its presentation timestamp'))
                        process.kill()
                        return
                    index, pts = int(index_s), int(pts_s)
                    if source_index is not None and (index != source_index + 1 or pts < source_pts):
                        stderr_errors.append(ValueError('video frame order or timestamp changed during decoding'))
                        process.kill()
                        return
                    source_index, source_pts = index, pts
                    timestamps.append((source_index, float(pts * time_base)))
                elif not line.startswith('[showinfo@'):
                    diagnostics.append(line.rstrip())

        reader = threading.Thread(target=_drain_stderr, daemon=True)
        reader.start()

        assert process.stdout is not None
        while True:
            buf = _read_exact(process.stdout, frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            gray = np.frombuffer(buf, dtype=np.uint8).reshape(ANALYSIS_HEIGHT, ANALYSIS_WIDTH)
            brightness = float(gray.mean())
            contrast_std = float(gray.std())
            g = gray.astype(np.int32)
            lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
            sharpness = float(np.mean(lap * lap))
            thumb = gray[::2, ::2].copy()
            raw_stats.append((brightness, contrast_std, sharpness, thumb))

        reader.join()
        returncode = process.wait()
    if stderr_errors:
        raise stderr_errors[0]
    if returncode:
        raise ValueError('FFmpeg could not decode the RGB video.\n' + '\n'.join(diagnostics))
    if not raw_stats or len(raw_stats) != len(timestamps):
        raise ValueError(
            f'decoded frame count ({len(raw_stats)}) does not match timestamps ({len(timestamps)})'
        )

    records = [
        {
            'source_index': idx,
            'timestamp_seconds': ts,
            'brightness': brightness,
            'contrast_std': contrast_std,
            'sharpness': sharpness,
            'thumb': thumb,
        }
        for (idx, ts), (brightness, contrast_std, sharpness, thumb) in zip(timestamps, raw_stats)
    ]
    return timestamps[-1][1], records, diagnostics


def select_frames(frame_records: list[dict], mode: str = 'smart') -> tuple[list[dict], dict]:
    """Select one representative frame per 1/SAMPLE_RATE-second bucket."""
    if mode not in ('smart', 'first'):
        raise ValueError(f'unsupported selection mode: {mode}')
    if not frame_records:
        raise ValueError('no decoded frames available for selection')

    buckets: dict[int, list[dict]] = {}
    for rec in frame_records:
        bucket_id = int(math.floor(rec['timestamp_seconds'] * SAMPLE_RATE))
        buckets.setdefault(bucket_id, []).append(rec)

    ordered_ids = sorted(buckets.keys())
    total_buckets = len(ordered_ids)

    if mode == 'first':
        selected = [{**buckets[bid][0], 'motion_mad': None} for bid in ordered_ids]
        return selected, {
            'mode': mode,
            'total_buckets': total_buckets,
            'dropped_dark_buckets': 0,
            'dropped_blur_buckets': 0,
            'dropped_static_buckets': 0,
        }

    dropped_dark = 0
    winners: list[dict] = []
    for bid in ordered_ids:
        valid = [
            r for r in buckets[bid]
            if r['brightness'] >= MIN_BRIGHTNESS and r['contrast_std'] >= MIN_CONTRAST_STD
        ]
        if not valid:
            dropped_dark += 1
            continue
        max_sharp = max(r['sharpness'] for r in valid)
        crisp = [r for r in valid if r['sharpness'] >= CRISP_RETENTION_RATIO * max_sharp]
        target_t = (bid + 0.5) / SAMPLE_RATE
        winners.append(
            min(crisp, key=lambda r: (abs(r['timestamp_seconds'] - target_t), -r['sharpness'], r['source_index']))
        )

    if winners:
        med_b = float(np.median([b['brightness'] for b in winners]))
        med_c = float(np.median([b['contrast_std'] for b in winners]))
        while winners and (
            winners[0]['brightness'] < FADE_RAMP_RATIO * med_b
            and winners[0]['contrast_std'] < FADE_RAMP_RATIO * med_c
        ):
            winners.pop(0)
            dropped_dark += 1
        while winners and (
            winners[-1]['brightness'] < FADE_RAMP_RATIO * med_b
            and winners[-1]['contrast_std'] < FADE_RAMP_RATIO * med_c
        ):
            winners.pop()
            dropped_dark += 1

    dropped_blur = 0
    sharp_winners: list[dict] = []
    if winners:
        med_s = float(np.median([b['sharpness'] for b in winners]))
        min_sharp = max(MIN_ABS_SHARPNESS, BLUR_MEDIAN_RATIO * med_s)
        for b in winners:
            if b['sharpness'] < min_sharp:
                dropped_blur += 1
            else:
                sharp_winners.append(b)

    dropped_static = 0
    selected: list[dict] = []
    prev_thumb: np.ndarray | None = None
    for b in sharp_winners:
        if prev_thumb is None:
            selected.append({**b, 'motion_mad': None})
            prev_thumb = b['thumb']
            continue
        mad = float(np.mean(np.abs(b['thumb'].astype(np.int16) - prev_thumb.astype(np.int16))))
        if mad < MIN_MOTION_MAD:
            dropped_static += 1
            continue
        selected.append({**b, 'motion_mad': round(mad, 3)})
        prev_thumb = b['thumb']

    return selected, {
        'mode': mode,
        'total_buckets': total_buckets,
        'dropped_dark_buckets': dropped_dark,
        'dropped_blur_buckets': dropped_blur,
        'dropped_static_buckets': dropped_static,
    }


def _extract_selected_frames(
    ffmpeg: str,
    video: Path,
    frames_dir: Path,
    selected: list[dict],
) -> list[dict]:
    """Pass 2: extract only the selected source indices as full-resolution RGB PNGs."""
    expr = _balanced_select_expr([item['source_index'] for item in selected])
    filters = f"setpts=PTS-STARTPTS,select='{expr}',showinfo@picked=checksum=0"
    command = [
        ffmpeg, '-nostdin', '-hide_banner', '-nostats', '-xerror', '-protocol_whitelist', 'file',
        '-i', str(video.resolve()), '-map', '0:V:0', '-vf', filters, '-fps_mode', 'passthrough',
        '-pix_fmt', 'rgb24', '-start_number', '0', '%06d.png',
    ]
    extracted_indices: list[int] = []
    diagnostics: deque[str] = deque(maxlen=10)
    with subprocess.Popen(command, cwd=frames_dir, stderr=subprocess.PIPE, text=True,
                          errors='replace') as process:
        assert process.stderr is not None
        for line in process.stderr:
            if match := FRAME.match(line):
                kind, index_s, _ = match.groups()
                if kind == 'picked':
                    extracted_indices.append(int(index_s))
            elif not line.startswith('[showinfo@'):
                diagnostics.append(line.rstrip())
        if process.wait():
            raise ValueError('FFmpeg failed while extracting selected frames.\n' + '\n'.join(diagnostics))

    if len(extracted_indices) != len(selected):
        raise ValueError(
            f'extracted frame count ({len(extracted_indices)}) differs from selected ({len(selected)})'
        )
    frames = []
    for out_idx, item in enumerate(selected):
        image_path = frames_dir / f'{out_idx:06d}.png'
        if not image_path.is_file():
            raise ValueError(f'video failed to save selected frame {image_path}')
        frames.append({
            'image': str(image_path),
            'source_index': int(item['source_index']),
            'timestamp_seconds': float(item['timestamp_seconds']),
            'sharpness': round(float(item['sharpness']), 2),
            'motion_mad': item['motion_mad'],
        })
    return frames


def prepare(video: Path, run_dir: Path, mode: str = 'smart') -> dict:
    ffmpeg = _resolve_ffmpeg()
    if not video.is_file():
        raise ValueError(f'video does not exist: {video}')
    output = run_dir / 'frames.json'
    if output.exists():
        raise ValueError(f'frame manifest already exists: {output}')
    frames_dir = run_dir.resolve() / 'frames'
    frames_dir.mkdir(parents=True, exist_ok=True)

    duration_seconds, frame_records, _ = _analyze_video_frames(ffmpeg, video)
    selected, stats = select_frames(frame_records, mode=mode)
    if not selected:
        raise ValueError('video yielded no usable frames after filtering')

    frames = _extract_selected_frames(ffmpeg, video, frames_dir, selected)
    manifest = {
        'sample_rate': SAMPLE_RATE,
        'duration_seconds': duration_seconds,
        'selection': {
            'mode': stats['mode'],
            'decoded_frames': len(frame_records),
            'total_buckets': stats['total_buckets'],
            'selected_frames': len(frames),
            'dropped_dark_buckets': stats['dropped_dark_buckets'],
            'dropped_blur_buckets': stats['dropped_blur_buckets'],
            'dropped_static_buckets': stats['dropped_static_buckets'],
        },
        'frames': frames,
    }
    with output.open('x') as file:
        json.dump(manifest, file, indent=2, allow_nan=False)
        file.write('\n')
    print(
        f"Selected {len(frames)} of {len(frame_records)} RGB frames over {duration_seconds:.3f} s "
        f"(mode={mode}, dropped dark={stats['dropped_dark_buckets']}, "
        f"blur={stats['dropped_blur_buckets']}, static={stats['dropped_static_buckets']})"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('run_dir', type=Path)
    parser.add_argument('--mode', choices=('smart', 'first'), default='smart',
                        help='Frame selection strategy per 250ms bucket (default: smart)')
    args = parser.parse_args()
    try:
        prepare(args.video, args.run_dir, mode=args.mode)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
