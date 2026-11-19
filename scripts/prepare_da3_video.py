"""Decode approximately four RGB frames per second using source timestamps."""

import argparse
import json
import re
import shutil
import subprocess
from collections import deque
from fractions import Fraction
from pathlib import Path


FRAME = re.compile(r'^\[showinfo@(source|picked) .*\] n:\s*(\d+) pts:\s*(\S+)')
TIME_BASE = re.compile(r'^\[showinfo@source .*\] config in time_base: (\d+/\d+)')
SAMPLE_RATE = 4


def prepare(video, run_dir):
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = get_ffmpeg_exe()
    if not video.is_file():
        raise ValueError(f'video does not exist: {video}')
    output = run_dir / 'frames.json'
    if output.exists():
        raise ValueError(f'frame manifest already exists: {output}')
    frames_dir = run_dir.resolve() / 'frames'
    frames_dir.mkdir()

    # Pick the first available frame in each presentation-time quarter-second.
    expression = f'isnan(prev_selected_t)+gte(floor(t*{SAMPLE_RATE}),floor(prev_selected_t*{SAMPLE_RATE})+1)'
    filters = (f"setpts=PTS-STARTPTS,showinfo@source=checksum=0,select='{expression}',"
               'showinfo@picked=checksum=0')
    command = [ffmpeg, '-nostdin', '-hide_banner', '-nostats', '-xerror', '-protocol_whitelist', 'file',
               '-i', str(video.resolve()), '-map', '0:V:0', '-vf', filters, '-fps_mode', 'passthrough',
               '-pix_fmt', 'rgb24', '-start_number', '0', '%06d.png']
    frames, diagnostics = [], deque(maxlen=10)
    time_base = source_pts = source_index = None
    with subprocess.Popen(command, cwd=frames_dir, stderr=subprocess.PIPE, text=True,
                          errors='replace') as process:
        try:
            for line in process.stderr:
                if match := TIME_BASE.match(line):
                    time_base = Fraction(match[1])
                elif match := FRAME.match(line):
                    kind, index, pts = match.groups()
                    if pts == 'NOPTS' or time_base is None:
                        raise ValueError('video frame is missing its presentation timestamp')
                    index, pts = int(index), int(pts)
                    if kind == 'source':
                        if source_index is not None and (index != source_index + 1 or pts < source_pts):
                            raise ValueError('video frame order or timestamp changed during decoding')
                        source_index, source_pts = index, pts
                    else:
                        if pts != source_pts or index != len(frames):
                            raise ValueError('cannot match a selected frame to its source timestamp')
                        frames.append({'image': str(frames_dir / f'{index:06d}.png'),
                                       'source_index': source_index, 'timestamp_seconds': float(pts * time_base)})
                elif not line.startswith('[showinfo@'):
                    diagnostics.append(line.rstrip())
        except ValueError:
            process.kill()
            raise
        if process.wait():
            raise ValueError('FFmpeg could not decode the RGB video.\n' + '\n'.join(diagnostics))

    if not frames or any(not Path(frame['image']).is_file() for frame in frames):
        raise ValueError('video yielded no frames or failed to save every selected frame')
    manifest = {'sample_rate': SAMPLE_RATE, 'duration_seconds': float(source_pts * time_base), 'frames': frames}
    with output.open('x') as file:
        json.dump(manifest, file, indent=2, allow_nan=False)
        file.write('\n')
    print(f"Selected {len(frames)} of {source_index + 1} RGB frames over {manifest['duration_seconds']:.3f} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('run_dir', type=Path)
    args = parser.parse_args()
    try:
        prepare(args.video, args.run_dir)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
