"""Tests for smart frame selection in prepare_da3_video.py."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from prepare_da3_video import _balanced_select_expr, _resolve_ffmpeg, prepare


def _make_checkerboard(h: int, w: int, shift_x: int, shift_y: int) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w]
    board = (((xx + shift_x) // 16 + (yy + shift_y) // 16) % 2) * 200 + 25
    return np.repeat(board[:, :, None].astype(np.uint8), 3, axis=2)


def _write_synthetic_video(path: Path, fps: int = 24) -> None:
    ffmpeg = _resolve_ffmpeg()
    w, h = 320, 180
    frames: list[np.ndarray] = []

    # 0.0 - 0.5 s (12 frames): dark fade-in
    for i in range(12):
        frames.append(np.full((h, w, 3), 5 + i, dtype=np.uint8))

    # 0.5 - 2.5 s (8 buckets of 6 frames each): frame 0 is uniform gray (blur), frame 3 is crisp shifting checkerboard
    for b in range(8):
        crisp = _make_checkerboard(h, w, shift_x=b * 12, shift_y=b * 6)
        blur = np.full((h, w, 3), 125, dtype=np.uint8)
        for f in range(6):
            frames.append(crisp if f == 3 else blur)

    # 2.5 - 3.5 s (4 buckets of 6 frames each): frozen identical checkerboard (same as b=7)
    frozen = _make_checkerboard(h, w, shift_x=7 * 12, shift_y=7 * 6)
    for _ in range(24):
        frames.append(frozen)

    # 3.5 - 4.0 s (2 buckets of 6 frames each): crisp moving checkerboard again
    for b in range(2):
        crisp = _make_checkerboard(h, w, shift_x=(10 + b) * 14, shift_y=20)
        for _ in range(6):
            frames.append(crisp)

    # 4.0 - 4.5 s (2 buckets of 6 frames each): dark fade-out
    for _ in range(12):
        frames.append(np.full((h, w, 3), 4, dtype=np.uint8))

    raw = np.stack(frames, axis=0).tobytes()
    cmd = [
        ffmpeg, '-nostdin', '-hide_banner', '-loglevel', 'error', '-y',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{w}x{h}', '-r', str(fps),
        '-i', 'pipe:0', '-c:v', 'libx264', '-pix_fmt', 'yuv420p', str(path),
    ]
    subprocess.run(cmd, input=raw, check=True)


class PrepareDa3VideoTests(unittest.TestCase):
    def test_smart_selection_picks_sharpest_frame_and_drops_fade_and_static_pauses(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'synthetic.mp4'
            _write_synthetic_video(video)

            smart_dir = root / 'smart'
            manifest = prepare(video, smart_dir, mode='smart')
            sel = manifest['selection']
            self.assertEqual(sel['mode'], 'smart')
            self.assertEqual(sel['dropped_dark_buckets'], 4)
            self.assertEqual(sel['dropped_static_buckets'], 4)
            self.assertEqual(len(manifest['frames']), 10)

            # First 8 selected frames come from buckets 2..9 (0.5..2.5s), where frame offset +3 is crisp.
            picked_indices = [f['source_index'] for f in manifest['frames'][:8]]
            expected_indices = [12 + b * 6 + 3 for b in range(8)]
            self.assertEqual(picked_indices, expected_indices)
            for f in manifest['frames']:
                self.assertTrue(Path(f['image']).is_file())

            first_dir = root / 'first'
            first_manifest = prepare(video, first_dir, mode='first')
            self.assertEqual(len(first_manifest['frames']), 18)

    def test_balanced_select_expr_handles_large_frame_lists(self):
        expr = _balanced_select_expr(list(range(600)))
        depth = max_depth = 0
        for ch in expr:
            if ch == '(':
                depth += 1
                max_depth = max(max_depth, depth)
            elif ch == ')':
                depth -= 1
        self.assertEqual(depth, 0)
        self.assertLessEqual(max_depth, 11)
        self.assertIn('eq(n,0)', expr)
        self.assertIn('eq(n,599)', expr)

    def test_rejects_missing_video_or_existing_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, 'video does not exist'):
                prepare(root / 'missing.mp4', root / 'run')
            video = root / 'dummy.mp4'
            video.write_bytes(b'0')
            run_dir = root / 'run'
            run_dir.mkdir()
            (run_dir / 'frames.json').write_text(json.dumps({}))
            with self.assertRaisesRegex(ValueError, 'already exists'):
                prepare(video, run_dir)


if __name__ == '__main__':
    unittest.main()
