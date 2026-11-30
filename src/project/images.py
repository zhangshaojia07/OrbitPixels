"""Ordered PNG & local video loading, real-stars N×N Lanczos simulation grid."""
import io
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from .paths import find_ffmpeg
from .scene import srgb_to_linear

VIDEO_SUFFIXES = {'.mp4', '.mov', '.webm', '.mkv', '.avi', '.m4v', '.gif'}


def is_video_filename(name: str) -> bool:
    return Path(name).suffix.lower() in VIDEO_SUFFIXES


def load_video_frames(source, max_res=128, fps=30.0, max_frames=None, suffix='.mp4'):
    """Extract all frames from a local video file or bytes via ffmpeg."""
    if not 1 <= max_res <= 1024:
        raise ValueError('Resolution must be between 1 and 1024')
    if not np.isfinite(fps) or not (1.0 <= fps <= 120.0):
        raise ValueError('Video FPS must be between 1 and 120')
    if max_frames is not None and max_frames < 1:
        raise ValueError('Max video frames must be positive')
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ValueError('ffmpeg is required to decode local video files')

    tmp_path = None
    try:
        if isinstance(source, (bytes, bytearray)):
            ext = suffix if suffix and suffix.startswith('.') else '.mp4'
            fd, tmp_path = tempfile.mkstemp(suffix=ext)
            with os.fdopen(fd, 'wb') as f:
                f.write(source)
            in_path = tmp_path
        else:
            in_path = str(source)

        vf = f'fps={fps:g},scale={max_res}:{max_res}:flags=lanczos'
        cmd = [
            ffmpeg, '-v', 'error', '-i', in_path,
            '-vf', vf,
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            msg = proc.stderr.decode('utf-8', errors='replace').strip()
            raise ValueError(f'Could not decode video: {msg or "ffmpeg failed"}')

        frame_bytes = max_res * max_res * 3
        n_frames = len(proc.stdout) // frame_bytes
        if n_frames < 1:
            raise ValueError('Video contained no readable frames')

        arr = np.frombuffer(proc.stdout[:n_frames * frame_bytes], dtype=np.uint8)
        arr = arr.reshape(n_frames, max_res, max_res, 3)
        if max_frames is not None and n_frames > max_frames:
            # Uniformly sample across the full video from start to end instead of truncating
            idx = np.rint(np.linspace(0, n_frames - 1, int(max_frames))).astype(np.intp)
            arr = arr[idx]
        return [srgb_to_linear(arr[i].astype(np.float64) / 255.0) for i in range(len(arr))]
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def load_images(blobs, max_res=128):
    if not 1 <= max_res <= 1024:
        raise ValueError('Resolution must be between 1 and 1024')
    if not blobs:
        raise ValueError('Upload at least one PNG')
    decoded = []
    try:
        for blob in blobs:
            with Image.open(io.BytesIO(blob)) as im:
                if im.format != 'PNG':
                    raise ValueError('Only PNG images are supported')
                rgba = im.convert('RGBA')
                # Transparency is composited on black, consistently in CLI/API.
                bg = Image.new('RGBA', rgba.size, (0, 0, 0, 255))
                decoded.append(Image.alpha_composite(bg, rgba).convert('RGB'))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid or excessively large PNG image') from exc
    size = (max_res, max_res)
    return [srgb_to_linear(np.asarray(im.resize(size, Image.Resampling.LANCZOS),
              dtype=np.float64) / 255) for im in decoded]


def load_pair(data1, data2, max_res=128):
    """Compatibility helper for callers loading the original sample pair."""
    return tuple(load_images([data1, data2], max_res))
