"""Ordered PNG & local video loading, aspect-preserving Lanczos simulation grid."""
import io
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from .scene import srgb_to_linear

VIDEO_SUFFIXES = {'.mp4', '.mov', '.webm', '.mkv', '.avi', '.m4v', '.gif'}


def is_video_filename(name: str) -> bool:
    return Path(name).suffix.lower() in VIDEO_SUFFIXES


def _probe_video_size(in_path: str) -> tuple[int, int] | None:
    """Return display (width, height) of the first video stream via ffprobe, or None."""
    ffprobe = shutil.which('ffprobe')
    if not ffprobe:
        return None
    cmd = [
        ffprobe, '-v', 'error', '-select_streams', 'v:0',
        '-show_entries', 'stream=width,height:stream_tags=rotate:side_data=rotation',
        '-of', 'json', in_path,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        return None
    try:
        info = json.loads(proc.stdout.decode('utf-8', errors='replace'))
        streams = info.get('streams') or []
        if not streams:
            return None
        s = streams[0]
        w, h = int(s.get('width', 0)), int(s.get('height', 0))
        if w <= 0 or h <= 0:
            return None
        rot = 0
        tags = s.get('tags') or {}
        if 'rotate' in tags:
            rot = int(round(float(tags['rotate'])))
        for sd in s.get('side_data_list') or []:
            if 'rotation' in sd:
                rot = int(round(float(sd['rotation'])))
        if abs(rot) % 180 == 90:
            w, h = h, w
        return w, h
    except Exception:
        return None


def _fit_grid_size(src_w: int, src_h: int, max_res: int) -> tuple[int, int]:
    """Scale (src_w, src_h) proportionally so max(out_w, out_h) == max_res."""
    if src_w >= src_h:
        out_w = int(max_res)
        out_h = max(1, int(round(max_res * src_h / src_w)))
    else:
        out_h = int(max_res)
        out_w = max(1, int(round(max_res * src_w / src_h)))
    return out_w, out_h


def load_video_frames(source, max_res=32, fps=30.0, max_frames=None, suffix='.mp4'):
    """Extract all frames from a local video file or bytes via ffmpeg, preserving aspect ratio."""
    if not 1 <= max_res <= 1024:
        raise ValueError('Resolution must be between 1 and 1024')
    if not np.isfinite(fps) or not (1.0 <= fps <= 120.0):
        raise ValueError('Video FPS must be between 1 and 120')
    if max_frames is not None and max_frames < 1:
        raise ValueError('Max video frames must be positive')
    ffmpeg = shutil.which('ffmpeg')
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

        probed = _probe_video_size(in_path)
        out_w, out_h = _fit_grid_size(probed[0], probed[1], max_res) if probed else (int(max_res), int(max_res))

        vf = f'fps={fps:g},scale={out_w}:{out_h}:flags=lanczos'
        cmd = [
            ffmpeg, '-v', 'error', '-i', in_path,
            '-vf', vf,
            '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-',
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0:
            msg = proc.stderr.decode('utf-8', errors='replace').strip()
            raise ValueError(f'Could not decode video: {msg or "ffmpeg failed"}')

        frame_bytes = out_w * out_h * 3
        n_frames = len(proc.stdout) // frame_bytes
        if n_frames < 1:
            raise ValueError('Video contained no readable frames')

        arr = np.frombuffer(proc.stdout[:n_frames * frame_bytes], dtype=np.uint8)
        arr = arr.reshape(n_frames, out_h, out_w, 3)
        if max_frames is not None and n_frames > max_frames:
            idx = np.rint(np.linspace(0, n_frames - 1, int(max_frames))).astype(np.intp)
            arr = arr[idx]
        return [srgb_to_linear(arr[i].astype(np.float64) / 255.0) for i in range(len(arr))]
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def load_images(blobs, max_res=32):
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
                bg = Image.new('RGBA', rgba.size, (0, 0, 0, 255))
                decoded.append(Image.alpha_composite(bg, rgba).convert('RGB'))
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError('Invalid or excessively large PNG image') from exc
    size = (max_res, max_res)
    return [srgb_to_linear(np.asarray(im.resize(size, Image.Resampling.LANCZOS),
              dtype=np.float64) / 255) for im in decoded]


def load_pair(data1, data2, max_res=32):
    """Compatibility helper for callers loading the original sample pair."""
    return tuple(load_images([data1, data2], max_res))
