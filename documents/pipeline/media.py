"""Audio and video preparation with FFmpeg: any supported file becomes mono 16 kHz WAV windows for speech-to-text."""
import glob
import os
import shutil
import subprocess
import tempfile
import wave

import numpy as np
from django.conf import settings

from . import PipelineError

SAMPLE_RATE = 16000
MIN_WINDOW_SECONDS = 0.5  # shorter windows are dropped
SILENCE_RMS = 30  # windows quieter than this (16-bit samples) are skipped: nothing to transcribe, and ASR may invent text
EXTRACT_TIMEOUT = 1800
FRAME_WIDTH = 768  # frames are scaled down to this width before they go to the vision model
SAME_FRAME_DIFF = 4.0  # mean grey-level difference (0-255) under which a frame counts as unchanged


class NoAudio(PipelineError):
    """The file has no audio track, or nothing audible in it."""


def _binary(name):
    path = shutil.which(name)
    if path is None:
        raise PipelineError('FFmpeg is not installed in this environment, so audio and video files cannot be processed.')
    return path


def duration_seconds(path):
    result = subprocess.run(
        [_binary('ffprobe'), '-v', 'error', '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', path],
        capture_output=True, text=True, timeout=120)
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def _is_silent(path):
    with wave.open(path, 'rb') as handle:
        if handle.getnframes() < MIN_WINDOW_SECONDS * handle.getframerate():
            return True  # a sliver (e.g. 17 samples after the last full window): speech models reject it
        samples = np.frombuffer(handle.readframes(handle.getnframes()), dtype=np.int16)
    if samples.size == 0:
        return True
    return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) < SILENCE_RMS


def _checked_duration(path, filename):
    length = duration_seconds(path)
    limit_minutes = getattr(settings, 'MEDIA_MAX_MINUTES', 240)
    if length is None:
        raise PipelineError(f'"{filename}" could not be read as audio or video. The file may be damaged.')
    if length > limit_minutes * 60:
        raise PipelineError(f'"{filename}" is {length / 60:.0f} minutes long; the limit is {limit_minutes} minutes '
                            '(MEDIA_MAX_MINUTES). Split the file and upload the parts.')
    return length


def _grey(jpeg):
    from io import BytesIO

    from PIL import Image

    with Image.open(BytesIO(jpeg)) as image:
        return np.asarray(image.convert('L').resize((32, 32)), dtype=np.float32)


def frames(data, filename, interval_seconds, max_frames):
    """[(second, jpeg_bytes)] of frames taken at regular intervals; frames that barely differ from the previous kept
    one are left out. The interval widens for long videos so that `max_frames` cover the whole video."""
    extension = os.path.splitext(filename)[1].lower() or '.bin'
    with tempfile.TemporaryDirectory() as work:
        source = os.path.join(work, 'input' + extension)
        with open(source, 'wb') as handle:
            handle.write(data)
        length = _checked_duration(source, filename)
        interval = max(float(interval_seconds), length / max_frames)
        command = [_binary('ffmpeg'), '-nostdin', '-v', 'error', '-i', source, '-an', '-vf',
                   f'fps=1/{interval:.3f},scale={FRAME_WIDTH}:-2', '-frames:v', str(max_frames), '-q:v', '4',
                   os.path.join(work, 'frame_%05d.jpg')]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=EXTRACT_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            raise PipelineError(f'Extracting frames of "{filename}" took too long.') from exc
        files = sorted(glob.glob(os.path.join(work, 'frame_*.jpg')))
        if result.returncode != 0 or not files:
            raise PipelineError(f'"{filename}" has no video frames that can be read.')
        kept, last = [], None
        for index, path in enumerate(files):
            with open(path, 'rb') as handle:
                jpeg = handle.read()
            grey = _grey(jpeg)
            if last is None or float(np.mean(np.abs(grey - last))) >= SAME_FRAME_DIFF:
                kept.append((int(index * interval), jpeg))
                last = grey
        return kept, int(interval)


def windows(data, filename, window_seconds):
    """[(start_second, wav_bytes)] covering the audio track, in order. Silent windows are left out."""
    extension = os.path.splitext(filename)[1].lower() or '.bin'
    with tempfile.TemporaryDirectory() as work:
        source = os.path.join(work, 'input' + extension)
        with open(source, 'wb') as handle:
            handle.write(data)
        length = _checked_duration(source, filename)
        command = [_binary('ffmpeg'), '-nostdin', '-v', 'error', '-i', source, '-vn', '-ac', '1', '-ar', str(SAMPLE_RATE),
                   '-c:a', 'pcm_s16le', '-f', 'segment', '-segment_time', str(window_seconds), '-reset_timestamps', '1',
                   os.path.join(work, 'part_%05d.wav')]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=EXTRACT_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            raise PipelineError(f'Preparing the audio of "{filename}" took too long.') from exc
        parts = sorted(glob.glob(os.path.join(work, 'part_*.wav')))
        if result.returncode != 0 or not parts:
            detail = (result.stderr or '').strip().splitlines()[-1:] or ['unknown error']
            raise NoAudio(f'"{filename}" has no audio that can be read ({detail[0][:200]}).')
        out = []
        for index, part in enumerate(parts):
            if not _is_silent(part):
                with open(part, 'rb') as handle:
                    out.append((index * window_seconds, handle.read()))
        if not out:
            raise NoAudio(f'"{filename}" has no audible speech.')
        return out
