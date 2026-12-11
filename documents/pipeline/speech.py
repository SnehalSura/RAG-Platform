"""Audio and video files as timed text: speech-to-text, plus (video, optional) vision-model descriptions of frames."""
from concurrent.futures import ThreadPoolExecutor

from registry import services as model_services
from registry.services import ModelCallError

from . import PipelineError, media

DEFAULT_WINDOW_SECONDS = 20
DEFAULT_FRAME_INTERVAL = 10.0
DEFAULT_MAX_FRAMES = 120
PARALLEL_REQUESTS = 3
FRAME_PROMPT = ('Describe this video frame for search: the setting, people, animals and objects, what they are doing, and any '
                'text visible on screen. Two or three plain sentences.')
VISUAL_LABEL = 'On screen: '


def _speech(filename, data, options, endpoint):
    """Transcript Segments, one per audio window, each with its start / end second."""
    from .parsers import Segment

    window = int(options.get('segment_seconds') or DEFAULT_WINDOW_SECONDS)
    language = (options.get('language') or 'auto').strip()
    parts = media.windows(data, filename, window)

    rejected = []

    def transcribe(part):
        start, wav = part
        try:
            return start, model_services.transcribe_audio(endpoint, f'part-{start}.wav', wav, None if language == 'auto' else language)
        except ModelCallError as exc:
            if 'HTTP 400' in str(exc):  # the model refused this clip itself (bad audio): skip it, keep the rest
                rejected.append(exc)
                return start, ''
            raise  # unreachable server, 5xx, ...: the whole file should fail so it can be retried

    with ThreadPoolExecutor(max_workers=PARALLEL_REQUESTS) as pool:
        results = list(pool.map(transcribe, parts))  # keeps the audio order
    if rejected and len(rejected) == len(parts):
        raise rejected[0]  # every clip was refused: that is a real problem, not a bad patch of audio
    return [Segment(text, {'start': start, 'end': start + window}) for start, text in results if text]


def _visual(filename, data, options, vlm):
    """Segments describing what is on screen, one per kept frame, labelled so answers can tell them from speech."""
    from .parsers import Segment

    frames, interval = media.frames(data, filename, float(options.get('frame_interval_seconds') or DEFAULT_FRAME_INTERVAL),
                                    int(options.get('max_frames') or DEFAULT_MAX_FRAMES))
    problems = []

    def describe(frame):
        second, jpeg = frame
        try:
            text = model_services.chat_completion(vlm, [{'role': 'user', 'content': [
                {'type': 'text', 'text': FRAME_PROMPT},
                {'type': 'image_url', 'image_url': {'url': model_services.image_data_url('image/jpeg', jpeg)}},
            ]}], max_tokens=250)
        except ModelCallError as exc:
            problems.append(exc)
            return second, ''
        return second, text

    with ThreadPoolExecutor(max_workers=PARALLEL_REQUESTS) as pool:
        results = list(pool.map(describe, frames))
    segments = [Segment(VISUAL_LABEL + text, {'start': second, 'end': second + interval}) for second, text in results if text]
    if not segments and problems:
        raise problems[0]  # every frame failed: report the model's own error
    return segments


def parse(filename, data, options, models, with_frames=False):
    """Transcript (and frame descriptions for video when asked) as Segments ordered by time."""
    options = options or {}
    stt = models.get('stt')
    if stt is None or not stt.is_active:
        raise PipelineError('The speech-to-text model for this file type is missing or inactive.')
    describe = with_frames and bool(options.get('describe_frames'))
    vlm = models.get('vlm')
    if describe and (vlm is None or not vlm.is_active):
        raise PipelineError('"Describe what is on screen" is on, but no active vision-language model is selected.')

    try:
        segments = _speech(filename, data, options, stt)
    except media.NoAudio:
        if not describe:
            raise
        segments = []  # a silent video can still be searched by what is on screen
    if describe:
        segments += _visual(filename, data, options, vlm)
    if not segments:
        raise PipelineError('The speech-to-text model returned no text for this file.')
    return sorted(segments, key=lambda s: (s.meta['start'], s.text.startswith(VISUAL_LABEL)))
