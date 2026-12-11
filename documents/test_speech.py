import io
import os
import tempfile
import wave
from types import SimpleNamespace
from unittest import mock

import numpy as np
from django.test import SimpleTestCase, override_settings

from chat import services as chat_services
from instances.models import ConfigModelBinding
from registry import services as model_services
from registry.models import ModelEndpoint
from registry.services import ModelCallError

from .models import Chunk, IngestionJob
from .pipeline import PipelineError, chunkers, media, parsers, runner, speech
from .pipeline.parsers import Segment
from .test_pipeline import PipelineFixture


def wav(seconds=1.0, loud=True, rate=16000):
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        samples = (np.sin(np.linspace(0, 400, int(rate * seconds))) * (8000 if loud else 0)).astype(np.int16)
        handle.writeframes(samples.tobytes())
    return buffer.getvalue()


def timed(*triples):
    return [Segment(text, {'start': start, 'end': end}) for text, start, end in triples]


class TimeChunkerTests(SimpleTestCase):
    def test_segments_are_grouped_into_windows_with_their_time_range(self):
        segments = timed(*[(f's{i}', i * 20, i * 20 + 20) for i in range(6)])  # six 20 s segments
        chunks = chunkers.chunk('time_based', segments, {'window_seconds': 40, 'overlap_seconds': 0})
        self.assertEqual([(c.meta['start'], c.meta['end']) for c in chunks], [(0, 40), (40, 80), (80, 120)])
        self.assertEqual(chunks[0].text, 's0\ns1')

    def test_overlap_repeats_trailing_segments(self):
        segments = timed(*[(f's{i}', i * 10, i * 10 + 10) for i in range(6)])
        chunks = chunkers.chunk('time_based', segments, {'window_seconds': 30, 'overlap_seconds': 10})
        self.assertEqual([(c.meta['start'], c.meta['end']) for c in chunks], [(0, 30), (20, 50), (40, 60)])

    def test_a_segment_longer_than_the_window_still_makes_progress(self):
        chunks = chunkers.chunk('time_based', timed(('a', 0, 100), ('b', 100, 200)), {'window_seconds': 30, 'overlap_seconds': 5})
        self.assertEqual([c.text for c in chunks], ['a', 'b'])

    def test_fixed_chunks_keep_the_time_range_they_cover(self):
        segments = timed(('first part. ' * 20, 0, 20), ('second part. ' * 20, 20, 40))
        chunks = chunkers.chunk('fixed', segments, {'chunk_size': 100})
        self.assertEqual(chunks[0].meta['start'], 0)
        self.assertEqual(chunks[-1].meta['end'], 40)

    def test_sources_show_a_clock_range(self):
        chunk = Chunk(text='x', metadata={'start': 75, 'end': 3725})
        self.assertEqual(chat_services._location(chunk), '01:15-1:02:05')


class SpeechParseTests(SimpleTestCase):
    def endpoint(self):
        return SimpleNamespace(name='asr', is_active=True)

    @mock.patch('documents.pipeline.speech.model_services.transcribe_audio')
    @mock.patch('documents.pipeline.speech.media.windows')
    def test_windows_are_transcribed_in_order_with_their_times(self, windows, transcribe):
        windows.return_value = [(0, b'a'), (20, b'b'), (40, b'c')]
        transcribe.side_effect = lambda ep, name, audio, language: {b'a': 'one', b'b': '', b'c': 'three'}[audio]
        segments = speech.parse('talk.mp3', b'x', {'segment_seconds': 20, 'language': 'en'}, {'stt': self.endpoint()})
        self.assertEqual([(s.text, s.meta) for s in segments],
                         [('one', {'start': 0, 'end': 20}), ('three', {'start': 40, 'end': 60})])  # empty windows dropped
        self.assertEqual(transcribe.call_args.args[3], 'en')
        self.assertEqual(windows.call_args.args[2], 20)

    @mock.patch('documents.pipeline.speech.model_services.transcribe_audio', return_value='x')
    @mock.patch('documents.pipeline.speech.media.windows', return_value=[(0, b'a')])
    def test_auto_language_sends_none(self, windows, transcribe):
        speech.parse('a.mp3', b'x', {'language': 'auto'}, {'stt': self.endpoint()})
        self.assertIsNone(transcribe.call_args.args[3])

    def test_missing_model_and_empty_transcript(self):
        with self.assertRaisesMessage(PipelineError, 'speech-to-text model'):
            speech.parse('a.mp3', b'x', {}, {})
        with mock.patch('documents.pipeline.speech.media.windows', return_value=[(0, b'a')]), \
                mock.patch('documents.pipeline.speech.model_services.transcribe_audio', return_value=''):
            with self.assertRaisesMessage(PipelineError, 'returned no text'):
                speech.parse('a.mp3', b'x', {}, {'stt': self.endpoint()})

    def test_media_formats_are_accepted(self):
        for file_type, name in (('audio', 'a.MP3'), ('audio', 'a.wav'), ('video', 'a.mp4'), ('video', 'a.mkv')):
            self.assertIsNone(parsers.unreadable_reason(file_type, name, 'audio_stt'), name)
        self.assertIn('cannot be processed', parsers.unreadable_reason('audio', 'a.aac', 'audio_stt'))


class MediaTests(SimpleTestCase):
    @mock.patch('documents.pipeline.media.shutil.which', return_value=None)
    def test_missing_ffmpeg_is_explained(self, which):
        with self.assertRaisesMessage(PipelineError, 'FFmpeg is not installed'):
            media.windows(b'x', 'a.mp3', 20)

    def test_silence_detection(self):
        for loud, expected in ((True, False), (False, True)):
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as handle:
                handle.write(wav(1, loud))
            try:
                self.assertEqual(media._is_silent(handle.name), expected)
            finally:
                os.remove(handle.name)

    @mock.patch('documents.pipeline.media.duration_seconds', return_value=999 * 60)
    @mock.patch('documents.pipeline.media.shutil.which', return_value='/usr/bin/x')
    @override_settings(MEDIA_MAX_MINUTES=60)
    def test_overlong_files_are_refused(self, which, duration):
        with self.assertRaisesMessage(PipelineError, 'the limit is 60 minutes'):
            media.windows(b'x', 'long.mp4', 20)


class AsrClientTests(SimpleTestCase):
    def endpoint(self):
        return SimpleNamespace(name='asr', endpoint_url='http://172.16.15.111:7600/v1/', config={}, api_key='',
                               model_id='Qwen/Qwen3-ASR-0.6B', certificates=SimpleNamespace(all=lambda: []),
                               verify_ssl=True, model_type='stt')

    @mock.patch('registry.services.requests.post')
    def test_request_shape(self, post):
        post.return_value = mock.Mock(ok=True, json=lambda: {'text': ' Hello there. '})
        text = model_services.transcribe_audio(self.endpoint(), 'p.wav', b'RIFF', 'en')
        self.assertEqual(text, 'Hello there.')
        self.assertEqual(post.call_args.args[0], 'http://172.16.15.111:7600/v1/audio/transcriptions')
        self.assertEqual(post.call_args.kwargs['data'],
                         {'response_format': 'json', 'model': 'Qwen/Qwen3-ASR-0.6B', 'language': 'en'})
        self.assertEqual(post.call_args.kwargs['files']['file'][0], 'p.wav')
        model_services.transcribe_audio(self.endpoint(), 'p.wav', b'RIFF')
        self.assertNotIn('language', post.call_args.kwargs['data'])

    @mock.patch('registry.services.requests.post')
    def test_errors_are_readable(self, post):
        post.return_value = mock.Mock(ok=False, status_code=400, text='bad audio', reason='x')
        with self.assertRaisesMessage(ModelCallError, 'HTTP 400'):
            model_services.transcribe_audio(self.endpoint(), 'p.wav', b'x')
        post.side_effect = OSError('refused')
        with self.assertRaisesMessage(ModelCallError, 'Could not reach'):
            model_services.transcribe_audio(self.endpoint(), 'p.wav', b'x')

    @mock.patch('registry.services.requests.get')
    def test_tts_connection_only_needs_an_answer(self, get):
        tts = SimpleNamespace(name='tts', model_type='tts', endpoint_url='http://172.16.15.111:1517/v1/audio/speech',
                              config={}, api_key='', certificates=SimpleNamespace(all=lambda: []), verify_ssl=True)
        get.return_value = mock.Mock(status_code=405, text='Method Not Allowed', reason='x')
        self.assertTrue(model_services.test_connection(tts)['ok'])
        self.assertEqual(get.call_args.args[0], 'http://172.16.15.111:1517/v1/audio/speech')
        get.return_value = mock.Mock(status_code=502, text='bad', reason='x')
        self.assertFalse(model_services.test_connection(tts)['ok'])


@mock.patch('documents.pipeline.runner.vectorstore')
@mock.patch('documents.pipeline.runner.model_services.embed_texts')
@mock.patch('documents.pipeline.runner.storage.get_bytes', return_value=b'media')
@mock.patch('documents.pipeline.speech.model_services.transcribe_audio')
@mock.patch('documents.pipeline.speech.media.windows')
class SpeechRunnerTests(PipelineFixture):
    def setUp(self):
        super().setUp()
        self.stt = ModelEndpoint.objects.create(name='asr', model_type='stt', endpoint_url='http://asr/v1')

    def configure_speech(self, file_type, approach):
        config = self.configure(file_type, approach,
                                {'strategy': 'time_based', 'params': {'window_seconds': 40, 'overlap_seconds': 0}})
        ConfigModelBinding.objects.create(config=config, role='stt', model_endpoint=self.stt)

    def run_job(self, document):
        runner.vectorstore.collection_name.return_value = 'c'
        job = IngestionJob.objects.create(document=document)
        runner.run(job.pk)
        job.refresh_from_db()
        document.refresh_from_db()
        return job

    def test_audio_and_video_are_transcribed_chunked_and_indexed(self, windows, transcribe, get_bytes, embed, store):
        windows.return_value = [(0, b'a'), (20, b'b'), (40, b'c')]
        transcribe.side_effect = lambda ep, name, audio, language: {b'a': 'hello', b'b': 'world', b'c': 'bye'}[audio]
        embed.side_effect = lambda endpoint, texts: [[0.1, 0.2] for _ in texts]
        for file_type, approach, name in (('audio', 'audio_stt', 'talk.mp3'), ('video', 'video_stt', 'clip.mp4')):
            self.configure_speech(file_type, approach)
            document = self.document(name, file_type)
            job = self.run_job(document)
            self.assertEqual((job.status, document.status), ('succeeded', 'ready'), job.error)
            chunks = list(document.chunks.order_by('index'))
            self.assertEqual([(c.text, c.metadata['start'], c.metadata['end']) for c in chunks],
                             [('hello\nworld', 0, 40), ('bye', 40, 60)])

    def test_missing_stt_model(self, windows, transcribe, get_bytes, embed, store):
        self.configure('audio', 'audio_stt', {'strategy': 'time_based', 'params': {}})
        self.assertIn('speech-to-text model', self.run_job(self.document('talk.mp3', 'audio')).error)
        windows.assert_not_called()
