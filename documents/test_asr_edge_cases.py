import json
import os
import tempfile
from types import SimpleNamespace
from unittest import mock

from django.test import SimpleTestCase

from registry import services as model_services
from registry.services import ModelCallError

from .pipeline import media, speech
from .test_speech import wav


class TinyTailTests(SimpleTestCase):
    """A 5-minute file cut in 20 s windows leaves a sliver (here 17 samples) that Qwen3-ASR rejects with HTTP 400."""

    def is_silent(self, seconds, loud=True):
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as handle:
            handle.write(wav(seconds, loud))
        try:
            return media._is_silent(handle.name)
        finally:
            os.remove(handle.name)

    def test_slivers_are_dropped_but_real_audio_is_kept(self):
        self.assertTrue(self.is_silent(17 / 16000))  # the tail from the real failure
        self.assertTrue(self.is_silent(0.3))
        self.assertFalse(self.is_silent(1.0))
        self.assertFalse(self.is_silent(0.6))
        self.assertTrue(self.is_silent(1.0, loud=False))  # silence is still silence


class RejectedWindowTests(SimpleTestCase):
    def endpoint(self):
        return SimpleNamespace(name='asr', is_active=True)

    @mock.patch('documents.pipeline.speech.model_services.transcribe_audio')
    @mock.patch('documents.pipeline.speech.media.windows', return_value=[(0, b'a'), (20, b'b'), (40, b'c')])
    def test_one_refused_window_is_skipped_and_the_rest_kept(self, windows, transcribe):
        def fake(endpoint, name, audio, language):
            if audio == b'b':
                raise ModelCallError('"asr" returned HTTP 400: Failed to apply processor')
            return {b'a': 'first', b'c': 'third'}[audio]

        transcribe.side_effect = fake
        segments = speech.parse('talk.mp3', b'x', {}, {'stt': self.endpoint()})
        self.assertEqual([(s.text, s.meta['start']) for s in segments], [('first', 0), ('third', 40)])

    @mock.patch('documents.pipeline.speech.model_services.transcribe_audio', side_effect=ModelCallError('"asr" returned HTTP 400: bad'))
    @mock.patch('documents.pipeline.speech.media.windows', return_value=[(0, b'a'), (20, b'b')])
    def test_when_every_window_is_refused_the_file_fails(self, windows, transcribe):
        with self.assertRaisesMessage(ModelCallError, 'HTTP 400'):
            speech.parse('talk.mp3', b'x', {}, {'stt': self.endpoint()})

    @mock.patch('documents.pipeline.speech.model_services.transcribe_audio')
    @mock.patch('documents.pipeline.speech.media.windows', return_value=[(0, b'a'), (20, b'b')])
    def test_server_errors_still_fail_the_file_so_it_can_be_retried(self, windows, transcribe):
        transcribe.side_effect = lambda e, n, audio, l: 'ok' if audio == b'a' else (_ for _ in ()).throw(ModelCallError('"asr" returned HTTP 503: down'))
        with self.assertRaisesMessage(ModelCallError, 'HTTP 503'):
            speech.parse('talk.mp3', b'x', {}, {'stt': self.endpoint()})


class ErrorTextTests(SimpleTestCase):
    def test_json_error_bodies_show_their_message_not_the_payload(self):
        body = json.dumps({'error': {'message': 'Failed to apply Qwen3ASRProcessor on data=' + '[0.1, 0.2] ' * 500, 'code': 400}})
        text = model_services._error_text(mock.Mock(text=body, reason='Bad Request'), limit=120)
        self.assertTrue(text.startswith('Failed to apply Qwen3ASRProcessor'))
        self.assertLessEqual(len(text), 120)
        self.assertNotIn('"error"', text)
        self.assertEqual(model_services._error_text(mock.Mock(text='{"detail": "Not found."}', reason='x')), 'Not found.')
        self.assertEqual(model_services._error_text(mock.Mock(text='plain text', reason='x')), 'plain text')


class TransientGatewayTests(SimpleTestCase):
    def endpoint(self):
        return SimpleNamespace(name='emb', endpoint_url='http://x/v1', config={}, api_key='', model_id='m',
                               certificates=SimpleNamespace(all=lambda: []), verify_ssl=True)

    @staticmethod
    def reply(status, payload=None):
        return mock.Mock(ok=status < 400, status_code=status, json=lambda: payload, text='no healthy upstream', reason='x')

    @mock.patch('registry.services.time.sleep')
    @mock.patch('registry.services.requests.post')
    def test_a_brief_503_is_retried(self, post, sleep):
        post.side_effect = [self.reply(503), self.reply(503), self.reply(200, {'data': [{'embedding': [0.1, 0.2]}]})]
        self.assertEqual(model_services.embed_texts(self.endpoint(), ['hello']), [[0.1, 0.2]])
        self.assertEqual(post.call_count, 3)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [2, 4])

    @mock.patch('registry.services.time.sleep')
    @mock.patch('registry.services.requests.post', return_value=mock.Mock(ok=False, status_code=503, text='no healthy upstream', reason='x'))
    def test_a_lasting_outage_still_fails_with_the_models_message(self, post, sleep):
        with self.assertRaisesMessage(ModelCallError, 'HTTP 503: no healthy upstream'):
            model_services.embed_texts(self.endpoint(), ['hello'])
        self.assertEqual(post.call_count, 3)

    @mock.patch('registry.services.time.sleep')
    @mock.patch('registry.services.requests.post', return_value=mock.Mock(ok=False, status_code=400, text='bad', reason='x'))
    def test_client_errors_are_not_retried(self, post, sleep):
        with self.assertRaises(ModelCallError):
            model_services.embed_texts(self.endpoint(), ['hello'])
        self.assertEqual(post.call_count, 1)
        sleep.assert_not_called()
