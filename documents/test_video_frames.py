import os
import shutil
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

from django.test import SimpleTestCase

from registry.services import ModelCallError

from .pipeline import PipelineError, media, speech
from .pipeline.media import NoAudio


class VideoFramesTests(SimpleTestCase):
    OPTIONS = {'describe_frames': True, 'frame_interval_seconds': 10, 'max_frames': 50}

    def models(self, vlm=True):
        return {'stt': SimpleNamespace(name='asr', is_active=True),
                **({'vlm': SimpleNamespace(name='vlm', is_active=True)} if vlm else {})}

    @mock.patch('documents.pipeline.speech.model_services.chat_completion')
    @mock.patch('documents.pipeline.speech.media.frames', return_value=([(0, b'f0'), (10, b'f1')], 10))
    @mock.patch('documents.pipeline.speech.model_services.transcribe_audio', return_value='Let us go.')
    @mock.patch('documents.pipeline.speech.media.windows', return_value=[(0, b'a')])
    def test_frame_descriptions_are_merged_with_the_transcript_by_time(self, windows, transcribe, frames, vlm):
        vlm.side_effect = ['A dog walks on a street.', 'A dog stops at a gate.']
        segments = speech.parse('clip.mp4', b'x', self.OPTIONS, self.models(), with_frames=True)
        self.assertEqual([(s.text, s.meta['start'], s.meta['end']) for s in segments],
                         [('Let us go.', 0, 20), ('On screen: A dog walks on a street.', 0, 10),
                          ('On screen: A dog stops at a gate.', 10, 20)])
        sent = vlm.call_args.args[1][0]['content']
        self.assertTrue(sent[1]['image_url']['url'].startswith('data:image/jpeg;base64,'))
        self.assertEqual(frames.call_args.args[2:], (10.0, 50))

    @mock.patch('documents.pipeline.speech.model_services.chat_completion', return_value='A dog walks.')
    @mock.patch('documents.pipeline.speech.media.frames', return_value=([(0, b'f0')], 10))
    @mock.patch('documents.pipeline.speech.media.windows', side_effect=NoAudio('no audio'))
    def test_a_silent_video_is_searchable_by_what_is_on_screen(self, windows, frames, vlm):
        segments = speech.parse('mute.mp4', b'x', self.OPTIONS, self.models(), with_frames=True)
        self.assertEqual([s.text for s in segments], ['On screen: A dog walks.'])
        with self.assertRaises(NoAudio):  # without frame descriptions a silent file is still an error
            speech.parse('mute.mp4', b'x', {}, self.models(), with_frames=True)

    @mock.patch('documents.pipeline.speech.media.frames')
    @mock.patch('documents.pipeline.speech.model_services.transcribe_audio', return_value='hi')
    @mock.patch('documents.pipeline.speech.media.windows', return_value=[(0, b'a')])
    def test_frames_are_only_used_when_asked_for(self, windows, transcribe, frames):
        speech.parse('clip.mp4', b'x', {'describe_frames': False}, self.models(), with_frames=True)
        speech.parse('talk.mp3', b'x', self.OPTIONS, self.models(), with_frames=False)  # audio approach ignores the option
        frames.assert_not_called()

    def test_a_vision_model_is_required_when_describing(self):
        with self.assertRaisesMessage(PipelineError, 'vision-language model'):
            speech.parse('clip.mp4', b'x', self.OPTIONS, self.models(vlm=False), with_frames=True)

    @mock.patch('documents.pipeline.speech.model_services.chat_completion')
    @mock.patch('documents.pipeline.speech.media.frames', return_value=([(0, b'f0'), (10, b'f1')], 10))
    @mock.patch('documents.pipeline.speech.model_services.transcribe_audio', return_value='hi')
    @mock.patch('documents.pipeline.speech.media.windows', return_value=[(0, b'a')])
    def test_one_failed_frame_is_skipped_but_all_failing_is_an_error(self, windows, transcribe, frames, vlm):
        vlm.side_effect = [ModelCallError('boom'), 'A gate.']
        segments = speech.parse('clip.mp4', b'x', self.OPTIONS, self.models(), with_frames=True)
        self.assertEqual([s.text for s in segments], ['hi', 'On screen: A gate.'])
        vlm.side_effect = ModelCallError('boom')
        with mock.patch('documents.pipeline.speech.media.windows', side_effect=NoAudio('none')):
            with self.assertRaisesMessage(ModelCallError, 'boom'):
                speech.parse('clip.mp4', b'x', self.OPTIONS, self.models(), with_frames=True)


@unittest.skipUnless(shutil.which('ffmpeg'), 'ffmpeg is not installed')
class RealFfmpegTests(SimpleTestCase):
    """Runs FFmpeg for real: a 20 s clip whose picture changes at 10 s, with a tone as audio."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        with tempfile.TemporaryDirectory() as work:
            path = os.path.join(work, 'clip.mp4')
            subprocess.run([
                'ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', 'color=c=red:s=320x240:r=5:d=10',
                '-f', 'lavfi', '-i', 'color=c=blue:s=320x240:r=5:d=10', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=20',
                '-filter_complex', '[0:v][1:v]concat=n=2:v=1[v]', '-map', '[v]', '-map', '2:a', '-c:v', 'libx264',
                '-pix_fmt', 'yuv420p', '-shortest', path], check=True)
            with open(path, 'rb') as handle:
                cls.video = handle.read()

    def test_frames_are_taken_at_the_interval_and_unchanged_ones_dropped(self):
        kept, interval = media.frames(self.video, 'clip.mp4', 5, 50)
        self.assertEqual(interval, 5)
        self.assertEqual([second for second, _ in kept], [0, 10])  # red at 0 and 5 (same), blue at 10 and 15 (same)
        self.assertTrue(all(jpeg[:2] == b'\xff\xd8' for _, jpeg in kept))

    def test_the_interval_widens_to_fit_max_frames(self):
        _, interval = media.frames(self.video, 'clip.mp4', 1, 2)
        self.assertEqual(interval, 10)

    def test_audio_is_cut_into_windows(self):
        parts = media.windows(self.video, 'clip.mp4', 10)
        self.assertEqual([start for start, _ in parts], [0, 10])
