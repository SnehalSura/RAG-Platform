import json
from types import SimpleNamespace
from unittest import mock

from django.test import SimpleTestCase

from instances.models import ConfigModelBinding, InstanceFileTypeConfig
from registry import services as model_services
from registry.models import ModelEndpoint
from registry.services import ModelCallError

from .models import IngestionJob
from .pipeline import PipelineError, mineru, parsers, runner
from .test_pipeline import PipelineFixture

CONTENT = [
    {'type': 'text', 'text': 'Cover blurb before any heading.', 'page_idx': 0},
    {'type': 'text', 'text': 'Network Guide', 'text_level': 1, 'page_idx': 0},
    {'type': 'text', 'text': 'Intro paragraph.', 'page_idx': 0, 'bbox': [0, 0, 1, 1]},
    {'type': 'text', 'text': 'Wi-Fi', 'text_level': 2, 'page_idx': 1},
    {'type': 'text', 'text': 'Supports Wi-Fi 6.', 'page_idx': 1},
    {'type': 'table', 'table_body': '<table><tr><th>Port</th><th>Speed</th></tr><tr><td>eth0</td><td>1G</td></tr></table>', 'page_idx': 1},
    {'type': 'image', 'img_path': 'x.jpg', 'page_idx': 1},
    {'type': 'list', 'list_items': ['one', 'two'], 'page_idx': 1},
    {'type': 'text', 'text': 'Security', 'text_level': 2, 'page_idx': 2},
    {'type': 'text', 'text': 'WPA3 is supported.', 'page_idx': 2},
]


def response(items=CONTENT, name='guide'):
    return {'results': {name: {'content_list': json.dumps(items)}}}


class SectionTests(SimpleTestCase):
    def test_sections_follow_headings_with_their_path_and_page(self):
        segments = mineru.sections(CONTENT)
        self.assertEqual([s.meta.get('heading') for s in segments],
                         [None, 'Network Guide', 'Network Guide > Wi-Fi', 'Network Guide > Security'])
        self.assertEqual([s.meta['page'] for s in segments], [1, 1, 2, 3])  # MinerU pages start at 0
        self.assertEqual(segments[0].text, 'Cover blurb before any heading.')
        wifi = segments[2].text
        self.assertTrue(wifi.startswith('Network Guide > Wi-Fi\nSupports Wi-Fi 6.'))
        self.assertIn('Port | Speed\neth0 | 1G', wifi)  # tables become readable rows
        self.assertIn('one\ntwo', wifi)
        self.assertNotIn('x.jpg', wifi)

    def test_a_section_continuing_on_the_next_page_keeps_its_heading_and_page(self):
        items = [{'type': 'text', 'text': 'Specs', 'text_level': 1, 'page_idx': 0}, {'type': 'text', 'text': 'A', 'page_idx': 0},
                 {'type': 'text', 'text': 'B', 'page_idx': 1}]
        segments = mineru.sections(items)
        self.assertEqual([(s.text, s.meta['page'], s.meta['heading']) for s in segments], [('Specs' + chr(10) + 'A', 1, 'Specs'), ('Specs' + chr(10) + 'B', 2, 'Specs')])

    def test_table_text(self):
        self.assertEqual(mineru.html_table_to_text('<table><tr><td>a</td><td> b  c </td></tr><tr><td></td></tr></table>'), 'a | b c')
        self.assertEqual(mineru.html_table_to_text(None), '')

    def test_content_list_formats(self):
        self.assertEqual(len(mineru.content_list(response(), 'guide.pdf')), len(CONTENT))
        self.assertEqual(len(mineru.content_list({'results': {'other': {'content_list': CONTENT}}}, 'guide.pdf')), len(CONTENT))  # list, one result
        with self.assertRaisesMessage(PipelineError, 'cannot read'):
            mineru.content_list({'detail': 'nope'}, 'guide.pdf')
        with self.assertRaisesMessage(PipelineError, 'cannot read'):
            mineru.content_list({'results': {'a': {'content_list': 'not json'}}}, 'guide.pdf')

    def test_request_fields_match_the_service(self):
        fields = mineru.request_fields({'lang': 'ch', 'formula_enable': False, 'parse_method': 'ocr'})
        self.assertEqual((fields['lang_list'], fields['backend'], fields['parse_method']), ('ch', 'pipeline', 'ocr'))
        self.assertEqual((fields['formula_enable'], fields['table_enable']), ('false', 'true'))
        self.assertEqual((fields['return_content_list'], fields['return_md'], fields['end_page_id']), ('true', 'false', '99999'))
        self.assertEqual(mineru.request_fields({})['backend'], 'pipeline')  # unset options fall back to the defaults

    def test_pdf_and_docx_only(self):
        self.assertIsNone(parsers.unreadable_reason('pdf', 'a.pdf', 'advanced_mineru'))
        self.assertIsNone(parsers.unreadable_reason('docx', 'a.docx', 'advanced_mineru'))
        self.assertIn('PDF and DOCX', parsers.unreadable_reason('docx', 'a.rtf', 'advanced_mineru'))


class ClientTests(SimpleTestCase):
    def endpoint(self, url='http://172.16.15.111:7999', **config):
        return SimpleNamespace(name='mineru', model_type='mineru', endpoint_url=url, config=config, api_key='',
                               certificates=SimpleNamespace(all=lambda: []), verify_ssl=True, model_id='')

    @staticmethod
    def reply(payload, status=200):
        return mock.Mock(ok=status < 400, status_code=status, json=lambda: payload, text=json.dumps(payload), reason='x')

    @mock.patch('registry.services.time.sleep')
    @mock.patch('registry.services.requests.request')
    def test_file_is_submitted_polled_and_fetched(self, request, sleep):
        request.side_effect = [
            self.reply({'task_id': 't1', 'status': 'pending'}),
            self.reply({'status': 'processing'}),
            self.reply({'status': 'completed'}),
            self.reply({'results': {'guide': {'content_list': '[]'}}}),
        ]
        result = model_services.mineru_parse(self.endpoint(), 'guide.pdf', b'%PDF', {'lang_list': 'en'})
        self.assertEqual(result, {'results': {'guide': {'content_list': '[]'}}})
        calls = [(c.args[0], c.args[1]) for c in request.call_args_list]
        self.assertEqual(calls, [('POST', 'http://172.16.15.111:7999/tasks'), ('GET', 'http://172.16.15.111:7999/tasks/t1'),
                                 ('GET', 'http://172.16.15.111:7999/tasks/t1'), ('GET', 'http://172.16.15.111:7999/tasks/t1/result')])
        upload = request.call_args_list[0].kwargs
        self.assertEqual(upload['files']['files'], ('guide.pdf', b'%PDF', 'application/pdf'))
        self.assertEqual(upload['data'], {'lang_list': 'en'})
        sleep.assert_called_once()

    @mock.patch('registry.services.requests.request')
    def test_the_url_may_name_a_parse_route(self, request):
        request.return_value = self.reply({})
        with self.assertRaises(ModelCallError):  # no task id in the reply
            model_services.mineru_parse(self.endpoint('http://svc:7999/file_parse'), 'a.pdf', b'x', {})
        self.assertEqual(request.call_args.args[1], 'http://svc:7999/tasks')

    @mock.patch('registry.services.time.sleep')
    @mock.patch('registry.services.requests.request')
    def test_failed_task_and_http_errors_are_readable(self, request, sleep):
        request.side_effect = [self.reply({'task_id': 't'}), self.reply({'status': 'failed', 'error': 'bad pdf'})]
        with self.assertRaisesMessage(ModelCallError, 'could not parse "a.pdf": bad pdf'):
            model_services.mineru_parse(self.endpoint(), 'a.pdf', b'x', {})
        request.side_effect = [self.reply({'detail': 'boom'}, status=500)]
        with self.assertRaisesMessage(ModelCallError, 'HTTP 500'):
            model_services.mineru_parse(self.endpoint(), 'a.pdf', b'x', {})
        request.side_effect = OSError('refused')
        with self.assertRaisesMessage(ModelCallError, 'Could not reach'):
            model_services.mineru_parse(self.endpoint(), 'a.pdf', b'x', {})

    @mock.patch('registry.services.time.monotonic', side_effect=[0] + [5000] * 20)
    @mock.patch('registry.services.time.sleep')
    @mock.patch('registry.services.requests.request')
    def test_gives_up_after_the_timeout(self, request, sleep, clock):
        request.side_effect = [self.reply({'task_id': 't'}), self.reply({'status': 'processing'})]
        with self.assertRaisesMessage(ModelCallError, 'did not finish'):
            model_services.mineru_parse(self.endpoint(timeout=60), 'a.pdf', b'x', {})

    @mock.patch('registry.services.requests.get')
    def test_connection_check_uses_health(self, get):
        get.return_value = mock.Mock(ok=True, status_code=200, text='{}', reason='OK')
        self.assertTrue(model_services.test_connection(self.endpoint())['ok'])
        self.assertEqual(get.call_args.args[0], 'http://172.16.15.111:7999/health')


@mock.patch('documents.pipeline.runner.vectorstore')
@mock.patch('documents.pipeline.runner.model_services.embed_texts')
@mock.patch('documents.pipeline.runner.storage.get_bytes', return_value=b'%PDF-fake')
@mock.patch('documents.pipeline.mineru.model_services.mineru_parse')
class MineruRunnerTests(PipelineFixture):
    def setUp(self):
        super().setUp()
        self.mineru = ModelEndpoint.objects.create(name='mineru', model_type='mineru', endpoint_url='http://m:8000/parse/')

    def configure_mineru(self, with_service=True):
        config = self.configure('pdf', 'advanced_mineru', {'strategy': 'fixed', 'params': {'chunk_size': 500}})
        if with_service:
            ConfigModelBinding.objects.create(config=config, role='mineru', model_endpoint=self.mineru)
        return config

    def run_job(self, document):
        runner.vectorstore.collection_name.return_value = 'inst_1_pdf'
        job = IngestionJob.objects.create(document=document)
        runner.run(job.pk)
        job.refresh_from_db()
        document.refresh_from_db()
        return job

    def test_pdf_is_parsed_by_mineru_chunked_and_indexed(self, parse, get_bytes, embed, store):
        self.configure_mineru()
        parse.return_value = response()
        embed.side_effect = lambda endpoint, texts: [[0.1, 0.2, 0.3] for _ in texts]
        document = self.document('guide.pdf', 'pdf')
        job = self.run_job(document)
        self.assertEqual((job.status, document.status), ('succeeded', 'ready'), job.error)
        self.assertEqual(parse.call_args.args[:3], (self.mineru, 'guide.pdf', b'%PDF-fake'))
        texts = [c.text for c in document.chunks.order_by('index')]
        self.assertTrue(any('Network Guide > Wi-Fi' in t and 'Supports Wi-Fi 6.' in t for t in texts))
        self.assertTrue(all(c.metadata.get('page') for c in document.chunks.all()))

    def test_missing_service_and_bad_responses_fail_clearly(self, parse, get_bytes, embed, store):
        self.configure_mineru(with_service=False)
        self.assertIn('MinerU service', self.run_job(self.document('guide.pdf', 'pdf')).error)
        parse.assert_not_called()
        InstanceFileTypeConfig.objects.all().delete()
        self.configure_mineru()
        parse.return_value = {'oops': True}
        self.assertIn('cannot read', self.run_job(self.document('two.pdf', 'pdf')).error)
        parse.return_value = response([])
        self.assertIn('no text', self.run_job(self.document('three.pdf', 'pdf')).error)
        parse.side_effect = ModelCallError('Could not reach "mineru": refused')
        self.assertIn('Could not reach', self.run_job(self.document('four.pdf', 'pdf')).error)


class ErrorTextTests(SimpleTestCase):
    def test_html_error_pages_become_plain_text(self):
        page = '<html><head><style>body { margin: 0; }</style></head><body><h1>500 Internal Server Error</h1><p>Exception inside application.</p></body></html>'
        self.assertEqual(model_services._error_text(mock.Mock(text=page, reason='x')), '500 Internal Server Error Exception inside application.')
        self.assertEqual(model_services._error_text(mock.Mock(text='plain', reason='x')), 'plain')
