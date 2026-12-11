import io
import os
import zipfile
from unittest import mock

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase
from rest_framework.test import APIClient

from accounts.roles import sync_profile
from catalog import registry as catalog_registry
from instances.models import ConfigModelBinding, Instance, InstanceFileTypeConfig
from registry.models import ModelEndpoint
from registry.services import ModelCallError

from . import retrieval
from .models import Chunk, Document, IngestionJob
from .pipeline import PipelineError, chunkers, legacy, parsers, runner
from .pipeline.parsers import Segment

User = get_user_model()


def tiny_pdf(pages):
    """A minimal valid PDF with one line of text per page."""
    objects = ['<< /Type /Catalog /Pages 2 0 R >>']
    kids = ' '.join(f'{3 + i * 2} 0 R' for i in range(len(pages)))
    objects.append(f'<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>')
    for i, text in enumerate(pages):
        page_id, content_id = 3 + i * 2, 4 + i * 2
        objects.append(f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 200] /Contents {content_id} 0 R '
                       f'/Resources << /Font << /F1 {3 + len(pages) * 2} 0 R >> >> >>')
        stream = f'BT /F1 14 Tf 20 100 Td ({text}) Tj ET'
        objects.append(f'<< /Length {len(stream)} >>\nstream\n{stream}\nendstream')
    objects.append('<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>')
    out, offsets = b'%PDF-1.4\n', []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f'{number} 0 obj\n{body}\nendobj\n'.encode()
    xref = len(out)
    out += f'xref\n0 {len(objects) + 1}\n0000000000 65535 f \n'.encode()
    for offset in offsets:
        out += f'{offset:010d} 00000 n \n'.encode()
    out += f'trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF'.encode()
    return out


def tiny_docx(paragraphs):
    from docx import Document as DocxDocument
    document = DocxDocument()
    for text in paragraphs:
        document.add_paragraph(text)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def tiny_xlsx(sheets):
    from openpyxl import Workbook
    workbook = Workbook()
    workbook.remove(workbook.active)
    for name, rows in sheets.items():
        sheet = workbook.create_sheet(name)
        for row in rows:
            sheet.append(row)
    buffer = io.BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


class ParserTests(SimpleTestCase):
    def parse(self, approach, file_type, name, data, **options):
        return parsers.parse(approach, file_type, name, data, options)

    def test_pdf_pages_become_segments_with_page_numbers(self):
        segments = self.parse('basic_parsing', 'pdf', 'a.pdf', tiny_pdf(['First page text', 'Second page text']))
        self.assertEqual([(s.text, s.meta['page']) for s in segments], [('First page text', 1), ('Second page text', 2)])

    def test_pdf_without_text_and_corrupt_pdf_explain_themselves(self):
        with self.assertRaisesMessage(PipelineError, 'could not be read'):
            self.parse('basic_parsing', 'pdf', 'a.pdf', b'not a pdf at all')
        with self.assertRaisesMessage(PipelineError, 'No text could be extracted'):
            self.parse('basic_parsing', 'pdf', 'a.pdf', tiny_pdf(['']))

    def test_docx(self):
        segments = self.parse('basic_parsing', 'docx', 'a.docx', tiny_docx(['Hello world', 'Second paragraph']))
        self.assertEqual([s.text for s in segments], ['Hello world', 'Second paragraph'])
        with self.assertRaises(PipelineError):
            self.parse('basic_parsing', 'docx', 'a.docx', b'junk')

    def test_text_html_json_xml(self):
        self.assertEqual([s.text for s in self.parse('basic_parsing', 'text', 'a.txt', b'one\n\ntwo')], ['one', 'two'])
        html = b'<html><head><style>x{}</style></head><body><h1>Title</h1><p>Body &amp; text</p><script>var a;</script></body></html>'
        self.assertEqual([s.text for s in self.parse('basic_parsing', 'other', 'a.html', html)], ['Title', 'Body & text'])
        self.assertIn('"a": 1', self.parse('basic_parsing', 'other', 'a.json', b'{"a":1}')[0].text)
        self.assertEqual(self.parse('basic_parsing', 'other', 'a.xml', b'<r><a>x</a><b>y</b></r>')[0].text, 'x\ny')
        with self.assertRaises(PipelineError):
            self.parse('basic_parsing', 'other', 'a.json', b'{bad')

    def test_legacy_and_unsupported_formats_have_clear_reasons(self):
        self.assertIsNone(parsers.unreadable_reason('docx', 'a.doc'))  # converted with LibreOffice
        self.assertIsNone(parsers.unreadable_reason('spreadsheet', 'a.xls'))
        self.assertIn('cannot be processed', parsers.unreadable_reason('docx', 'a.rtf'))
        self.assertIn('cannot be processed', parsers.unreadable_reason('other', 'a.pptx'))
        self.assertIsNone(parsers.unreadable_reason('pdf', 'A.PDF'))

    def test_csv_basic_keeps_header_per_row(self):
        data = b'name,city\nAsha,Pune\nVikram,Mumbai\n'
        segments = self.parse('tabular_basic', 'spreadsheet', 'a.csv', data)
        self.assertEqual([(s.text, s.header, s.meta['row']) for s in segments],
                         [('Asha | Pune', 'name | city', 2), ('Vikram | Mumbai', 'name | city', 3)])

    def test_csv_options_header_row_and_delimiter(self):
        data = b'ignored line\nname;city\nAsha;Pune\n'
        segments = self.parse('tabular_basic', 'spreadsheet', 'a.csv', data, header_row=2, delimiter=';')
        self.assertEqual(segments[0].text, 'Asha | Pune')

    def test_structured_formats_and_column_descriptions(self):
        data = b'name,age\nAsha,31\nVikram,40\n'
        key_value = self.parse('tabular_structured', 'spreadsheet', 'a.csv', data, row_format='key_value')
        self.assertEqual(key_value[0].text, 'name: Asha; age: 31')
        self.assertIn('"name": "Asha"', self.parse('tabular_structured', 'spreadsheet', 'a.csv', data, row_format='json')[0].text)
        self.assertIn('| --- | --- |', self.parse('tabular_structured', 'spreadsheet', 'a.csv', data, row_format='markdown')[0].text)
        described = self.parse('tabular_structured', 'spreadsheet', 'a.csv', data, describe_columns=True)
        self.assertIn('age (integer)', described[0].text)

    def test_xlsx_sheets(self):
        data = tiny_xlsx({'People': [['name', 'city'], ['Asha', 'Pune']], 'Empty': []})
        segments = self.parse('tabular_basic', 'spreadsheet', 'a.xlsx', data)
        self.assertEqual((segments[0].text, segments[0].meta['sheet']), ('Asha | Pune', 'People'))
        with self.assertRaisesMessage(PipelineError, 'Sheet "Nope" was not found'):
            self.parse('tabular_basic', 'spreadsheet', 'a.xlsx', data, sheet='Nope')

    def test_table_without_rows(self):
        with self.assertRaisesMessage(PipelineError, 'No data rows'):
            self.parse('tabular_basic', 'spreadsheet', 'a.csv', b'only,a,header\n')

    def test_unimplemented_approach(self):
        with self.assertRaisesMessage(PipelineError, 'not implemented yet'):
            self.parse('advanced_docling', 'pdf', 'a.pdf', b'x')


class ChunkerTests(SimpleTestCase):
    @staticmethod
    def pages(count=3, words=120):
        return [Segment(' '.join(f'word{p}_{w}' for w in range(words)), {'page': p}) for p in range(1, count + 1)]

    def test_fixed_respects_size_and_tracks_pages(self):
        chunks = chunkers.chunk('fixed', self.pages(), {'chunk_size': 300})
        self.assertTrue(all(len(c.text) <= 300 for c in chunks))
        self.assertEqual(chunks[0].meta['page'], 1)
        self.assertEqual(chunks[-1].meta.get('page_end', chunks[-1].meta['page']), 3)
        joined = ' '.join(c.text for c in chunks)
        self.assertIn('word3_119', joined)  # nothing lost

    def test_overlapping_repeats_text_between_chunks(self):
        chunks = chunkers.chunk('overlapping', self.pages(1, 200), {'chunk_size': 300, 'chunk_overlap': 80})
        self.assertGreater(len(chunks), 2)
        for first, second in zip(chunks, chunks[1:]):
            self.assertTrue(set(first.text.split()[-3:]) & set(second.text.split()[:20]))

    def test_hierarchical_children_carry_parent_context(self):
        chunks = chunkers.chunk('hierarchical', self.pages(2), {'parent_chunk_size': 900, 'child_chunk_size': 200})
        self.assertTrue(all(len(c.text) <= 200 and len(c.context_text) > len(c.text) for c in chunks))
        self.assertTrue(all(c.text in c.context_text for c in chunks))

    def test_row_based_groups_rows_and_repeats_header(self):
        segments = [Segment(f'v{i} | x', {'sheet': 's', 'row': i + 1}, header='a | b') for i in range(5)]
        chunks = chunkers.chunk('row_based', segments, {'rows_per_chunk': 2})
        self.assertEqual(len(chunks), 3)
        self.assertEqual(chunks[0].text, 'a | b\nv0 | x\nv1 | x')
        self.assertEqual((chunks[0].meta['row'], chunks[0].meta['row_end']), (1, 2))

    def test_row_based_starts_new_chunk_per_sheet_and_keeps_column_notes_separate(self):
        segments = [Segment('Columns: a', {'sheet': 's1', 'kind': 'columns'}),
                    Segment('r1', {'sheet': 's1', 'row': 2}), Segment('r2', {'sheet': 's2', 'row': 2})]
        chunks = chunkers.chunk('row_based', segments, {'rows_per_chunk': 5})
        self.assertEqual([c.text for c in chunks], ['Columns: a', 'r1', 'r2'])

    def test_semantic_splits_where_topic_changes(self):
        sentences = ['Cats purr softly. ' * 1, 'Cats chase mice. ', 'Cats sleep a lot. ',
                     'Stocks fell sharply today. ', 'Markets reacted to rates. ', 'Bonds yields rose. ']
        text = ' '.join(sentences) * 1

        def embed(texts):  # topic 1 -> [1, 0], topic 2 -> [0, 1]
            return [[1.0, 0.0] if ('Cats' in t) else [0.0, 1.0] for t in texts]

        chunks = chunkers.chunk('semantic', [Segment(text)], {'breakpoint_percentile': 50, 'min_chunk_size': 10}, embed)
        self.assertEqual(len(chunks), 2)
        self.assertIn('Cats', chunks[0].text)
        self.assertNotIn('Cats', chunks[1].text)

    def test_semantic_on_tiny_text_falls_back(self):
        chunks = chunkers.chunk('semantic', [Segment('Just one short sentence.')], {}, lambda t: [[1.0]] * len(t))
        self.assertEqual(len(chunks), 1)

    def test_unknown_strategy_and_empty_input(self):
        with self.assertRaises(PipelineError):
            chunkers.chunk('time_based', self.pages(), {})
        with self.assertRaises(PipelineError):
            chunkers.chunk('fixed', [Segment('   ')], {'chunk_size': 100})


class PipelineFixture(TestCase):
    def setUp(self):
        self.owner = User.objects.create(username='owner')
        sync_profile(self.owner, ['developer'], 'owner')
        self.llm = ModelEndpoint.objects.create(name='llm', model_type='llm', endpoint_url='http://x/v1')
        self.embedding = ModelEndpoint.objects.create(name='emb', model_type='embedding', endpoint_url='http://x/v1')
        self.reranker = ModelEndpoint.objects.create(name='rr', model_type='reranker', endpoint_url='http://x/v1')
        self.instance = Instance.objects.create(name='Docs', owner=self.owner, llm=self.llm)

    def configure(self, file_type, approach, chunking, retrieval_cfg=None, reranker=False):
        config = InstanceFileTypeConfig.objects.create(
            instance=self.instance, file_type=file_type, approach_id=approach, options={},
            chunking=chunking, retrieval=retrieval_cfg or {'strategy': 'similarity', 'params': {'top_k': 3}})
        ConfigModelBinding.objects.create(config=config, role='embedding', model_endpoint=self.embedding)
        if reranker:
            ConfigModelBinding.objects.create(config=config, role='reranker', model_endpoint=self.reranker)
        return config

    def document(self, name='a.txt', file_type='text'):
        return Document.objects.create(instance=self.instance, file_type=file_type, original_name=name,
                                       object_key=f'k/{name}', size=10)


@mock.patch('documents.pipeline.runner.vectorstore')
@mock.patch('documents.pipeline.runner.model_services.embed_texts')
@mock.patch('documents.pipeline.runner.storage.get_bytes')
class RunnerTests(PipelineFixture):
    def run_job(self, document):
        job = IngestionJob.objects.create(document=document)
        runner.run(job.pk)
        job.refresh_from_db()
        document.refresh_from_db()
        return job

    def test_successful_run_stores_chunks_and_vectors(self, get_bytes, embed, store):
        self.configure('text', 'basic_parsing', {'strategy': 'fixed', 'params': {'chunk_size': 100}})
        get_bytes.return_value = ('para one. ' * 40).encode()
        embed.side_effect = lambda endpoint, texts: [[0.1, 0.2, 0.3] for _ in texts]
        store.collection_name.return_value = 'inst_1_text'
        document = self.document()
        job = self.run_job(document)
        self.assertEqual((job.status, job.progress, job.stage), ('succeeded', 100, 'done'))
        self.assertEqual((document.status, document.chunk_count), ('ready', document.chunks.count()))
        self.assertGreater(document.chunk_count, 2)
        store.ensure_collection.assert_called_once_with('inst_1_text', 3)
        rows = store.insert.call_args.args[1]
        self.assertEqual({r['chunk_id'] for r in rows}, set(document.chunks.values_list('pk', flat=True)))
        self.assertEqual(job.config_snapshot['approach_id'], 'basic_parsing')

    def test_reprocessing_replaces_previous_chunks_and_vectors(self, get_bytes, embed, store):
        self.configure('text', 'basic_parsing', {'strategy': 'fixed', 'params': {'chunk_size': 100}})
        get_bytes.return_value = b'hello world. ' * 30
        embed.side_effect = lambda endpoint, texts: [[0.5, 0.5] for _ in texts]
        store.collection_name.return_value = 'c'
        document = self.document()
        self.run_job(document)
        first_ids = set(document.chunks.values_list('pk', flat=True))
        self.run_job(document)
        self.assertFalse(first_ids & set(document.chunks.values_list('pk', flat=True)))
        self.assertEqual(store.delete_document.call_count, 2)

    def test_parse_error_marks_failed_with_reason(self, get_bytes, embed, store):
        self.configure('pdf', 'basic_parsing', {'strategy': 'fixed', 'params': {}})
        get_bytes.return_value = b'not a pdf'
        job = self.run_job(self.document('a.pdf', 'pdf'))
        self.assertEqual(job.status, 'failed')
        self.assertIn('could not be read', job.error)
        self.assertEqual(Document.objects.get().status, 'failed')

    def test_embedding_failure_is_reported(self, get_bytes, embed, store):
        self.configure('text', 'basic_parsing', {'strategy': 'fixed', 'params': {}})
        get_bytes.return_value = b'some text here'
        embed.side_effect = ModelCallError('Could not reach "emb": refused')
        job = self.run_job(self.document())
        self.assertEqual(job.status, 'failed')
        self.assertIn('refused', job.error)

    def test_unimplemented_approach_fails_clearly(self, get_bytes, embed, store):
        self.configure('image', 'clip', None)
        job = self.run_job(self.document('p.png', 'image'))
        self.assertIn('not implemented yet', job.error)
        get_bytes.assert_not_called()

    def test_unexpected_exception_does_not_leave_document_processing(self, get_bytes, embed, store):
        self.configure('text', 'basic_parsing', {'strategy': 'fixed', 'params': {}})
        get_bytes.side_effect = RuntimeError('minio exploded')
        job = self.run_job(self.document())
        self.assertEqual((job.status, Document.objects.get().status), ('failed', 'failed'))
        self.assertIn('minio exploded', job.error)

    def test_missing_config_after_edit(self, get_bytes, embed, store):
        job = self.run_job(self.document())
        self.assertIn('no longer configured', job.error)


class RetrievalMathTests(SimpleTestCase):
    def test_threshold_and_top_k(self):
        candidates = [{'score': s} for s in (0.9, 0.5, 0.2)]
        self.assertEqual(len(retrieval._similarity(candidates, {'top_k': 2})), 2)
        self.assertEqual(len(retrieval._similarity(candidates, {'top_k': 5, 'score_threshold': 0.4})), 2)
        self.assertEqual(retrieval._similarity(candidates, {'top_k': 5, 'score_threshold': 0.95}), [])

    def test_mmr_prefers_diverse_results(self):
        candidates = [
            {'score': 0.95, 'vector': [1.0, 0.0], 'id': 'a'},
            {'score': 0.94, 'vector': [1.0, 0.01], 'id': 'a_dup'},  # nearly identical to the best
            {'score': 0.70, 'vector': [0.0, 1.0], 'id': 'b'},
        ]
        picked = retrieval._mmr([1.0, 0.0], candidates, {'top_k': 2, 'lambda_mult': 0.5})
        self.assertEqual([c['id'] for c in picked], ['a', 'b'])
        relevance_only = retrieval._mmr([1.0, 0.0], candidates, {'top_k': 2, 'lambda_mult': 1.0})
        self.assertEqual([c['id'] for c in relevance_only], ['a', 'a_dup'])

    def test_hybrid_lets_keywords_lift_a_result(self):
        candidates = [{'chunk_id': 1, 'score': 0.60}, {'chunk_id': 2, 'score': 0.58}]
        texts = {1: 'general networking overview', 2: 'the OFDMA feature explained'}
        dense_only = retrieval._hybrid('OFDMA', [dict(c) for c in candidates], texts, {'dense_weight': 1.0, 'top_k': 2})
        self.assertEqual(dense_only[0]['chunk_id'], 1)
        blended = retrieval._hybrid('OFDMA', [dict(c) for c in candidates], texts, {'dense_weight': 0.3, 'top_k': 2})
        self.assertEqual(blended[0]['chunk_id'], 2)


@mock.patch('documents.retrieval.vectorstore.search')
@mock.patch('documents.retrieval.model_services.rerank_documents')
@mock.patch('documents.retrieval.model_services.embed_texts')
class RetrieveInstanceTests(PipelineFixture):
    def ready_document(self, name, file_type, texts):
        document = Document.objects.create(instance=self.instance, file_type=file_type, original_name=name,
                                           object_key=f'k/{name}', size=1, status='ready', chunk_count=len(texts))
        return [Chunk.objects.create(document=document, index=i, text=t, collection='c', metadata={'page': i + 1})
                for i, t in enumerate(texts)]

    def test_single_file_type_with_reranker_reorders(self, embed, rerank, search):
        self.configure('pdf', 'basic_parsing', {'strategy': 'fixed', 'params': {}}, reranker=True)
        chunks = self.ready_document('a.pdf', 'pdf', ['alpha', 'beta', 'gamma'])
        embed.return_value = [[1.0]]
        search.return_value = [{'chunk_id': c.pk, 'document_id': c.document_id, 'score': s}
                               for c, s in zip(chunks, (0.9, 0.8, 0.7))]
        rerank.return_value = [(2, 0.99), (0, 0.5)]
        hits = retrieval.retrieve(self.instance, 'q')
        self.assertEqual([h.chunk.text for h in hits], ['gamma', 'alpha'])
        self.assertEqual(hits[0].score, 0.99)

    def test_two_file_types_are_fused_with_rrf(self, embed, rerank, search):
        self.configure('pdf', 'basic_parsing', {'strategy': 'fixed', 'params': {}})
        self.configure('text', 'basic_parsing', {'strategy': 'fixed', 'params': {}})
        pdf = self.ready_document('a.pdf', 'pdf', ['pdf-1', 'pdf-2'])
        txt = self.ready_document('b.txt', 'text', ['txt-1'])
        embed.return_value = [[1.0]]
        by_collection = {
            f'inst_{self.instance.pk}_pdf': [{'chunk_id': c.pk, 'document_id': 1, 'score': 0.9 - i / 10} for i, c in enumerate(pdf)],
            f'inst_{self.instance.pk}_text': [{'chunk_id': txt[0].pk, 'document_id': 2, 'score': 0.8}],
        }
        search.side_effect = lambda name, vector, limit, with_vectors=False: by_collection[name]
        hits = retrieval.retrieve(self.instance, 'q')
        self.assertEqual({h.chunk.text for h in hits}, {'pdf-1', 'pdf-2', 'txt-1'})
        self.assertEqual({hits[0].chunk.text, hits[1].chunk.text}, {'pdf-1', 'txt-1'})  # both rank 1 in their list

    def test_skips_file_types_with_no_ready_documents_and_unimplemented_approaches(self, embed, rerank, search):
        self.configure('pdf', 'basic_parsing', {'strategy': 'fixed', 'params': {}})
        self.configure('image', 'clip', None)
        self.assertEqual(retrieval.retrieve(self.instance, 'q'), [])
        embed.assert_not_called()

    def test_hierarchical_hit_uses_parent_text_as_context(self, embed, rerank, search):
        self.configure('text', 'basic_parsing', {'strategy': 'hierarchical', 'params': {}})
        document = Document.objects.create(instance=self.instance, file_type='text', original_name='a.txt',
                                           object_key='k', size=1, status='ready', chunk_count=1)
        chunk = Chunk.objects.create(document=document, index=0, text='child', context_text='the whole parent', collection='c')
        embed.return_value = [[1.0]]
        search.return_value = [{'chunk_id': chunk.pk, 'document_id': document.pk, 'score': 0.9}]
        self.assertEqual(retrieval.retrieve(self.instance, 'q')[0].context, 'the whole parent')


class JobApiTests(PipelineFixture):
    def setUp(self):
        super().setUp()
        self.admin = User.objects.create(username='admin')
        sync_profile(self.admin, ['admin'], 'admin')
        self.other = User.objects.create(username='other')
        sync_profile(self.other, ['developer'], 'other')
        self.end_user = User.objects.create(username='eu')
        sync_profile(self.end_user, ['end_user'], 'eu')
        self.document_obj = self.document()
        self.job = IngestionJob.objects.create(document=self.document_obj, status='succeeded', progress=100)

    def api(self, user):
        client = APIClient()
        client.force_authenticate(User.objects.get(pk=user.pk))
        return client

    def test_job_listing_scoped_by_ownership(self):
        owner_jobs = self.api(self.owner).get('/api/v1/jobs/').data
        self.assertEqual([j['id'] for j in owner_jobs], [self.job.pk])
        self.assertEqual(self.api(self.admin).get(f'/api/v1/jobs/?instance={self.instance.pk}').data[0]['id'], self.job.pk)
        self.assertEqual(self.api(self.other).get('/api/v1/jobs/').data, [])
        self.assertEqual(self.api(self.other).get(f'/api/v1/jobs/{self.job.pk}/').status_code, 404)
        self.assertEqual(self.api(self.end_user).get('/api/v1/jobs/').status_code, 403)

    @mock.patch('documents.tasks.process_job.delay')
    def test_reprocess_queues_a_new_job(self, delay):
        delay.return_value = mock.Mock(id='abc')
        with self.captureOnCommitCallbacks(execute=True):
            response = self.api(self.owner).post(f'/api/v1/documents/{self.document_obj.pk}/reprocess/')
        self.assertEqual(response.status_code, 202)
        self.assertEqual(IngestionJob.objects.filter(document=self.document_obj).count(), 2)
        delay.assert_called_once()
        self.assertEqual(self.api(self.other).post(f'/api/v1/documents/{self.document_obj.pk}/reprocess/').status_code, 404)
        self.assertEqual(self.api(self.end_user).post(f'/api/v1/documents/{self.document_obj.pk}/reprocess/').status_code, 403)


@mock.patch('documents.storage.put_file')
class UploadGateTests(PipelineFixture):
    def upload(self, name, content=b'data'):
        from django.core.files.uploadedfile import SimpleUploadedFile
        client = APIClient()
        client.force_authenticate(User.objects.get(pk=self.owner.pk))
        return client.post(f'/api/v1/instances/{self.instance.pk}/documents/',
                           {'files': [SimpleUploadedFile(name, content)]}, format='multipart')

    def test_unimplemented_approach_blocks_upload(self, put):
        self.configure('image', 'clip', None)
        response = self.upload('pic.png')
        self.assertEqual(response.status_code, 400)
        self.assertIn('not available yet', response.data['errors'][0])
        put.assert_not_called()

    @mock.patch('documents.tasks.process_job.delay')
    def test_legacy_formats_are_accepted_and_converted_later(self, delay, put):
        self.configure('docx', 'basic_parsing', {'strategy': 'fixed', 'params': {}})
        self.configure('spreadsheet', 'tabular_basic', {'strategy': 'row_based', 'params': {}})
        self.assertEqual(self.upload('old.doc').status_code, 201)
        self.assertEqual(self.upload('old.xls').status_code, 201)

    @mock.patch('documents.tasks.process_job.delay')
    def test_accepted_upload_queues_processing(self, delay, put):
        delay.return_value = mock.Mock(id='task-1')
        self.configure('text', 'basic_parsing', {'strategy': 'fixed', 'params': {}})
        with self.captureOnCommitCallbacks(execute=True):
            response = self.upload('notes.txt', b'hello')
        self.assertEqual(response.status_code, 201)
        job = IngestionJob.objects.get()
        delay.assert_called_once_with(job.pk)
        self.assertEqual(IngestionJob.objects.get().celery_task_id, 'task-1')
        self.assertEqual(Document.objects.get().status, 'uploaded')


class CatalogImplementedFlagTests(SimpleTestCase):
    def test_exactly_the_built_approaches_are_marked_implemented(self):
        built = {a.id for a in catalog_registry.APPROACHES.values() if a.implemented}
        self.assertEqual(built, {'basic_parsing', 'tabular_basic', 'tabular_structured', 'colpali', 'vlm_caption', 'advanced_mineru', 'audio_stt', 'video_stt'})

    def test_every_implemented_chunker_exists(self):
        for approach in catalog_registry.APPROACHES.values():
            if approach.implemented:
                for chunker in approach.chunkers:
                    self.assertIn(chunker, {'fixed', 'overlapping', 'semantic', 'hierarchical', 'row_based', 'time_based'}, approach.id)


class LegacyConversionTests(SimpleTestCase):
    def test_other_files_pass_through(self):
        self.assertEqual(legacy.convert('a.docx', b'x'), ('a.docx', b'x'))

    @mock.patch('documents.pipeline.legacy.shutil.which', return_value=None)
    def test_missing_libreoffice_is_explained(self, which):
        with self.assertRaisesMessage(PipelineError, 'need LibreOffice'):
            legacy.convert('old.doc', b'x')

    @mock.patch('documents.pipeline.legacy.subprocess.run')
    @mock.patch('documents.pipeline.legacy.shutil.which', return_value='/usr/bin/soffice')
    def test_conversion_runs_soffice_and_returns_the_new_file(self, which, run):
        def fake(command, **kwargs):
            outdir = command[command.index('--outdir') + 1]
            with open(os.path.join(outdir, 'input.docx'), 'wb') as handle:
                handle.write(b'DOCX-BYTES')
        run.side_effect = fake
        self.assertEqual(legacy.convert('Old Report.doc', b'x'), ('Old Report.docx', b'DOCX-BYTES'))
        self.assertIn('docx', run.call_args.args[0])

    @mock.patch('documents.pipeline.legacy.subprocess.run')
    @mock.patch('documents.pipeline.legacy.shutil.which', return_value='/usr/bin/soffice')
    def test_failed_conversion_is_reported(self, which, run):
        with self.assertRaisesMessage(PipelineError, 'could not be converted'):
            legacy.convert('old.xls', b'x')  # soffice "succeeds" but writes nothing
