import io
from types import SimpleNamespace
from unittest import mock

import numpy as np
from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, override_settings
from rest_framework.test import APIClient

from accounts.roles import sync_profile
from chat import services as chat_services
from instances.models import ConfigModelBinding, Instance, InstanceAccess, InstanceFileTypeConfig
from registry.models import ModelEndpoint
from registry.services import ModelCallError

from . import retrieval, storage
from .models import Chunk, Document, IngestionJob
from .pipeline import PipelineError, colpali, parsers, runner
from .test_pipeline import PipelineFixture, tiny_pdf

User = get_user_model()


def png_bytes(color=(255, 0, 0), size=(40, 30)):
    from PIL import Image
    buffer = io.BytesIO()
    Image.new('RGB', size, color).save(buffer, format='PNG')
    return buffer.getvalue()


class RenderTests(SimpleTestCase):
    def test_pdf_pages_become_jpeg_pictures_with_their_text(self):
        pages = colpali.render_pages(tiny_pdf(['First page', 'Second page']), 'a.pdf', 'pdf', 72)
        self.assertEqual([p.number for p in pages], [1, 2])
        self.assertEqual([p.text for p in pages], ['First page', 'Second page'])
        self.assertTrue(all(p.image[:2] == b'\xff\xd8' for p in pages))  # JPEG magic bytes

    def test_higher_dpi_gives_a_bigger_picture(self):
        from PIL import Image
        small, large = (colpali.render_pages(tiny_pdf(['x']), 'a.pdf', 'pdf', dpi)[0] for dpi in (72, 216))
        self.assertGreater(Image.open(io.BytesIO(large.image)).width, Image.open(io.BytesIO(small.image)).width * 2)

    def test_image_file_is_a_single_page(self):
        pages = colpali.render_pages(png_bytes(), 'photo.png', 'image', 144)
        self.assertEqual((len(pages), pages[0].number, pages[0].text), (1, 1, ''))
        self.assertEqual(pages[0].image[:2], b'\xff\xd8')

    def test_bad_inputs_have_clear_errors(self):
        with self.assertRaisesMessage(PipelineError, 'The PDF could not be read'):
            colpali.render_pages(b'not a pdf', 'a.pdf', 'pdf', 144)
        with self.assertRaisesMessage(PipelineError, 'The image could not be read'):
            colpali.render_pages(b'not an image', 'a.png', 'image', 144)

    @override_settings(COLPALI_MAX_PAGES=2)
    def test_page_limit(self):
        with self.assertRaisesMessage(PipelineError, 'the limit is 2'):
            colpali.render_pages(tiny_pdf(['a', 'b', 'c']), 'a.pdf', 'pdf', 72)


class MaxSimTests(SimpleTestCase):
    def test_maxsim_takes_best_patch_per_query_token(self):
        query = [[1, 0], [0, 1]]
        page = [[1, 0], [0.5, 0.5], [0, 0.2]]
        self.assertAlmostEqual(colpali.maxsim(query, page), 1.0 + 0.5)

    @mock.patch('documents.pipeline.colpali.vectorstore')
    def test_search_pages_ranks_by_exact_score_and_limits(self, store):
        store.search_many.return_value = [
            [{'chunk_id': 1, 'score': 0.9}, {'chunk_id': 2, 'score': 0.8}],
            [{'chunk_id': 1, 'score': 0.7}, {'chunk_id': 3, 'score': 0.6}],
        ]
        store.fetch_vectors.return_value = {
            1: [[0.1, 0.1]], 2: [[1.0, 0.0], [0.0, 1.0]], 3: [[0.2, 0.2]],  # page 2 matches both tokens exactly
        }
        ranked = colpali.search_pages('c', [[1.0, 0.0], [0.0, 1.0]], top_k=2)
        self.assertEqual([chunk_id for chunk_id, _ in ranked], [2, 3])
        self.assertAlmostEqual(ranked[0][1], 2.0)

    @mock.patch('documents.pipeline.colpali.vectorstore')
    def test_no_candidates(self, store):
        store.search_many.return_value = [[]]
        self.assertEqual(colpali.search_pages('c', [[1.0]], 3), [])
        store.fetch_vectors.assert_not_called()


class StorageTests(SimpleTestCase):
    @override_settings(MINIO_PUBLIC_ENDPOINT='192.168.1.20:9000', MINIO_BUCKET='bkt', MINIO_SECURE=False)
    def test_presigned_url_uses_the_public_address_without_network(self):
        url = storage.presigned_url('instances/1/pages/2/0001.jpg')
        self.assertTrue(url.startswith('http://192.168.1.20:9000/bkt/instances/1/pages/2/0001.jpg?'))
        self.assertIn('X-Amz-Signature=', url)


class ColpaliClientTests(SimpleTestCase):
    def endpoint(self):
        return SimpleNamespace(name='cp', endpoint_url='http://svc:7750', config={}, api_key='', certificates=SimpleNamespace(all=lambda: []),
                               verify_ssl=True, model_id='', model_type='colpali')

    @mock.patch('registry.services.requests.post')
    def test_queries_and_images(self, post):
        from registry import services
        post.return_value = mock.Mock(ok=True, status_code=200, json=lambda: {'embeddings': [[[0.1] * 128] * 11]})
        vectors = services.colpali_embed_queries(self.endpoint(), ['hello'])
        self.assertEqual((len(vectors), len(vectors[0]), len(vectors[0][0])), (1, 11, 128))
        self.assertEqual(post.call_args.args[0], 'http://svc:7750/colpali_query_embedding')
        self.assertEqual(post.call_args.kwargs['json'], {'queries': ['hello']})
        services.colpali_embed_images(self.endpoint(), ['http://x/p.jpg'])
        self.assertEqual(post.call_args.args[0], 'http://svc:7750/colpali_document_embedding')
        self.assertEqual(post.call_args.kwargs['json'], {'images': ['http://x/p.jpg']})

    @mock.patch('registry.services.requests.post')
    def test_wrong_count_or_shape_and_http_errors(self, post):
        from registry import services
        post.return_value = mock.Mock(ok=True, status_code=200, json=lambda: {'embeddings': []})
        with self.assertRaisesMessage(ModelCallError, 'unexpected ColPali response'):
            services.colpali_embed_queries(self.endpoint(), ['hello'])
        post.return_value = mock.Mock(ok=False, status_code=500, text='Internal Server Error', reason='x')
        with self.assertRaisesMessage(ModelCallError, 'HTTP 500'):
            services.colpali_embed_images(self.endpoint(), ['http://unreachable/p.jpg'])


class ColpaliFixture(PipelineFixture):
    def setUp(self):
        super().setUp()
        self.colpali = ModelEndpoint.objects.create(name='colpali', model_type='colpali', endpoint_url='http://cp:7750')
        self.vlm = ModelEndpoint.objects.create(name='vlm', model_type='vlm', endpoint_url='http://vlm/v1')

    def configure_colpali(self, file_type='pdf', vlm=True, **options):
        config = InstanceFileTypeConfig.objects.create(
            instance=self.instance, file_type=file_type, approach_id='colpali', options=options)
        ConfigModelBinding.objects.create(config=config, role='colpali', model_endpoint=self.colpali)
        if vlm:
            ConfigModelBinding.objects.create(config=config, role='vlm', model_endpoint=self.vlm)
        return config


@mock.patch('documents.pipeline.runner.vectorstore')
@mock.patch('documents.pipeline.colpali.model_services.colpali_embed_images')
@mock.patch('documents.pipeline.colpali.storage')
@mock.patch('documents.pipeline.runner.storage')
class ColpaliRunnerTests(ColpaliFixture):
    def run_job(self, document):
        runner.vectorstore.collection_name.return_value = 'inst_1_pdf'
        job = IngestionJob.objects.create(document=document)
        runner.run(job.pk)
        job.refresh_from_db()
        document.refresh_from_db()
        return job

    def test_pdf_pages_are_stored_embedded_and_indexed(self, run_storage, cp_storage, embed_images, store):
        self.configure_colpali(page_dpi=72)
        run_storage.get_bytes.return_value = tiny_pdf(['Page one', 'Page two', 'Page three'])
        cp_storage.presigned_url.side_effect = lambda key: f'http://minio/{key}'
        embed_images.side_effect = lambda model, urls: [[[0.1] * 128] * 5 for _ in urls]
        store.collection_name.return_value = 'inst_1_pdf'
        document = self.document('scan.pdf', 'pdf')
        job = self.run_job(document)

        self.assertEqual((job.status, job.progress, document.status, document.chunk_count), ('succeeded', 100, 'ready', 3))
        chunks = list(document.chunks.order_by('index'))
        self.assertEqual([c.metadata['page'] for c in chunks], [1, 2, 3])
        self.assertEqual([c.text for c in chunks], ['Page one', 'Page two', 'Page three'])
        self.assertTrue(all(c.metadata['image_key'].endswith(f'{i + 1:04d}.jpg') for i, c in enumerate(chunks)))
        self.assertEqual(run_storage.put_bytes.call_count, 3)
        store.ensure_collection.assert_called_once_with('inst_1_pdf', 128)
        inserted = [row for call in store.insert.call_args_list for row in call.args[1]]
        self.assertEqual(len(inserted), 3 * 5)  # every patch of every page
        self.assertEqual({r['chunk_id'] for r in inserted}, {c.pk for c in chunks})
        self.assertEqual({r['document_id'] for r in inserted}, {document.pk})
        batches = [call.args[1] for call in embed_images.call_args_list]
        self.assertEqual([len(b) for b in batches], [3])  # pages are sent in batches, each as downloadable URLs
        self.assertTrue(all(u.startswith('http://minio/instances/') for u in batches[0]))

    def test_image_file_is_one_page(self, run_storage, cp_storage, embed_images, store):
        self.configure_colpali(file_type='image')
        run_storage.get_bytes.return_value = png_bytes()
        cp_storage.presigned_url.return_value = 'http://minio/x.jpg'
        embed_images.side_effect = lambda model, urls: [[[0.2] * 128] * 4 for _ in urls]
        document = self.document('photo.png', 'image')
        job = self.run_job(document)
        self.assertEqual((job.status, document.chunk_count), ('succeeded', 1))

    def test_failure_cleans_up_everything(self, run_storage, cp_storage, embed_images, store):
        self.configure_colpali()
        run_storage.get_bytes.return_value = tiny_pdf(['a', 'b'])
        cp_storage.presigned_url.return_value = 'http://minio/x.jpg'
        embed_images.side_effect = ModelCallError('"colpali" returned HTTP 500: Internal Server Error')
        document = self.document('scan.pdf', 'pdf')
        job = self.run_job(document)
        self.assertEqual((job.status, document.status), ('failed', 'failed'))
        self.assertIn('HTTP 500', job.error)
        self.assertEqual(document.chunks.count(), 0)  # no half-indexed document
        run_storage.remove_prefix.assert_called()
        store.delete_document.assert_called()

    def test_missing_vlm_is_reported_before_any_work(self, run_storage, cp_storage, embed_images, store):
        self.configure_colpali(vlm=False)
        job = self.run_job(self.document('scan.pdf', 'pdf'))
        self.assertIn('vision-language model', job.error)
        run_storage.get_bytes.assert_not_called()

    def test_reprocessing_replaces_old_pages(self, run_storage, cp_storage, embed_images, store):
        self.configure_colpali(page_dpi=72)
        run_storage.get_bytes.return_value = tiny_pdf(['a'])
        cp_storage.presigned_url.return_value = 'http://minio/x.jpg'
        embed_images.side_effect = lambda model, urls: [[[0.1] * 128] * 2 for _ in urls]
        document = self.document('scan.pdf', 'pdf')
        self.run_job(document)
        first = set(document.chunks.values_list('pk', flat=True))
        self.run_job(document)
        self.assertFalse(first & set(document.chunks.values_list('pk', flat=True)))
        self.assertEqual(document.chunk_count, 1)


@mock.patch('documents.retrieval.colpali.search_pages')
@mock.patch('documents.retrieval.model_services.colpali_embed_queries')
class ColpaliRetrievalTests(ColpaliFixture):
    def page(self, name, number):
        document = Document.objects.create(instance=self.instance, file_type='pdf', original_name=name, object_key=f'k/{name}/{number}',
                                           size=1, status='ready', chunk_count=1)
        return Chunk.objects.create(document=document, index=0, text='', collection='c',
                                    metadata={'page': number, 'image_key': f'instances/1/pages/1/{number:04d}.jpg'})

    def test_hits_are_pages_with_their_vlm(self, embed_queries, search):
        self.configure_colpali(top_k_pages=2)
        pages = [self.page('a.pdf', 1), self.page('a.pdf', 2)]
        embed_queries.return_value = [[[0.1] * 128] * 3]
        search.return_value = [(pages[1].pk, 17.5), (pages[0].pk, 12.0)]
        hits = retrieval.retrieve(self.instance, 'q')
        self.assertEqual([h.chunk.metadata['page'] for h in hits], [2, 1])
        self.assertTrue(all(h.visual and h.vlm == self.vlm for h in hits))
        self.assertEqual(search.call_args.args[2], 2)  # top_k_pages option reaches the search

    def test_mixed_instance_fuses_text_and_pages_and_keeps_the_vlm(self, embed_queries, search):
        self.configure_colpali()
        self.configure('text', 'basic_parsing', {'strategy': 'fixed', 'params': {}})
        page = self.page('scan.pdf', 4)
        text_doc = Document.objects.create(instance=self.instance, file_type='text', original_name='n.txt', object_key='k/n',
                                           size=1, status='ready', chunk_count=1)
        text_chunk = Chunk.objects.create(document=text_doc, index=0, text='plain text', collection='c')
        embed_queries.return_value = [[[0.1] * 128] * 3]
        search.return_value = [(page.pk, 15.0)]
        with mock.patch('documents.retrieval.model_services.embed_texts', return_value=[[1.0]]), \
                mock.patch('documents.retrieval.vectorstore.search',
                           return_value=[{'chunk_id': text_chunk.pk, 'document_id': text_doc.pk, 'score': 0.8}]):
            hits = retrieval.retrieve(self.instance, 'q')
        self.assertEqual({h.chunk.pk for h in hits}, {page.pk, text_chunk.pk})
        visual = next(h for h in hits if h.visual)
        self.assertEqual(visual.vlm, self.vlm)  # survives the rank fusion

    def test_skipped_without_ready_documents(self, embed_queries, search):
        self.configure_colpali()
        self.assertEqual(retrieval.retrieve(self.instance, 'q'), [])
        embed_queries.assert_not_called()


class ColpaliAnswerTests(ColpaliFixture):
    def hit(self, number, text='', vlm=True):
        document = Document.objects.create(instance=self.instance, file_type='pdf', original_name='scan.pdf',
                                           object_key=f'k{number}', size=1, status='ready', chunk_count=1)
        chunk = Chunk.objects.create(document=document, index=0, text=text, collection='c',
                                     metadata={'page': number, 'image_key': f'img/{number}.jpg'})
        return retrieval.Hit(chunk, 14.5, 'pdf', vlm=self.vlm if vlm else None)

    @mock.patch('chat.services.storage.get_bytes', return_value=b'\xff\xd8jpegbytes')
    @mock.patch('chat.services.model_services.chat_completion', return_value='Two streams.')
    def test_pages_go_to_the_vlm_as_images(self, completion, get_bytes):
        with mock.patch('chat.services.retrieval.retrieve', return_value=[self.hit(2), self.hit(5)]):
            result = chat_services.answer(self.instance, 'How many streams?')
        endpoint, messages = completion.call_args.args[:2]
        self.assertEqual(endpoint, self.vlm)  # not the Instance's text LLM
        content = messages[-1]['content']
        images = [p for p in content if p['type'] == 'image_url']
        self.assertEqual(len(images), 2)
        self.assertTrue(images[0]['image_url']['url'].startswith('data:image/jpeg;base64,'))
        self.assertEqual(content[-1], {'type': 'text', 'text': 'Question: How many streams?'})
        self.assertEqual(result['answer'], 'Two streams.')
        page_two = Chunk.objects.get(metadata__page=2)
        passage = result['sources'][0]['passages'][0]
        self.assertEqual(passage['image'], f'/api/v1/chunks/{page_two.pk}/image/')
        self.assertEqual((passage['snippet'], passage['ref']), ('Page image', 'page 2'))

    @override_settings(RAG_MAX_VISUAL_PAGES=1)
    @mock.patch('chat.services.storage.get_bytes', return_value=b'jpg')
    @mock.patch('chat.services.model_services.chat_completion', return_value='ok')
    def test_page_image_count_is_capped(self, completion, get_bytes):
        with mock.patch('chat.services.retrieval.retrieve', return_value=[self.hit(1), self.hit(2), self.hit(3)]):
            chat_services.answer(self.instance, 'q')
        images = [p for p in completion.call_args.args[1][-1]['content'] if p['type'] == 'image_url']
        self.assertEqual(len(images), 1)

    @mock.patch('chat.services.model_services.chat_completion')
    def test_page_without_a_vlm_is_an_error_not_a_crash(self, completion):
        with mock.patch('chat.services.retrieval.retrieve', return_value=[self.hit(1, vlm=False)]):
            with self.assertRaisesMessage(ModelCallError, 'no vision-language model'):
                chat_services.answer(self.instance, 'q')
        completion.assert_not_called()

    @mock.patch('chat.services.storage.get_bytes', side_effect=OSError('minio down'))
    def test_unreadable_page_picture_is_reported(self, get_bytes):
        with mock.patch('chat.services.retrieval.retrieve', return_value=[self.hit(1)]):
            with self.assertRaisesMessage(ModelCallError, 'Could not load page 1'):
                chat_services.answer(self.instance, 'q')

    @mock.patch('chat.services.storage.get_bytes', return_value=b'jpg')
    @mock.patch('chat.services.model_services.chat_completion', return_value='ok')
    def test_page_text_layer_is_included_as_context(self, completion, get_bytes):
        with mock.patch('chat.services.retrieval.retrieve', return_value=[self.hit(1, text='Spatial streams: 2')]):
            chat_services.answer(self.instance, 'q')
        first_text = completion.call_args.args[1][-1]['content'][0]['text']
        self.assertIn('Spatial streams: 2', first_text)


class ChunkImageAccessTests(ColpaliFixture):
    def setUp(self):
        super().setUp()
        document = Document.objects.create(instance=self.instance, file_type='pdf', original_name='scan.pdf', object_key='k',
                                           size=1, status='ready', chunk_count=1)
        self.chunk = Chunk.objects.create(document=document, index=0, text='', collection='c',
                                          metadata={'page': 1, 'image_key': 'instances/1/pages/1/0001.jpg'})
        self.plain = Chunk.objects.create(document=document, index=1, text='no picture', collection='c')
        self.granted = User.objects.create(username='granted')
        sync_profile(self.granted, ['end_user'], 'granted')
        self.stranger = User.objects.create(username='stranger')
        sync_profile(self.stranger, ['end_user'], 'stranger')
        self.admin = User.objects.create(username='admin')
        sync_profile(self.admin, ['admin'], 'admin')
        InstanceAccess.objects.create(instance=self.instance, user=self.granted, granted_by=self.owner)
        self.url = f'/api/v1/chunks/{self.chunk.pk}/image/'

    def get(self, user, url=None):
        client = APIClient()
        if user:
            client.force_authenticate(User.objects.get(pk=user.pk))
        return client.get(url or self.url)

    @mock.patch('documents.views.storage.get_bytes', return_value=b'\xff\xd8picture')
    def test_who_can_see_a_page_picture(self, get_bytes):
        for allowed in (self.owner, self.granted, self.admin):
            response = self.get(allowed)
            self.assertEqual((response.status_code, response['Content-Type']), (200, 'image/jpeg'), allowed.username)
            self.assertEqual(response.content, b'\xff\xd8picture')
        self.assertEqual(self.get(self.stranger).status_code, 404)
        self.assertEqual(self.get(None).status_code, 401)

    @mock.patch('documents.views.storage.get_bytes', return_value=b'x')
    def test_chunks_without_a_picture_and_missing_files_are_404(self, get_bytes):
        self.assertEqual(self.get(self.owner, f'/api/v1/chunks/{self.plain.pk}/image/').status_code, 404)
        get_bytes.side_effect = OSError('gone')
        self.assertEqual(self.get(self.owner).status_code, 404)


@mock.patch('documents.storage.put_file')
class ColpaliUploadGateTests(ColpaliFixture):
    def upload(self, name, content=b'data'):
        from django.core.files.uploadedfile import SimpleUploadedFile
        client = APIClient()
        client.force_authenticate(User.objects.get(pk=self.owner.pk))
        return client.post(f'/api/v1/instances/{self.instance.pk}/documents/',
                           {'files': [SimpleUploadedFile(name, content)]}, format='multipart')

    @mock.patch('documents.tasks.process_job.delay')
    def test_pdfs_and_common_images_are_accepted(self, delay, put):
        delay.return_value = mock.Mock(id='t')
        self.configure_colpali('pdf')
        self.configure_colpali('image')
        for name in ('scan.pdf', 'photo.PNG', 'photo.jpg', 'photo.jpeg', 'photo.webp'):
            self.assertEqual(self.upload(name).status_code, 201, name)

    def test_other_formats_are_refused_with_a_reason(self, put):
        self.configure_colpali('pdf')
        self.configure_colpali('image')
        for name in ('photo.bmp', 'photo.tiff'):
            self.assertIn('ColPali reads PDFs and PNG, JPEG or WebP', self.upload(name).data['errors'][0], name)
        self.assertEqual(parsers.unreadable_reason('pdf', 'x.docx', 'colpali') is not None, True)
        put.assert_not_called()

    def test_colpali_is_implemented_for_pdf_and_image_only(self, put):
        from catalog import registry
        approach = registry.APPROACHES['colpali']
        self.assertTrue(approach.implemented)
        self.assertEqual(approach.file_types, ('pdf', 'image'))


@mock.patch('documents.pipeline.runner.vectorstore')
@mock.patch('documents.pipeline.runner.model_services.embed_texts')
@mock.patch('documents.pipeline.runner.model_services.chat_completion')
@mock.patch('documents.pipeline.runner.storage')
class VlmCaptionTests(ColpaliFixture):
    def configure_caption(self, vlm=True, **options):
        config = InstanceFileTypeConfig.objects.create(
            instance=self.instance, file_type='image', approach_id='vlm_caption', options=options,
            retrieval={'strategy': 'similarity', 'params': {'top_k': 3}})
        ConfigModelBinding.objects.create(config=config, role='embedding', model_endpoint=self.embedding)
        if vlm:
            ConfigModelBinding.objects.create(config=config, role='vlm', model_endpoint=self.vlm)
        return config

    def run_job(self, document):
        runner.vectorstore.collection_name.return_value = 'inst_1_image'
        job = IngestionJob.objects.create(document=document)
        runner.run(job.pk)
        job.refresh_from_db()
        document.refresh_from_db()
        return job

    def test_image_is_described_embedded_and_indexed(self, run_storage, caption, embed, store):
        self.configure_caption(prompt='List the animals.')
        run_storage.get_bytes.return_value = png_bytes()
        caption.return_value = 'Three penguins stand on ice.'
        embed.return_value = [[0.1, 0.2, 0.3]]
        document = self.document('penguins.png', 'image')
        job = self.run_job(document)

        self.assertEqual((job.status, document.status, document.chunk_count), ('succeeded', 'ready', 1))
        chunk = document.chunks.get()
        self.assertEqual(chunk.text, 'Three penguins stand on ice.')
        self.assertTrue(chunk.metadata['image_key'].endswith('0001.jpg'))
        parts = caption.call_args.args[1][0]['content']
        self.assertEqual(parts[0]['text'], 'List the animals.')
        self.assertTrue(parts[1]['image_url']['url'].startswith('data:image/jpeg;base64,'))
        self.assertEqual(embed.call_args.args[1], ['Three penguins stand on ice.'])
        store.ensure_collection.assert_called_once_with('inst_1_image', 3)
        self.assertEqual(store.insert.call_args.args[1][0]['chunk_id'], chunk.pk)
        run_storage.put_bytes.assert_called_once()

    def test_empty_description_fails_and_cleans_up(self, run_storage, caption, embed, store):
        self.configure_caption()
        run_storage.get_bytes.return_value = png_bytes()
        caption.return_value = ''
        document = self.document('blank.png', 'image')
        job = self.run_job(document)
        self.assertEqual((job.status, document.chunks.count()), ('failed', 0))
        self.assertIn('empty description', job.error)
        run_storage.remove_prefix.assert_called()

    def test_missing_vlm_is_reported_before_any_work(self, run_storage, caption, embed, store):
        self.configure_caption(vlm=False)
        job = self.run_job(self.document('p.png', 'image'))
        self.assertIn('vision-language model', job.error)
        run_storage.get_bytes.assert_not_called()

    def test_only_images_are_accepted(self, *_):
        self.assertIsNone(parsers.unreadable_reason('image', 'a.JPG', 'vlm_caption'))
        self.assertIn('PNG, JPEG or WebP', parsers.unreadable_reason('image', 'a.gif', 'vlm_caption'))


@mock.patch('documents.retrieval.vectorstore.search')
@mock.patch('documents.retrieval.model_services.embed_texts', return_value=[[0.1, 0.2]])
class VlmCaptionRetrievalTests(ColpaliFixture):
    def test_hits_carry_the_vlm_and_a_picture(self, embed, search):
        config = InstanceFileTypeConfig.objects.create(
            instance=self.instance, file_type='image', approach_id='vlm_caption', options={},
            retrieval={'strategy': 'similarity', 'params': {'top_k': 3, 'score_threshold': 0.4}})
        ConfigModelBinding.objects.create(config=config, role='embedding', model_endpoint=self.embedding)
        ConfigModelBinding.objects.create(config=config, role='vlm', model_endpoint=self.vlm)
        document = self.document('penguins.png', 'image')
        document.status = 'ready'
        document.save()
        chunk = Chunk.objects.create(document=document, index=0, text='Three penguins.', collection='c',
                                     metadata={'image_key': 'instances/1/pages/1/0001.jpg', 'caption': True})
        search.return_value = [{'chunk_id': chunk.pk, 'score': 0.8}, {'chunk_id': 999, 'score': 0.1}]
        hits = retrieval.retrieve(self.instance, 'how many penguins?')
        self.assertEqual(len(hits), 1)
        self.assertTrue(hits[0].visual)
        self.assertEqual(hits[0].vlm, self.vlm)
        source = chat_services.build_sources(hits)[0]
        self.assertEqual((source['document'], source['passages'][0]['ref']), ('penguins.png', 'image'))
        self.assertEqual(source['passages'][0]['image'], f'/api/v1/chunks/{chunk.pk}/image/')
        self.assertEqual(source['passages'][0]['snippet'], 'Three penguins.')
