from django.contrib.auth import get_user_model
from django.test import SimpleTestCase
from rest_framework.test import APIClient, APITestCase

from accounts.roles import sync_profile
from registry.models import ModelEndpoint

from . import registry
from .models import CatalogToggle
from .services import CatalogState
from .specs import ApproachSpec, ModelRole, OptionSpec, normalize_options
from .validation import validate_config

User = get_user_model()


def client_for(role):
    user = User.objects.create(username=f'{role}-user')
    sync_profile(user, [role])
    client = APIClient()
    client.force_authenticate(User.objects.get(pk=user.pk))
    return client


def add_model(model_type, name=None, **kw):
    return ModelEndpoint.objects.create(
        name=name or f'{model_type}-1', model_type=model_type, model_id=model_type, endpoint_url='http://x/v1', **kw
    )


class OptionSpecTests(SimpleTestCase):
    def test_types_and_bounds(self):
        spec = OptionSpec('n', 'N', 'int', default=5, min=1, max=10)
        self.assertEqual(spec.normalize(7), 7)
        self.assertEqual(spec.normalize(7.0), 7)
        for bad in (0, 11, 2.5, '3', True, None):
            with self.assertRaises(ValueError):
                spec.normalize(bad)

    def test_choice_and_bool_and_required_string(self):
        choice = OptionSpec('c', 'C', 'choice', choices=(('a', 'A'), ('b', 'B')))
        self.assertEqual(choice.normalize(' a '), 'a')
        with self.assertRaises(ValueError):
            choice.normalize('z')
        with self.assertRaises(ValueError):
            OptionSpec('b', 'B', 'bool').normalize('yes')
        with self.assertRaises(ValueError):
            OptionSpec('s', 'S', 'string', required=True).normalize('  ')

    def test_normalize_options_fills_defaults_and_rejects_unknown(self):
        specs = (OptionSpec('a', 'A', 'int', default=3), OptionSpec('b', 'B', 'bool', default=False))
        result, errors = normalize_options(specs, {'a': 9, 'zzz': 1})
        self.assertEqual(result, {'a': 9, 'b': False})
        self.assertEqual(list(errors), ['zzz'])

    def test_file_type_restricted_option(self):
        specs = (OptionSpec('p', 'P', 'int', default=1, file_types=('pdf',)),)
        self.assertEqual(normalize_options(specs, {}, file_type='pdf')[0], {'p': 1})
        self.assertEqual(normalize_options(specs, {}, file_type='image')[0], {})
        self.assertIn('p', normalize_options(specs, {'p': 2}, file_type='image')[1])


class CatalogDefinitionTests(SimpleTestCase):
    def test_every_file_type_has_an_approach(self):
        for file_type in registry.FILE_TYPES:
            self.assertTrue(registry.approaches_for(file_type), file_type)

    def test_required_decisions(self):
        colpali = registry.APPROACHES['colpali']
        self.assertFalse(colpali.uses_chunking or colpali.uses_parsing or colpali.uses_embedding_config)
        self.assertEqual({'pdf', 'image'} <= set(colpali.file_types), True)
        self.assertEqual({a.id for a in registry.approaches_for('image')}, {'colpali', 'clip', 'vlm_caption'})
        self.assertTrue({'basic_parsing', 'advanced_docling', 'advanced_mineru', 'colpali'} <= {
            a.id for a in registry.approaches_for('pdf')})
        self.assertEqual({'video_multimodal', 'video_stt', 'video_stt_diarization'}, {a.id for a in registry.approaches_for('video')})
        self.assertEqual({'audio_stt', 'audio_stt_diarization'}, {a.id for a in registry.approaches_for('audio')})
        for approach_id in ('tabular_basic', 'tabular_structured'):
            self.assertEqual(registry.APPROACHES[approach_id].chunkers, ('row_based', 'fixed', 'semantic'))
        self.assertEqual(set(registry.APPROACHES['basic_parsing'].chunkers),
                         {'fixed', 'overlapping', 'semantic', 'hierarchical'})

    def test_vlm_approach_uses_registered_vlm_and_embedding(self):
        roles = {r.role: r.model_types for r in registry.APPROACHES['vlm_caption'].model_roles}
        self.assertEqual(roles['vlm'], ('vlm',))
        self.assertEqual(roles['embedding'], ('embedding',))


class AvailabilityTests(APITestCase):
    def test_nothing_offered_without_models_except_nothing(self):
        state = CatalogState()
        self.assertEqual(state.available_approaches('pdf'), [])
        self.assertIn('Register an active "embedding" model', ' '.join(
            state.unavailable_reasons(registry.APPROACHES['basic_parsing'])))

    def test_registering_models_unlocks_approaches(self):
        add_model('embedding')
        ids = {a.id for a in CatalogState().available_approaches('pdf')}
        self.assertEqual(ids, {'basic_parsing', 'advanced_docling'})
        add_model('mineru')
        self.assertIn('advanced_mineru', {a.id for a in CatalogState().available_approaches('pdf')})
        add_model('colpali')
        self.assertNotIn('colpali', {a.id for a in CatalogState().available_approaches('pdf')})  # also needs a VLM
        add_model('vlm')
        self.assertIn('colpali', {a.id for a in CatalogState().available_approaches('pdf')})

    def test_inactive_model_does_not_count(self):
        add_model('embedding', is_active=False)
        self.assertEqual(CatalogState().available_approaches('pdf'), [])

    def test_admin_toggles_hide_things(self):
        add_model('embedding')
        add_model('mineru')
        CatalogToggle.objects.create(kind='approach', key='advanced_mineru', enabled=False)
        CatalogToggle.objects.create(kind='chunker', key='hierarchical', enabled=False)
        state = CatalogState()
        self.assertNotIn('advanced_mineru', {a.id for a in state.available_approaches('pdf')})
        self.assertNotIn('hierarchical', [c.id for c in state.chunkers(registry.APPROACHES['basic_parsing'])])
        CatalogToggle.objects.create(kind='file_type', key='pdf', enabled=False)
        self.assertEqual(CatalogState().available_approaches('pdf'), [])

    def test_all_chunkers_disabled_makes_approach_unavailable(self):
        add_model('embedding')
        for chunker in registry.APPROACHES['tabular_basic'].chunkers:
            CatalogToggle.objects.create(kind='chunker', key=chunker, enabled=False)
        self.assertEqual(CatalogState().available_approaches('spreadsheet'), [])


class CatalogApiTests(APITestCase):
    def setUp(self):
        self.admin = client_for('admin')
        self.dev = client_for('developer')
        self.end_user = client_for('end_user')
        self.embedding = add_model('embedding', 'Qwen Embedding')
        self.reranker = add_model('reranker', 'BGE Reranker')

    def test_access_control(self):
        for url in ('/api/v1/catalog/', '/api/v1/catalog/approaches/', '/api/v1/catalog/file-types/'):
            self.assertEqual(self.dev.get(url).status_code, 200, url)
            self.assertEqual(self.admin.get(url).status_code, 200, url)
            self.assertEqual(self.end_user.get(url).status_code, 403, url)
            self.assertEqual(APIClient().get(url).status_code, 401, url)
        self.assertEqual(self.dev.get('/api/v1/catalog/admin/').status_code, 403)
        self.assertEqual(self.dev.put('/api/v1/catalog/toggles/', {'kind': 'chunker', 'key': 'fixed', 'enabled': False}, format='json').status_code, 403)

    def test_tree_contains_only_available_entries_with_candidates(self):
        tree = self.dev.get('/api/v1/catalog/').data['file_types']
        self.assertEqual({t['id'] for t in tree}, {'pdf', 'docx', 'spreadsheet', 'text', 'other'})
        pdf = next(t for t in tree if t['id'] == 'pdf')
        basic = next(a for a in pdf['approaches'] if a['id'] == 'basic_parsing')
        self.assertEqual([o['key'] for o in basic['options']], ['loader'])  # filtered to PDF loaders
        self.assertEqual([c['id'] for c in basic['chunkers']], ['fixed', 'overlapping', 'semantic', 'hierarchical'])
        embedding = next(r for r in basic['model_roles'] if r['role'] == 'embedding')
        self.assertEqual(embedding['candidates'], [{'id': self.embedding.pk, 'name': 'Qwen Embedding', 'model_id': 'embedding'}])
        self.assertTrue(basic['uses']['reranking'])

    def test_approaches_filter_and_unknown_file_type(self):
        data = self.dev.get('/api/v1/catalog/approaches/?file_type=spreadsheet').data
        self.assertEqual({a['id'] for a in data}, {'tabular_basic', 'tabular_structured'})
        self.assertEqual(self.dev.get('/api/v1/catalog/approaches/?file_type=nope').status_code, 404)

    def test_approach_detail_reports_missing_models(self):
        data = self.dev.get('/api/v1/catalog/approaches/colpali/').data
        self.assertEqual(data['uses'], {'parsing': False, 'chunking': False, 'embedding': False,
                                        'retrieval': False, 'reranking': False})
        self.assertTrue(data['unavailable_reasons'])
        self.assertEqual(self.dev.get('/api/v1/catalog/approaches/nope/').status_code, 404)

    def test_admin_overview_and_toggle_roundtrip(self):
        overview = self.admin.get('/api/v1/catalog/admin/').data
        colpali = next(a for a in overview['approaches'] if a['key'] == 'colpali')
        self.assertTrue(colpali['unavailable_reasons'])
        toggle = {'kind': 'approach', 'key': 'advanced_docling', 'enabled': False}
        self.assertEqual(self.admin.put('/api/v1/catalog/toggles/', toggle, format='json').status_code, 200)
        ids = {a['id'] for a in self.dev.get('/api/v1/catalog/approaches/?file_type=pdf').data}
        self.assertNotIn('advanced_docling', ids)
        self.admin.put('/api/v1/catalog/toggles/', {**toggle, 'enabled': True}, format='json')
        ids = {a['id'] for a in self.dev.get('/api/v1/catalog/approaches/?file_type=pdf').data}
        self.assertIn('advanced_docling', ids)

    def test_toggle_rejects_unknown(self):
        bad = self.admin.put('/api/v1/catalog/toggles/', {'kind': 'chunker', 'key': 'nope', 'enabled': False}, format='json')
        self.assertEqual(bad.status_code, 404)
        bad = self.admin.put('/api/v1/catalog/toggles/', {'kind': 'bogus', 'key': 'x', 'enabled': False}, format='json')
        self.assertEqual(bad.status_code, 400)


class ValidateConfigTests(APITestCase):
    def setUp(self):
        self.embedding = add_model('embedding')
        self.reranker = add_model('reranker')
        self.colpali = add_model('colpali')
        self.vlm = add_model('vlm')
        self.stt = add_model('stt')
        self.diar = add_model('diarization')
        self.clip = add_model('clip')
        self.api = client_for('developer')

    def good_pdf(self, **override):
        config = {
            'file_type': 'pdf', 'approach_id': 'advanced_docling', 'options': {'ocr': False},
            'chunking': {'strategy': 'semantic', 'params': {}},
            'retrieval': {'strategy': 'similarity', 'params': {'top_k': 8}},
            'models': {'embedding': self.embedding.pk, 'reranker': self.reranker.pk},
        }
        config.update(override)
        return config

    def test_valid_config_is_normalised_with_defaults(self):
        config, errors = validate_config(self.good_pdf())
        self.assertEqual(errors, {})
        self.assertEqual(config['options'], {'ocr': False, 'table_structure': True})
        self.assertEqual(config['chunking']['params'], {'breakpoint_percentile': 95, 'min_chunk_size': 200})
        self.assertEqual(config['retrieval']['params'], {'top_k': 8, 'score_threshold': 0.45})
        self.assertEqual(config['reranking'], {'params': {'top_n': 5}})

    def test_colpali_needs_no_parsing_chunking_or_embedding(self):
        config, errors = validate_config({
            'file_type': 'pdf', 'approach_id': 'colpali', 'options': {},
            'models': {'colpali': self.colpali.pk, 'vlm': self.vlm.pk},
        })
        self.assertEqual(errors, {})
        self.assertEqual((config['chunking'], config['retrieval'], config['reranking']), (None, None, None))
        self.assertEqual(config['options'], {'page_dpi': 144, 'top_k_pages': 8, 'min_score': 0.7})

    def test_colpali_rejects_chunking_and_embedding(self):
        _, errors = validate_config({
            'file_type': 'pdf', 'approach_id': 'colpali',
            'chunking': {'strategy': 'fixed'},
            'models': {'colpali': self.colpali.pk, 'vlm': self.vlm.pk, 'embedding': self.embedding.pk},
        })
        self.assertEqual(errors['chunking'], 'This approach does not use chunking.')
        self.assertEqual(errors['models.embedding'], 'Not used by this approach.')

    def test_colpali_page_dpi_not_offered_for_images(self):
        _, errors = validate_config({
            'file_type': 'image', 'approach_id': 'colpali', 'options': {'page_dpi': 150},
            'models': {'colpali': self.colpali.pk, 'vlm': self.vlm.pk},
        })
        self.assertEqual(errors, {'options.page_dpi': 'Unknown option.'})

    def test_errors_are_reported_by_field(self):
        _, errors = validate_config(self.good_pdf(
            options={'ocr': 'yes'},
            chunking={'strategy': 'row_based'},
            retrieval={'strategy': 'similarity', 'params': {'top_k': 0}},
            models={'embedding': 99999},
        ))
        self.assertEqual(set(errors), {'options.ocr', 'chunking.strategy', 'retrieval.params.top_k', 'models.embedding'})

    def test_missing_required_parts(self):
        _, errors = validate_config(self.good_pdf(chunking=None, retrieval=None, models={}))
        self.assertEqual(set(errors), {'chunking', 'retrieval', 'models.embedding'})

    def test_model_of_wrong_type_rejected(self):
        _, errors = validate_config(self.good_pdf(models={'embedding': self.reranker.pk}))
        self.assertIn('models.embedding', errors)

    def test_inactive_model_rejected(self):
        self.embedding.is_active = False
        self.embedding.save()
        config, errors = validate_config(self.good_pdf())
        self.assertIsNone(config)
        self.assertIn('approach_id', errors)  # no active embedding left, approach unavailable

    def test_cross_field_rules(self):
        _, errors = validate_config(self.good_pdf(
            chunking={'strategy': 'overlapping', 'params': {'chunk_size': 500, 'chunk_overlap': 500}}))
        self.assertIn('chunking.params.chunk_overlap', errors)
        _, errors = validate_config(self.good_pdf(
            chunking={'strategy': 'hierarchical', 'params': {'parent_chunk_size': 400, 'child_chunk_size': 800}}))
        self.assertIn('chunking.params.child_chunk_size', errors)

    def test_reranking_params_need_a_reranker(self):
        _, errors = validate_config(self.good_pdf(models={'embedding': self.embedding.pk}, reranking={'params': {'top_n': 3}}))
        self.assertIn('reranking', errors)

    def test_unknown_file_type_and_wrong_approach(self):
        self.assertEqual(validate_config({'file_type': 'zip'})[1], {'file_type': 'Unknown file type.'})
        self.assertIn('approach_id', validate_config({'file_type': 'audio', 'approach_id': 'colpali'})[1])

    def test_video_multimodal_and_diarization_configs(self):
        config, errors = validate_config({
            'file_type': 'video', 'approach_id': 'video_multimodal', 'options': {},
            'chunking': {'strategy': 'time_based', 'params': {}},
            'retrieval': {'strategy': 'similarity', 'params': {}},
            'models': {'stt': self.stt.pk, 'embedding': self.embedding.pk,
                       'multimodal_embedding': self.clip.pk, 'vlm': self.vlm.pk},
        })
        self.assertEqual(errors, {})
        self.assertEqual(config['options']['frame_interval_seconds'], 5.0)
        _, errors = validate_config({
            'file_type': 'audio', 'approach_id': 'audio_stt_diarization',
            'options': {'min_speakers': 4, 'max_speakers': 2},
            'chunking': {'strategy': 'speaker_turn', 'params': {}},
            'retrieval': {'strategy': 'mmr', 'params': {'top_k': 10, 'fetch_k': 5}},
            'models': {'stt': self.stt.pk, 'diarization': self.diar.pk, 'embedding': self.embedding.pk},
        })
        self.assertEqual(set(errors), {'options.max_speakers', 'retrieval.params.fetch_k'})

    def test_validate_endpoint(self):
        ok = self.api.post('/api/v1/catalog/validate/', self.good_pdf(), format='json')
        self.assertEqual((ok.status_code, ok.data['valid']), (200, True))
        bad = self.api.post('/api/v1/catalog/validate/', self.good_pdf(chunking=None), format='json')
        self.assertEqual((bad.status_code, bad.data['valid']), (400, False))
        self.assertIn('chunking', bad.data['errors'])


class ExtensibilityTests(APITestCase):
    def test_new_video_approach_appears_without_other_changes(self):
        add_model('embedding')
        registry.register_approach(ApproachSpec(
            id='video_future', name='Future video approach', category='video', description='x',
            file_types=('video',), model_roles=(ModelRole('embedding', 'Embedding', ('embedding',)),),
            options=(OptionSpec('mode', 'Mode', 'choice', default='a', choices=(('a', 'A'),)),),
            chunkers=('time_based',), retrieval_strategies=('similarity',),
        ))
        self.addCleanup(registry.unregister_approach, 'video_future')
        data = client_for('developer').get('/api/v1/catalog/approaches/?file_type=video').data
        self.assertEqual([a['id'] for a in data], ['video_future'])

    def test_duplicate_or_dangling_registration_rejected(self):
        with self.assertRaises(ValueError):
            registry.register_approach(registry.APPROACHES['colpali'])
        with self.assertRaises(ValueError):
            registry.register_approach(ApproachSpec(id='bad', name='b', description='', category='x',
                                                    file_types=('pdf',), chunkers=('nope',)))


class CatalogUiTests(APITestCase):
    def test_admin_page_and_toggle(self):
        admin = User.objects.create(username='ui-admin')
        sync_profile(admin, ['admin'])
        self.client.force_login(User.objects.get(pk=admin.pk))
        page = self.client.get('/manage/catalog/')
        self.assertEqual(page.status_code, 200)
        self.assertIn('Register an active', page.content.decode())  # nothing offered yet: reasons shown
        response = self.client.post('/manage/catalog/toggle/', {'kind': 'chunker', 'key': 'fixed', 'enabled': '0'})
        self.assertEqual(response.status_code, 302)
        self.assertFalse(CatalogToggle.objects.get(kind='chunker', key='fixed').enabled)
        self.assertEqual(self.client.post('/manage/catalog/toggle/', {'kind': 'chunker', 'key': 'nope', 'enabled': '0'}).status_code, 404)

    def test_developer_denied(self):
        dev = User.objects.create(username='ui-dev')
        sync_profile(dev, ['developer'])
        self.client.force_login(User.objects.get(pk=dev.pk))
        self.assertEqual(self.client.get('/manage/catalog/').status_code, 403)
        self.assertEqual(self.client.post('/manage/catalog/toggle/', {'kind': 'chunker', 'key': 'fixed', 'enabled': '0'}).status_code, 403)


class CatalogAccordionTests(APITestCase):
    def setUp(self):
        admin = User.objects.create(username='acc-admin')
        sync_profile(admin, ['admin'])
        self.client.force_login(User.objects.get(pk=admin.pk))

    def test_four_collapsed_sections_with_counts(self):
        html = self.client.get('/manage/catalog/').content.decode()
        self.assertEqual(html.count('<details class="accordion"'), 4)
        self.assertEqual(html.count(' open>'), 0)  # nothing expanded initially
        for title in ('File types', 'RAG approaches', 'Chunking strategies', 'Retrieval strategies'):
            self.assertIn(title, html)
        self.assertIn(f'{len(registry.FILE_TYPES)} of {len(registry.FILE_TYPES)} enabled', html)

    def test_open_parameter_expands_one_section(self):
        html = self.client.get('/manage/catalog/?open=chunkers').content.decode()
        self.assertEqual(html.count(' open>'), 1)
        self.assertIn('id="chunkers" open>', html)

    def test_toggle_returns_to_the_same_section_and_counts_update(self):
        response = self.client.post('/manage/catalog/toggle/', {'kind': 'chunker', 'key': 'fixed', 'enabled': '0'})
        self.assertEqual(response['Location'], '/manage/catalog/?open=chunkers')
        html = self.client.get(response['Location']).content.decode()
        self.assertIn(f'{len(registry.CHUNKERS) - 1} of {len(registry.CHUNKERS)} enabled', html)
