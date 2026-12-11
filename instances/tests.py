from unittest import mock

from django.contrib.auth import get_user_model
from django.db import connection
from rest_framework.test import APIClient, APITestCase

from accounts.roles import sync_profile
from registry.models import ModelEndpoint

from .models import ConfigModelBinding, Instance, InstanceAccess, InstanceDatabaseConfig

User = get_user_model()


def make_user(name, role):
    user = User.objects.create(username=name, email=f'{name}@example.com')
    sync_profile(user, [role] if role else [], name)  # name = Keycloak preferred_username
    return User.objects.get(pk=user.pk)


def api(user):
    client = APIClient()
    client.force_authenticate(user)
    return client


def add_model(model_type, name=None):
    return ModelEndpoint.objects.create(
        name=name or f'{model_type}-model', model_type=model_type, model_id=model_type, endpoint_url='http://x/v1')


class InstanceTestCase(APITestCase):
    def setUp(self):
        self.admin = make_user('admin', 'admin')
        self.dev = make_user('dev', 'developer')
        self.dev2 = make_user('dev2', 'developer')
        self.end_user = make_user('enduser', 'end_user')
        self.llm = add_model('llm')
        self.embedding = add_model('embedding')
        self.reranker = add_model('reranker')
        self.colpali = add_model('colpali')
        self.vlm = add_model('vlm')

    def pdf_config(self, **override):
        config = {
            'file_type': 'pdf', 'approach_id': 'advanced_docling', 'options': {},
            'chunking': {'strategy': 'semantic', 'params': {}},
            'retrieval': {'strategy': 'similarity', 'params': {'top_k': 4}},
            'models': {'embedding': self.embedding.pk, 'reranker': self.reranker.pk},
        }
        config.update(override)
        return config

    def image_config(self):
        return {'file_type': 'image', 'approach_id': 'colpali',
                'models': {'colpali': self.colpali.pk, 'vlm': self.vlm.pk}}

    def payload(self, **override):
        data = {'name': 'Company Documents', 'description': 'demo', 'llm': self.llm.pk,
                'file_types': [self.pdf_config(), self.image_config()]}
        data.update(override)
        return data

    def create(self, user=None, **override):
        return api(user or self.dev).post('/api/v1/instances/', self.payload(**override), format='json')


class InstanceCrudTests(InstanceTestCase):
    def test_create_with_different_approaches_per_file_type(self):
        response = self.create()
        self.assertEqual(response.status_code, 201, response.data)
        data = response.data
        self.assertEqual(data['owner']['username'], 'dev')
        by_type = {c['file_type']: c for c in data['file_types']}
        self.assertEqual(by_type['pdf']['approach_id'], 'advanced_docling')
        self.assertEqual(by_type['pdf']['chunking']['strategy'], 'semantic')
        self.assertEqual(by_type['pdf']['options'], {'ocr': True, 'table_structure': True})  # defaults filled
        self.assertEqual(by_type['pdf']['reranking'], {'params': {'top_n': 5}})
        self.assertEqual(by_type['image']['approach_id'], 'colpali')
        self.assertIsNone(by_type['image']['chunking'])
        self.assertEqual(by_type['image']['models']['colpali']['id'], self.colpali.pk)
        self.assertIsNone(data['database'])
        self.assertEqual(ConfigModelBinding.objects.count(), 4)

    def test_validation_errors_use_file_type_paths(self):
        bad = self.pdf_config(chunking={'strategy': 'row_based'}, models={})
        response = self.create(file_types=[bad])
        self.assertEqual(response.status_code, 400)
        self.assertIn('file_types.pdf.chunking.strategy', response.data)
        self.assertIn('file_types.pdf.models.embedding', response.data)
        self.assertFalse(Instance.objects.exists())

    def test_invalid_llm_and_duplicate_name_and_duplicate_type(self):
        self.assertIn('llm', self.create(llm=self.embedding.pk).data)
        self.assertEqual(self.create().status_code, 201)
        self.assertIn('name', self.create(name='company documents').data)
        dup = self.create(name='Other', file_types=[self.pdf_config(), self.pdf_config()])
        self.assertIn('file_types.pdf', dup.data)

    def test_needs_a_file_type_or_database(self):
        self.assertIn('file_types', self.create(file_types=[]).data)
        db = {'host': 'trino', 'port': 8080, 'catalog': 'hive', 'schema': 'default', 'username': 'u'}
        self.assertEqual(self.create(file_types=[], database=db).status_code, 201)

    def test_end_user_cannot_use_instance_api(self):
        self.assertEqual(self.create(user=self.end_user).status_code, 403)
        self.assertEqual(api(self.end_user).get('/api/v1/instances/').status_code, 403)
        self.assertEqual(APIClient().get('/api/v1/instances/').status_code, 401)

    def test_developer_sees_only_own_admin_sees_all(self):
        mine = self.create().data['id']
        theirs = self.create(user=self.dev2, name='Theirs').data['id']
        self.assertEqual([i['id'] for i in api(self.dev).get('/api/v1/instances/').data], [mine])
        self.assertEqual({i['id'] for i in api(self.admin).get('/api/v1/instances/').data}, {mine, theirs})
        self.assertEqual(api(self.dev).get(f'/api/v1/instances/{theirs}/').status_code, 404)
        self.assertEqual(api(self.dev).delete(f'/api/v1/instances/{theirs}/').status_code, 404)
        self.assertEqual(api(self.dev).put(f'/api/v1/instances/{theirs}/', self.payload(name='x'), format='json').status_code, 404)
        self.assertEqual(api(self.admin).get(f'/api/v1/instances/{mine}/').status_code, 200)

    def test_put_replaces_file_types_and_patch_keeps_them(self):
        pk = self.create().data['id']
        client = api(self.dev)
        patched = client.patch(f'/api/v1/instances/{pk}/', {'description': 'changed'}, format='json')
        self.assertEqual(patched.status_code, 200, patched.data)
        self.assertEqual((patched.data['description'], len(patched.data['file_types'])), ('changed', 2))
        replaced = client.put(f'/api/v1/instances/{pk}/', self.payload(file_types=[self.pdf_config()]), format='json')
        self.assertEqual([c['file_type'] for c in replaced.data['file_types']], ['pdf'])
        self.assertEqual(ConfigModelBinding.objects.count(), 2)  # old bindings gone

    def test_rename_to_own_name_is_allowed(self):
        pk = self.create().data['id']
        response = api(self.dev).put(f'/api/v1/instances/{pk}/', self.payload(), format='json')
        self.assertEqual(response.status_code, 200, response.data)

    def test_delete(self):
        pk = self.create().data['id']
        self.assertEqual(api(self.dev).delete(f'/api/v1/instances/{pk}/').status_code, 204)
        self.assertFalse(Instance.objects.exists())


class DatabaseConfigTests(InstanceTestCase):
    DB = {'host': 'trino.local', 'port': 8443, 'catalog': 'hive', 'schema': 'sales', 'username': 'analyst',
          'password': 'p@ss', 'use_https': True}

    def test_password_encrypted_never_returned_and_kept_on_blank(self):
        response = self.create(database=self.DB)
        self.assertEqual(response.status_code, 201, response.data)
        self.assertNotIn('password', response.data['database'])
        self.assertTrue(response.data['database']['has_password'])
        pk = response.data['id']
        with connection.cursor() as cursor:
            cursor.execute('SELECT password FROM instances_instancedatabaseconfig WHERE instance_id = %s', [pk])
            self.assertNotIn('p@ss', cursor.fetchone()[0])
        self.assertEqual(InstanceDatabaseConfig.objects.get(instance_id=pk).password, 'p@ss')

        edited = {**self.DB, 'host': 'new-host'}
        del edited['password']
        api(self.dev).put(f'/api/v1/instances/{pk}/', self.payload(database=edited), format='json')
        stored = InstanceDatabaseConfig.objects.get(instance_id=pk)
        self.assertEqual((stored.host, stored.password), ('new-host', 'p@ss'))
        api(self.dev).put(f'/api/v1/instances/{pk}/', self.payload(database={**edited, 'password': 'new'}), format='json')
        self.assertEqual(InstanceDatabaseConfig.objects.get(instance_id=pk).password, 'new')

    def test_unchecking_database_removes_config(self):
        pk = self.create(database=self.DB).data['id']
        response = api(self.dev).put(f'/api/v1/instances/{pk}/', self.payload(database=None), format='json')
        self.assertIsNone(response.data['database'])
        self.assertFalse(InstanceDatabaseConfig.objects.exists())

    def test_database_field_errors(self):
        response = self.create(database={**self.DB, 'host': '', 'port': 70000})
        self.assertEqual(response.status_code, 400)
        self.assertEqual({'database'}, set(response.data))
        self.assertEqual({'host', 'port'}, set(response.data['database']))

    @mock.patch('instances.trino_client.trino.dbapi.connect')
    def test_test_db_endpoint(self, connect):
        body = {k: v for k, v in self.DB.items() if k != 'password'}
        ok = api(self.dev).post('/api/v1/instances/test-db/', {**body, 'password': 'p'}, format='json')
        self.assertEqual((ok.status_code, ok.data['ok']), (200, True))
        kwargs = connect.call_args.kwargs
        self.assertEqual((kwargs['host'], kwargs['port'], kwargs['http_scheme']), ('trino.local', 8443, 'https'))
        self.assertIsNotNone(kwargs['auth'])

        connect.side_effect = ConnectionError('refused')
        failed = api(self.dev).post('/api/v1/instances/test-db/', body, format='json')
        self.assertFalse(failed.data['ok'])
        self.assertIn('refused', failed.data['detail'])

    @mock.patch('instances.trino_client.trino.dbapi.connect')
    def test_test_db_reuses_stored_password_only_for_manageable_instance(self, connect):
        pk = self.create(database=self.DB).data['id']
        body = {k: v for k, v in self.DB.items() if k != 'password'}
        api(self.dev).post('/api/v1/instances/test-db/', {**body, 'instance': pk}, format='json')
        self.assertIsNotNone(connect.call_args.kwargs['auth'])
        other = api(self.dev2).post('/api/v1/instances/test-db/', {**body, 'instance': pk}, format='json')
        self.assertEqual(other.status_code, 404)

    def test_end_user_cannot_test_db(self):
        response = api(self.end_user).post('/api/v1/instances/test-db/', {}, format='json')
        self.assertEqual(response.status_code, 403)


class AccessGrantTests(InstanceTestCase):
    def setUp(self):
        super().setUp()
        self.pk = self.create().data['id']

    def url(self, suffix=''):
        return f'/api/v1/instances/{self.pk}/access/{suffix}'

    def test_owner_grants_and_revokes(self):
        client = api(self.dev)
        self.assertEqual(client.post(self.url(), {'user': self.end_user.pk}, format='json').status_code, 201)
        self.assertEqual(client.post(self.url(), {'user': self.end_user.pk}, format='json').status_code, 201)  # idempotent
        self.assertEqual(InstanceAccess.objects.count(), 1)
        self.assertEqual([g['username'] for g in client.get(self.url()).data], ['enduser'])
        self.assertEqual(client.delete(self.url(f'{self.end_user.pk}/')).status_code, 204)
        self.assertEqual(client.delete(self.url(f'{self.end_user.pk}/')).status_code, 404)

    def test_cannot_grant_owner_admin_or_unknown(self):
        client = api(self.dev)
        for user_id in (self.dev.pk, self.admin.pk, 99999):
            self.assertEqual(client.post(self.url(), {'user': user_id}, format='json').status_code, 400, user_id)

    def test_other_developer_cannot_manage_access(self):
        client = api(self.dev2)
        self.assertEqual(client.post(self.url(), {'user': self.end_user.pk}, format='json').status_code, 404)
        self.assertEqual(client.get(self.url()).status_code, 404)

    def test_user_directory(self):
        users = api(self.dev).get('/api/v1/auth/users/?role=end_user').data
        self.assertEqual([u['username'] for u in users], ['enduser'])
        self.assertEqual(api(self.end_user).get('/api/v1/auth/users/').status_code, 403)
        make_user('norole', '')
        names = [u['username'] for u in api(self.dev).get('/api/v1/auth/users/').data]
        self.assertNotIn('norole', names)


class ModelProtectionTests(InstanceTestCase):
    def test_model_in_use_cannot_be_deleted(self):
        self.create()
        admin = api(self.admin)
        for endpoint in (self.llm, self.embedding):
            response = admin.delete(f'/api/v1/models/{endpoint.pk}/')
            self.assertEqual(response.status_code, 409, endpoint)
            self.assertIn('Company Documents', response.data['detail'])
        unused = add_model('stt')
        self.assertEqual(admin.delete(f'/api/v1/models/{unused.pk}/').status_code, 204)


class InstanceUiTests(InstanceTestCase):
    def test_pages_by_role(self):
        pk = self.create().data['id']
        self.client.force_login(self.dev)
        for url in ('/instances/', '/instances/new/', f'/instances/{pk}/', f'/instances/{pk}/edit/'):
            self.assertEqual(self.client.get(url).status_code, 200, url)
        self.client.force_login(self.dev2)
        self.assertEqual(self.client.get(f'/instances/{pk}/').status_code, 404)
        self.client.force_login(self.end_user)
        for url in ('/instances/', '/instances/new/', f'/instances/{pk}/'):
            self.assertEqual(self.client.get(url).status_code, 403, url)
        self.client.logout()
        self.assertEqual(self.client.get('/instances/').status_code, 302)

    def test_wizard_embeds_catalog_and_initial_data_without_password(self):
        pk = self.create(database=DatabaseConfigTests.DB).data['id']
        self.client.force_login(self.dev)
        html = self.client.get(f'/instances/{pk}/edit/').content.decode()
        self.assertIn('catalog-data', html)
        self.assertIn('advanced_docling', html)
        self.assertIn('Database Configuration', html)
        self.assertNotIn('p@ss', html)
        self.assertIn('Create Instance', self.client.get('/instances/new/').content.decode())

    def test_list_shows_create_button_and_scopes_by_owner(self):
        self.create()
        self.create(user=self.dev2, name='Other dev')
        self.client.force_login(self.dev)
        html = self.client.get('/instances/').content.decode()
        self.assertIn('Create Instance', html)
        self.assertIn('Company Documents', html)
        self.assertNotIn('Other dev', html)

    def test_access_ui_and_delete(self):
        pk = self.create().data['id']
        self.client.force_login(self.dev)
        self.client.post(f'/instances/{pk}/access/add/', {'user': self.end_user.pk})
        self.assertTrue(InstanceAccess.objects.filter(instance_id=pk, user=self.end_user).exists())
        self.client.post(f'/instances/{pk}/access/{self.end_user.pk}/remove/')
        self.assertFalse(InstanceAccess.objects.exists())
        self.client.post(f'/instances/{pk}/delete/')
        self.assertFalse(Instance.objects.exists())
