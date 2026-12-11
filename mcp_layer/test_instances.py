import json
from unittest import mock

from django.contrib.auth import get_user_model
from rest_framework.test import APIClient, APITestCase

from accounts.roles import sync_profile
from instances.models import Instance
from registry.models import ModelEndpoint

User = get_user_model()


def make_user(name, role):
    user = User.objects.create(username=name)
    sync_profile(user, [role])
    return User.objects.get(pk=user.pk)


class InstanceManagementThroughMcp(APITestCase):
    def setUp(self):
        self.admin = make_user('admin', 'admin')
        self.dev = make_user('dev', 'developer')
        self.other_dev = make_user('dev2', 'developer')
        self.end_user = make_user('enduser', 'end_user')
        self.llm = ModelEndpoint.objects.create(name='llm', model_type='llm', endpoint_url='http://x/v1')
        self.embedding = ModelEndpoint.objects.create(name='emb', model_type='embedding', endpoint_url='http://x/v1')

    def call(self, user, name, arguments=None):
        client = APIClient()
        client.force_authenticate(user)
        message = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': name, 'arguments': arguments or {}}}
        result = client.post('/mcp/', data=json.dumps(message), content_type='application/json').data['result']
        return result['isError'], json.loads(result['content'][0]['text'])

    def text_config(self, **over):
        return {'file_type': 'text', 'approach_id': 'basic_parsing', 'chunking': {'strategy': 'fixed', 'params': {}},
                'retrieval': {'strategy': 'similarity', 'params': {'top_k': 3}}, 'models': {'embedding': self.embedding.pk}, **over}

    def test_the_approach_reference_lists_what_can_be_configured(self):
        is_error, data = self.call(self.dev, 'get_approach', {'approach_id': 'basic_parsing', 'file_type': 'text'})
        self.assertFalse(is_error, data)
        approach = data['data']
        self.assertEqual(approach['id'], 'basic_parsing')
        self.assertIn('fixed', [c['id'] for c in approach['chunkers']])
        embedding = next(r for r in approach['model_roles'] if r['role'] == 'embedding')
        self.assertIn(self.embedding.pk, [c['id'] for c in embedding['candidates']])

    def test_a_configuration_can_be_checked_before_saving(self):
        is_error, data = self.call(self.dev, 'validate_file_type_config', self.text_config())
        self.assertFalse(is_error, data)
        self.assertTrue(data['data']['valid'])
        self.assertEqual(data['data']['config']['chunking']['params']['chunk_size'], 1000)  # defaults filled in
        is_error, data = self.call(self.dev, 'validate_file_type_config', self.text_config(approach_id='nope'))
        self.assertTrue(is_error)
        self.assertIn('approach_id', data['data']['errors'])

    def test_create_update_and_delete_an_instance(self):
        is_error, data = self.call(self.dev, 'create_instance', {
            'name': 'Via MCP', 'description': 'made by an agent', 'llm': self.llm.pk, 'file_types': [self.text_config()]})
        self.assertFalse(is_error, data)
        self.assertEqual(data['status'], 201)
        created = data['data']
        self.assertEqual((created['name'], created['owner']['username']), ('Via MCP', 'dev'))
        self.assertEqual(created['file_types'][0]['approach_id'], 'basic_parsing')
        instance_id = created['id']

        is_error, data = self.call(self.dev, 'update_instance', {'instance_id': instance_id, 'description': 'changed',
                                                                 'file_types': [self.text_config(retrieval={'strategy': 'similarity', 'params': {'top_k': 7}})]})
        self.assertFalse(is_error, data)
        self.assertEqual(data['data']['description'], 'changed')
        self.assertEqual(data['data']['file_types'][0]['retrieval']['params']['top_k'], 7)

        self.assertTrue(self.call(self.other_dev, 'update_instance', {'instance_id': instance_id, 'description': 'x'})[0])
        self.assertTrue(self.call(self.other_dev, 'delete_instance', {'instance_id': instance_id})[0])
        is_error, data = self.call(self.dev, 'delete_instance', {'instance_id': instance_id})
        self.assertEqual((is_error, data['status']), (False, 204))
        self.assertFalse(Instance.objects.filter(pk=instance_id).exists())

    def test_nothing_is_saved_when_the_request_is_invalid(self):
        is_error, data = self.call(self.dev, 'create_instance', {
            'name': 'Broken', 'llm': self.llm.pk, 'file_types': [self.text_config(models={})]})
        self.assertTrue(is_error)
        self.assertEqual(data['status'], 400)
        self.assertTrue(any('models' in key for key in data['data']), data['data'])
        self.assertFalse(Instance.objects.filter(name='Broken').exists())
        no_llm = self.call(self.dev, 'create_instance', {'name': 'No LLM', 'llm': 9999, 'file_types': [self.text_config()]})
        self.assertIn('llm', no_llm[1]['data'])

    def test_end_users_cannot_manage_instances(self):
        for tool, arguments in (('create_instance', {'name': 'x', 'llm': self.llm.pk}), ('get_approach', {'approach_id': 'basic_parsing'}),
                                ('list_users', {}), ('delete_instance', {'instance_id': 1})):
            is_error, data = self.call(self.end_user, tool, arguments)
            self.assertTrue(is_error, tool)
            self.assertEqual(data['status'], 403, tool)

    def test_granting_and_revoking_chat_access(self):
        instance = Instance.objects.create(name='Shared', owner=self.dev, llm=self.llm)
        is_error, data = self.call(self.dev, 'list_users', {'role': 'end_user'})
        self.assertFalse(is_error, data)
        users = data['data']
        self.assertEqual([u['id'] for u in users['results']] if isinstance(users, dict) else [u['id'] for u in users], [self.end_user.pk])

        is_error, data = self.call(self.dev, 'grant_instance_access', {'instance_id': instance.pk, 'user': self.end_user.pk})
        self.assertEqual((is_error, data['status']), (False, 201))
        self.assertEqual(len(self.call(self.dev, 'list_instance_access', {'instance_id': instance.pk})[1]['data']), 1)
        self.assertEqual(self.call(self.end_user, 'list_instances')[1]['data'][0]['name'], 'Shared')  # now visible to them

        self.assertTrue(self.call(self.other_dev, 'grant_instance_access', {'instance_id': instance.pk, 'user': self.end_user.pk})[0])
        is_error, data = self.call(self.dev, 'revoke_instance_access', {'instance_id': instance.pk, 'user_id': self.end_user.pk})
        self.assertEqual((is_error, data['status']), (False, 204))
        self.assertEqual(self.call(self.end_user, 'list_instances')[1]['data'], [])

    @mock.patch('instances.views.trino_client.test_connection', return_value={'ok': True, 'detail': 'Connected'})
    def test_database_credentials_can_be_tested(self, test):
        is_error, data = self.call(self.dev, 'test_database_connection', {
            'host': 'trino', 'port': 8080, 'catalog': 'hive', 'schema': 'sales', 'username': 'svc'})
        self.assertFalse(is_error, data)
        self.assertTrue(data['data']['ok'])
        self.assertEqual(test.call_args.args[:5], ('trino', 8080, 'svc', 'hive', 'sales'))
