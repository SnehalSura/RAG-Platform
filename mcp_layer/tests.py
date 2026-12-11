import base64
import json
from unittest import mock

from django.contrib.auth import get_user_model
from rest_framework.test import APIClient, APITestCase

from accounts.roles import sync_profile
from documents import retrieval
from documents.models import Chunk, Document
from instances.models import Instance, InstanceAccess
from registry.models import ModelEndpoint

from . import tools

User = get_user_model()


def make_user(name, role):
    user = User.objects.create(username=name)
    sync_profile(user, [role])
    return User.objects.get(pk=user.pk)


class MCPTests(APITestCase):
    def setUp(self):
        self.admin = make_user('admin', 'admin')
        self.dev = make_user('dev', 'developer')
        self.other_dev = make_user('dev2', 'developer')
        self.end_user = make_user('enduser', 'end_user')
        self.llm = ModelEndpoint.objects.create(name='llm', model_type='llm', endpoint_url='http://x/v1')
        self.instance = Instance.objects.create(name='Docs', owner=self.dev, llm=self.llm)
        self.client_for = {}

    def rpc(self, user, method, params=None, request_id=1, notification=False):
        client = APIClient()
        if user:
            client.force_authenticate(user)
        message = {'jsonrpc': '2.0', 'method': method, **({'params': params} if params is not None else {})}
        if not notification:
            message['id'] = request_id
        return client.post('/mcp/', data=json.dumps(message), content_type='application/json')

    def call(self, user, name, arguments=None):
        response = self.rpc(user, 'tools/call', {'name': name, 'arguments': arguments or {}})
        self.assertEqual(response.status_code, 200)
        result = response.data['result']
        return result['isError'], json.loads(result['content'][0]['text'])

    # ---- protocol
    def test_initialize_negotiates_version_and_declares_tools(self):
        result = self.rpc(self.dev, 'initialize', {'protocolVersion': '2024-11-05', 'capabilities': {}}).data['result']
        self.assertEqual(result['protocolVersion'], '2024-11-05')
        self.assertIn('tools', result['capabilities'])
        self.assertEqual(result['serverInfo']['name'], 'rag-platform')
        self.assertEqual(self.rpc(self.dev, 'initialize', {'protocolVersion': '1999-01-01'}).data['result']['protocolVersion'], '2025-06-18')

    def test_notifications_get_no_body_and_ping_works(self):
        self.assertEqual(self.rpc(self.dev, 'notifications/initialized', notification=True).status_code, 202)
        self.assertEqual(self.rpc(self.dev, 'ping').data['result'], {})

    def test_tools_list_describes_every_tool_with_a_schema(self):
        listed = self.rpc(self.dev, 'tools/list').data['result']['tools']
        names = {t['name'] for t in listed}
        self.assertTrue({'list_instances', 'upload_document', 'get_job', 'get_document_chunks', 'retrieve', 'ask',
                         'invoke_model'} <= names)
        self.assertTrue(all(t['inputSchema']['type'] == 'object' and t['description'] for t in listed))

    def test_errors_follow_json_rpc(self):
        self.assertEqual(self.rpc(self.dev, 'nope').data['error']['code'], -32601)
        self.assertEqual(self.rpc(self.dev, 'tools/call', {'name': 'nope'}).data['error']['code'], -32602)
        client = APIClient()
        client.force_authenticate(self.dev)
        self.assertEqual(client.post('/mcp/', data='{bad', content_type='application/json').data['error']['code'], -32700)
        self.assertEqual(client.post('/mcp/', data='{"id": 1}', content_type='application/json').data['error']['code'], -32600)

    def test_batches(self):
        client = APIClient()
        client.force_authenticate(self.dev)
        batch = [{'jsonrpc': '2.0', 'id': 1, 'method': 'ping'}, {'jsonrpc': '2.0', 'method': 'notifications/initialized'},
                 {'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'}]
        replies = client.post('/mcp/', data=json.dumps(batch), content_type='application/json').data
        self.assertEqual([r['id'] for r in replies], [1, 2])

    def test_authentication_is_required(self):
        self.assertIn(self.rpc(None, 'ping').status_code, (401, 403))

    def test_get_describes_the_endpoint(self):
        client = APIClient()
        client.force_authenticate(self.dev)
        self.assertIn('retrieve', client.get('/mcp/').data['tools'])

    # ---- tools go through the real API, so its permissions apply
    def test_end_users_only_see_authorised_instances_and_cannot_manage(self):
        InstanceAccess.objects.create(instance=self.instance, user=self.end_user)
        is_error, data = self.call(self.end_user, 'list_instances')
        self.assertEqual((is_error, [i['name'] for i in data['data']]), (False, ['Docs']))
        is_error, data = self.call(self.end_user, 'list_documents', {'instance_id': self.instance.pk})
        self.assertTrue(is_error)
        self.assertEqual(data['status'], 403)

    def test_developers_cannot_reach_other_developers_instances(self):
        is_error, data = self.call(self.other_dev, 'get_instance', {'instance_id': self.instance.pk})
        self.assertEqual((is_error, data['status']), (True, 404))
        is_error, data = self.call(self.dev, 'get_instance', {'instance_id': self.instance.pk})
        self.assertEqual((is_error, data['data']['name']), (False, 'Docs'))

    def test_bad_arguments_are_tool_errors(self):
        for name, arguments, message in (('get_job', {}, 'Missing required'), ('get_job', {'job_id': 1, 'x': 1}, 'Unknown argument'),
                                         ('upload_document', {'instance_id': 1, 'filename': 'a.pdf', 'content_base64': '***'}, 'base64')):
            is_error, data = self.call(self.dev, name, arguments)
            self.assertTrue(is_error)
            self.assertIn(message, data['detail'])

    # ---- ingestion
    @mock.patch('documents.services.queue_processing')
    @mock.patch('documents.services.storage.put_file')
    def test_upload_document_goes_through_the_documents_api(self, put, queue):
        from catalog import registry
        from instances.models import InstanceFileTypeConfig
        InstanceFileTypeConfig.objects.create(instance=self.instance, file_type='text', approach_id='basic_parsing',
                                              options={}, chunking={'strategy': 'fixed', 'params': {}})
        content = base64.b64encode(b'The warranty is three years.').decode()
        is_error, data = self.call(self.dev, 'upload_document',
                                   {'instance_id': self.instance.pk, 'filename': 'notes.txt', 'content_base64': content})
        self.assertFalse(is_error, data)
        self.assertEqual(data['status'], 201)
        self.assertEqual(data['data']['uploaded'][0]['name'], 'notes.txt')
        self.assertTrue(Document.objects.filter(instance=self.instance, original_name='notes.txt').exists())
        queue.assert_called_once()
        is_error, data = self.call(self.dev, 'upload_document',
                                   {'instance_id': self.instance.pk, 'filename': 'a.exe', 'content_base64': content})
        self.assertTrue(is_error)
        self.assertIn('unsupported', data['data']['errors'][0])

    def test_document_chunks_and_jobs(self):
        document = Document.objects.create(instance=self.instance, file_type='text', original_name='a.txt', object_key='k', size=1)
        for i in range(3):
            Chunk.objects.create(document=document, index=i, text=f'chunk {i}', collection='c', metadata={'page': i + 1})
        is_error, data = self.call(self.dev, 'get_document_chunks', {'document_id': document.pk, 'limit': 2, 'offset': 1})
        self.assertFalse(is_error)
        self.assertEqual((data['data']['count'], [c['text'] for c in data['data']['results']]), (3, ['chunk 1', 'chunk 2']))
        self.assertEqual(self.call(self.dev, 'get_document', {'document_id': document.pk})[1]['data']['name'], 'a.txt')
        self.assertEqual(self.call(self.dev, 'list_jobs', {'document': document.pk})[1]['data'], [])
        self.assertTrue(self.call(self.other_dev, 'get_document_chunks', {'document_id': document.pk})[0])

    # ---- querying
    @mock.patch('documents.retrieval.retrieve')
    def test_retrieve_returns_ranked_passages_and_grouped_sources(self, retrieve):
        InstanceAccess.objects.create(instance=self.instance, user=self.end_user)
        document = Document.objects.create(instance=self.instance, file_type='pdf', original_name='guide.pdf', object_key='k', size=1)
        chunk = Chunk.objects.create(document=document, index=4, text='Wi-Fi 6 is supported.', collection='c', metadata={'page': 3})
        retrieve.return_value = [retrieval.Hit(chunk, 0.8123, 'pdf')]
        is_error, data = self.call(self.end_user, 'retrieve', {'instance': self.instance.pk, 'query': 'wifi', 'limit': 3})
        self.assertFalse(is_error, data)
        hit = data['data']['hits'][0]
        self.assertEqual((hit['rank'], hit['document'], hit['location'], hit['score']), (1, 'guide.pdf', 'p. 3', 0.8123))
        self.assertEqual(data['data']['sources'][0]['passages'][0]['ref'], 'chunk 5 · p. 3')
        self.assertEqual(retrieve.call_args.args[2], 3)

    def test_retrieve_respects_instance_access(self):
        is_error, data = self.call(self.end_user, 'retrieve', {'instance': self.instance.pk, 'query': 'x'})
        self.assertEqual((is_error, data['status']), (True, 404))

    @mock.patch('chat.services.model_services.chat_completion', return_value='Three years [1].')
    @mock.patch('documents.retrieval.retrieve')
    def test_ask_runs_the_rag_query(self, retrieve, completion):
        document = Document.objects.create(instance=self.instance, file_type='pdf', original_name='guide.pdf', object_key='k', size=1)
        chunk = Chunk.objects.create(document=document, index=0, text='The warranty is three years.', collection='c', metadata={'page': 1})
        retrieve.return_value = [retrieval.Hit(chunk, 0.9, 'pdf')]
        is_error, data = self.call(self.dev, 'ask', {'instance': self.instance.pk, 'question': 'How long is the warranty?'})
        self.assertFalse(is_error, data)
        message = data['data']['message']
        self.assertEqual(message['content'], 'Three years.')
        self.assertEqual(message['sources'][0]['document'], 'guide.pdf')
        session = data['data']['session']
        is_error, again = self.call(self.dev, 'get_chat_session', {'session_id': session})
        self.assertEqual([m['role'] for m in again['data']['messages']], ['user', 'assistant'])
        self.assertEqual(len(self.call(self.dev, 'list_chat_sessions')[1]['data']), 1)

    # ---- admin-side tools
    def test_models_and_catalog(self):
        names = [m['name'] for m in self.call(self.dev, 'list_models')[1]['data']]
        self.assertIn('llm', names)
        self.assertFalse(self.call(self.dev, 'get_catalog')[0])
        self.assertTrue(self.call(self.end_user, 'list_models')[0])  # end users have no access to model registry

    @mock.patch('registry.views.services.invoke_model', return_value={'ok': True, 'output': 'pong'})
    def test_invoke_model_is_admin_only(self, invoke):
        self.assertTrue(self.call(self.dev, 'invoke_model', {'model_id': self.llm.pk, 'prompt': 'hi'})[0])
        is_error, data = self.call(self.admin, 'invoke_model', {'model_id': self.llm.pk, 'prompt': 'hi'})
        self.assertEqual((is_error, data['data']['output']), (False, 'pong'))
        self.assertEqual(invoke.call_args.args[1], 'hi')

    def test_every_tool_points_at_a_real_route(self):
        from django.urls import resolve
        for tool in tools.TOOLS:
            path = tool.path.format(**{name: 1 for name in tool.schema['properties']})
            resolve(tools.API_PREFIX + path)


class MCPPageTests(APITestCase):
    def setUp(self):
        self.admin = make_user('admin', 'admin')
        self.dev = make_user('dev', 'developer')
        self.end_user = make_user('enduser', 'end_user')

    def page(self, user):
        client = APIClient()
        if user:
            client.force_login(user)
        return client.get('/manage/mcp/')

    def test_admins_and_developers_see_the_endpoint_config_and_every_tool(self):
        for user in (self.admin, self.dev):
            response = self.page(user)
            self.assertEqual(response.status_code, 200)
            html = response.content.decode()
            self.assertIn('http://testserver/mcp/', html)
            self.assertIn('/realms/', html)
            self.assertIn('Bearer', html)
            for tool in tools.TOOLS:
                self.assertIn(f'<code>{tool.name}</code>', html)
            self.assertIn('MCP access', html)  # sidebar entry

    def test_end_users_and_anonymous_visitors_are_kept_out(self):
        self.assertEqual(self.page(self.end_user).status_code, 403)
        self.assertEqual(self.page(None).status_code, 302)
        client = APIClient()
        client.force_login(self.end_user)
        self.assertNotIn('MCP access', client.get('/').content.decode())

    def test_every_tool_has_a_group_and_access_label(self):
        grouped = [name for _, members in tools.GROUPS for name in members]
        self.assertEqual(sorted(grouped), sorted(t.name for t in tools.TOOLS))
        self.assertEqual({t.access for t in tools.TOOLS}, {'Everyone', 'Admin, Developer', 'Admin'})


class MCPSessionTests(APITestCase):
    """The MCP page calls /mcp/ with the browser session, where Django's CSRF check reads the request first."""

    def test_session_login_with_csrf_token_works(self):
        from django.test import Client
        user = make_user('dev', 'developer')
        client = Client(enforce_csrf_checks=True)
        client.force_login(user)
        client.get('/manage/mcp/')  # sets the csrf cookie
        token = client.cookies['csrftoken'].value
        body = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'tools/list'})
        response = client.post('/mcp/', data=body, content_type='application/json', HTTP_X_CSRFTOKEN=token)
        self.assertEqual(response.status_code, 200, response.content[:300])
        self.assertTrue(response.json()['result']['tools'])
        self.assertEqual(client.post('/mcp/', data=body, content_type='application/json').status_code, 403)  # no token
