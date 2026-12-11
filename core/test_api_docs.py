import io
import time
from contextlib import redirect_stderr

import jwt
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.test import Client, SimpleTestCase, TestCase
from drf_spectacular.generators import SchemaGenerator

from accounts.roles import sync_profile

from . import api_docs

User = get_user_model()


class SchemaTests(SimpleTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.schema = SchemaGenerator().get_schema(request=None, public=True)
        cls.operations = [(path, method, op) for path, item in cls.schema['paths'].items()
                          for method, op in item.items() if method in ('get', 'post', 'put', 'patch', 'delete')]

    def test_schema_validates_without_errors_or_warnings(self):
        errors = io.StringIO()
        with redirect_stderr(errors), io.StringIO() as out:
            call_command('spectacular', '--validate', '--fail-on-warn', stdout=out)  # raises on any problem
        self.assertNotIn('Error', errors.getvalue().replace('Errors:   0', ''))

    def test_every_operation_is_documented(self):
        known_tags = {tag['name'] for tag in api_docs.TAGS}
        for path, method, op in self.operations:
            where = f'{method.upper()} {path}'
            self.assertTrue(op.get('summary'), f'{where} has no summary')
            self.assertTrue(set(op.get('tags', [])) & known_tags, f'{where} has no known tag')
            self.assertIn('200' if '200' in op['responses'] else next(iter(op['responses'])), op['responses'])
            self.assertNotIn('Unable to', op.get('description', ''), where)
        ids = [op['operationId'] for _, _, op in self.operations]
        self.assertEqual(len(ids), len(set(ids)), 'operationId collision')

    def test_every_area_of_the_api_is_present(self):
        paths = set(self.schema['paths'])
        for expected in ('/api/v1/health/', '/api/v1/auth/me/', '/api/v1/models/{id}/invoke/', '/api/v1/certificates/',
                         '/api/v1/catalog/approaches/{approach_id}/', '/api/v1/catalog/validate/', '/api/v1/instances/{id}/access/',
                         '/api/v1/instances/test-db/', '/api/v1/instances/{id}/documents/', '/api/v1/documents/{id}/chunks/',
                         '/api/v1/chunks/{id}/image/', '/api/v1/jobs/', '/api/v1/chat/ask/', '/api/v1/chat/retrieve/',
                         '/api/v1/evaluation/runs/compare/', '/api/v1/evaluation/datasets/{id}/samples/', '/mcp/'):
            self.assertIn(expected, paths)
        self.assertGreaterEqual(len(self.operations), 60)

    def test_authentication_is_described(self):
        schemes = self.schema['components']['securitySchemes']
        self.assertEqual((schemes['bearerAuth']['type'], schemes['bearerAuth']['scheme']), ('http', 'bearer'))
        ask = self.schema['paths']['/api/v1/chat/ask/']['post']
        self.assertIn({'bearerAuth': []}, ask['security'])
        self.assertFalse(self.schema['paths']['/api/v1/health/']['get'].get('security'))  # public

    def test_bodies_and_parameters_are_typed(self):
        create = self.schema['paths']['/api/v1/instances/']['post']
        self.assertIn('requestBody', create)
        self.assertIn('201', create['responses'])
        schemas = self.schema['components']['schemas']
        self.assertIn('InstanceInputRequest', schemas)
        self.assertIn('llm', schemas['InstanceInputRequest']['required'])
        upload = self.schema['paths']['/api/v1/instances/{id}/documents/']['post']['requestBody']['content']
        self.assertIn('multipart/form-data', upload)
        compare = self.schema['paths']['/api/v1/evaluation/runs/compare/']['get']['parameters']
        self.assertTrue(any(p['name'] == 'ids' and p['required'] for p in compare))


class DocsPageTests(TestCase):
    def test_swagger_redoc_and_schema_are_served(self):
        client = Client()
        swagger = client.get('/api/docs/')
        self.assertEqual(swagger.status_code, 200)
        html = swagger.content.decode()
        self.assertIn('Use my login token', html)
        self.assertIn('/static/drf_spectacular_sidecar/', html)  # assets come from this server, not a CDN
        self.assertNotIn('cdn.jsdelivr', html)
        self.assertEqual(client.get('/api/redoc/').status_code, 200)
        self.assertEqual(client.get('/api/schema/').status_code, 200)

    def test_session_token_helper(self):
        client = Client()
        self.assertEqual(client.get('/api/docs/token/').status_code, 401)  # anonymous

        user = User.objects.create(username='docs-user')
        sync_profile(user, ['developer'])
        client.force_login(User.objects.get(pk=user.pk))
        self.assertEqual(client.get('/api/docs/token/').status_code, 401)  # signed in, but no OIDC token in the session

        fresh = jwt.encode({'exp': int(time.time()) + 600, 'sub': 'x'}, 'k', algorithm='HS256')
        session = client.session
        session['oidc_access_token'] = fresh
        session.save()
        response = client.get('/api/docs/token/')
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertEqual(body['access_token'], fresh)
        self.assertTrue(0 < body['expires_in'] <= 600)
        self.assertEqual(response['Cache-Control'], 'no-store')

        expired = jwt.encode({'exp': int(time.time()) - 5}, 'k', algorithm='HS256')
        session['oidc_access_token'] = expired
        session.save()
        self.assertEqual(client.get('/api/docs/token/').status_code, 401)
