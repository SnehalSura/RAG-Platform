import datetime
from unittest import mock

import requests
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.db import connection
from rest_framework.test import APIClient, APITestCase

from accounts.roles import sync_profile

from .models import Certificate, ModelEndpoint

User = get_user_model()


def make_pem():
    """Self-signed (cert_pem, key_pem)."""
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, 'test')])
    now = datetime.datetime.now(datetime.timezone.utc)
    cert = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(x509.random_serial_number()).not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=1)).sign(key, hashes.SHA256())
    )
    cert_pem = cert.public_bytes(serialization.Encoding.PEM).decode()
    key_pem = key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    ).decode()
    return cert_pem, key_pem


def user_with_role(name, role):
    user = User.objects.create(username=name)
    sync_profile(user, [role] if role else [])
    return User.objects.get(pk=user.pk)


def client_for(user):
    client = APIClient()
    client.force_authenticate(user)
    return client


PAYLOAD = {
    'name': 'BGE-M3', 'model_type': 'embedding', 'model_id': 'bge-m3',
    'endpoint_url': 'http://vllm:8000/v1', 'api_key': 'sk-secret', 'config': {'dimension': 1024},
}


class ModelEndpointApiTests(APITestCase):
    def setUp(self):
        self.admin = client_for(user_with_role('a', 'admin'))
        self.dev = client_for(user_with_role('d', 'developer'))
        self.end_user = client_for(user_with_role('e', 'end_user'))

    def test_admin_crud_and_secret_never_returned(self):
        created = self.admin.post('/api/v1/models/', PAYLOAD, format='json')
        self.assertEqual(created.status_code, 201, created.data)
        self.assertNotIn('api_key', created.data)
        self.assertTrue(created.data['has_api_key'])
        pk = created.data['id']

        patched = self.admin.patch(f'/api/v1/models/{pk}/', {'model_id': 'bge-m3-v2'}, format='json')
        self.assertEqual(patched.status_code, 200)
        self.assertTrue(patched.data['has_api_key'])  # untouched by a patch without api_key

        self.assertEqual(self.admin.delete(f'/api/v1/models/{pk}/').status_code, 204)

    def test_api_key_encrypted_at_rest(self):
        pk = self.admin.post('/api/v1/models/', PAYLOAD, format='json').data['id']
        with connection.cursor() as cursor:
            cursor.execute('SELECT api_key FROM registry_modelendpoint WHERE id = %s', [pk])
            raw = cursor.fetchone()[0]
        self.assertNotIn('sk-secret', raw)
        self.assertEqual(ModelEndpoint.objects.get(pk=pk).api_key, 'sk-secret')

    def test_config_must_be_object(self):
        response = self.admin.post('/api/v1/models/', {**PAYLOAD, 'config': [1]}, format='json')
        self.assertEqual(response.status_code, 400)

    def test_developer_reads_active_only_without_secrets_and_cannot_write(self):
        active = ModelEndpoint.objects.create(name='on', model_type='llm', endpoint_url='http://x/v1', api_key='k')
        ModelEndpoint.objects.create(name='off', model_type='llm', endpoint_url='http://y/v1', is_active=False)
        response = self.dev.get('/api/v1/models/')
        self.assertEqual(response.status_code, 200)
        self.assertEqual([m['name'] for m in response.data], ['on'])
        self.assertEqual(set(response.data[0]), {'id', 'name', 'model_type', 'provider', 'model_id', 'is_active'})
        self.assertEqual(self.dev.post('/api/v1/models/', PAYLOAD, format='json').status_code, 403)
        self.assertEqual(self.dev.patch(f'/api/v1/models/{active.pk}/', {'name': 'z'}, format='json').status_code, 403)
        self.assertEqual(self.dev.delete(f'/api/v1/models/{active.pk}/').status_code, 403)
        self.assertEqual(self.dev.post(f'/api/v1/models/{active.pk}/toggle/').status_code, 403)

    def test_end_user_and_anonymous_denied(self):
        self.assertEqual(self.end_user.get('/api/v1/models/').status_code, 403)
        self.assertEqual(APIClient().get('/api/v1/models/').status_code, 401)

    def test_filter_by_type_and_toggle(self):
        ModelEndpoint.objects.create(name='e1', model_type='embedding', endpoint_url='http://x/v1')
        llm = ModelEndpoint.objects.create(name='l1', model_type='llm', endpoint_url='http://x/v1')
        self.assertEqual([m['name'] for m in self.admin.get('/api/v1/models/?model_type=llm').data], ['l1'])
        self.assertFalse(self.admin.post(f'/api/v1/models/{llm.pk}/toggle/').data['is_active'])

    @mock.patch('registry.services.requests.get')
    def test_connection_test(self, get):
        endpoint = ModelEndpoint.objects.create(name='t', model_type='llm', endpoint_url='http://x/v1/', api_key='k')
        get.return_value = mock.Mock(ok=True, status_code=200)
        result = self.admin.post(f'/api/v1/models/{endpoint.pk}/test/').data
        self.assertTrue(result['ok'])
        args, kwargs = get.call_args
        self.assertEqual(args[0], 'http://x/v1/models')
        self.assertEqual(kwargs['headers'], {'Authorization': 'Bearer k'})

        get.side_effect = requests.ConnectionError('boom')
        result = self.admin.post(f'/api/v1/models/{endpoint.pk}/test/').data
        self.assertFalse(result['ok'])
        self.assertIn('boom', result['detail'])

    @mock.patch('registry.services.requests.get')
    def test_certificates_passed_to_requests_and_cleaned_up(self, get):
        cert_pem, key_pem = make_pem()
        endpoint = ModelEndpoint.objects.create(name='mtls', model_type='llm', endpoint_url='https://x/v1')
        endpoint.certificates.add(
            Certificate.objects.create(name='ca', kind='ca', pem=cert_pem),
            Certificate.objects.create(name='cc', kind='client_cert', pem=cert_pem),
            Certificate.objects.create(name='ck', kind='client_key', pem=key_pem),
        )
        seen = {}

        def fake_get(url, **kwargs):
            import os
            seen['verify'], seen['cert'] = kwargs['verify'], kwargs['cert']
            seen['exists'] = os.path.exists(kwargs['verify']) and all(os.path.exists(p) for p in kwargs['cert'])
            return mock.Mock(ok=True, status_code=200)

        get.side_effect = fake_get
        self.assertTrue(self.admin.post(f'/api/v1/models/{endpoint.pk}/test/').data['ok'])
        import os
        self.assertTrue(seen['exists'])
        self.assertFalse(os.path.exists(seen['verify']))
        self.assertFalse(any(os.path.exists(p) for p in seen['cert']))


class CertificateApiTests(APITestCase):
    def setUp(self):
        self.admin = client_for(user_with_role('a', 'admin'))
        self.dev = client_for(user_with_role('d', 'developer'))

    def test_create_validates_pem_and_hides_it(self):
        cert_pem, key_pem = make_pem()
        ok = self.admin.post('/api/v1/certificates/', {'name': 'ca', 'kind': 'ca', 'pem': cert_pem}, format='json')
        self.assertEqual(ok.status_code, 201, ok.data)
        self.assertNotIn('pem', ok.data)
        self.assertNotIn('pem', self.admin.get(f'/api/v1/certificates/{ok.data["id"]}/').data)
        key = self.admin.post('/api/v1/certificates/', {'name': 'k', 'kind': 'client_key', 'pem': key_pem}, format='json')
        self.assertEqual(key.status_code, 201, key.data)

    def test_rejects_garbage_and_wrong_kind(self):
        cert_pem, _ = make_pem()
        bad = self.admin.post('/api/v1/certificates/', {'name': 'x', 'kind': 'ca', 'pem': 'junk'}, format='json')
        self.assertEqual(bad.status_code, 400)
        wrong = self.admin.post('/api/v1/certificates/', {'name': 'y', 'kind': 'client_key', 'pem': cert_pem}, format='json')
        self.assertEqual(wrong.status_code, 400)

    def test_developer_denied(self):
        self.assertEqual(self.dev.get('/api/v1/certificates/').status_code, 403)


class RegistryUiTests(APITestCase):
    def test_access_by_role(self):
        for role, expected in (('admin', 200), ('developer', 403), ('end_user', 403)):
            self.client.force_login(user_with_role(f'ui-{role}', role))
            self.assertEqual(self.client.get('/manage/models/').status_code, expected, role)
            self.client.logout()
        self.assertEqual(self.client.get('/manage/models/').status_code, 302)

    def test_admin_create_edit_keeps_key_and_toggle(self):
        self.client.force_login(user_with_role('ui-admin', 'admin'))
        data = {
            'name': 'GPT', 'model_type': 'llm', 'provider': 'openai_compatible', 'model_id': 'gpt',
            'endpoint_url': 'http://x/v1', 'api_key': 'k1', 'verify_ssl': 'on', 'config': '{"timeout": 5}', 'is_active': 'on',
        }
        self.assertEqual(self.client.post('/manage/models/new/', data).status_code, 302)
        endpoint = ModelEndpoint.objects.get(name='GPT')
        self.assertEqual(endpoint.api_key, 'k1')
        self.assertEqual(endpoint.config, {'timeout': 5})

        data.update(api_key='', model_id='gpt2')
        self.assertEqual(self.client.post(f'/manage/models/{endpoint.pk}/edit/', data).status_code, 302)
        endpoint.refresh_from_db()
        self.assertEqual((endpoint.api_key, endpoint.model_id), ('k1', 'gpt2'))

        self.client.post(f'/manage/models/{endpoint.pk}/toggle/')
        endpoint.refresh_from_db()
        self.assertFalse(endpoint.is_active)

    def test_bad_config_json_rejected(self):
        self.client.force_login(user_with_role('ui-admin', 'admin'))
        response = self.client.post('/manage/models/new/', {
            'name': 'bad', 'model_type': 'llm', 'provider': 'other', 'endpoint_url': 'http://x/v1', 'config': '{nope',
        })
        self.assertEqual(response.status_code, 200)
        self.assertFalse(ModelEndpoint.objects.filter(name='bad').exists())


class ModelFormCertificateTests(APITestCase):
    """Certificates are added from inside the Register/Edit model page."""

    def setUp(self):
        self.client.force_login(user_with_role('ui-admin', 'admin'))
        self.cert_pem, self.key_pem = make_pem()
        self.base = {
            'name': 'Secure LLM', 'model_type': 'llm', 'provider': 'openai_compatible',
            'endpoint_url': 'https://llm.corp:8443/v1', 'verify_ssl': 'on', 'config': '{}', 'is_active': 'on',
        }

    def _create(self, **extra):
        return self.client.post('/manage/models/new/', {**self.base, **extra})

    def test_paste_ca_creates_and_attaches_certificate(self):
        self.assertEqual(self._create(ca_pem=self.cert_pem).status_code, 302)
        endpoint = ModelEndpoint.objects.get(name='Secure LLM')
        cert = endpoint.certificates.get()
        self.assertEqual((cert.kind, cert.pem.strip()), ('ca', self.cert_pem.strip()))

    def test_upload_file_wins_over_pasted_text(self):
        upload = SimpleUploadedFile('ca.crt', self.cert_pem.encode())
        self.assertEqual(self._create(ca_file=upload, ca_pem='ignored garbage').status_code, 302)
        self.assertEqual(ModelEndpoint.objects.get(name='Secure LLM').certificates.get().kind, 'ca')

    def test_invalid_pem_rejected_and_nothing_saved(self):
        response = self._create(ca_pem='not a certificate')
        self.assertEqual(response.status_code, 200)
        self.assertFalse(ModelEndpoint.objects.filter(name='Secure LLM').exists())
        self.assertFalse(Certificate.objects.exists())

    def test_client_cert_requires_key(self):
        self.assertEqual(self._create(client_cert_pem=self.cert_pem).status_code, 200)
        self.assertEqual(self._create(client_cert_pem=self.cert_pem, client_key_pem=self.key_pem).status_code, 302)
        kinds = set(ModelEndpoint.objects.get(name='Secure LLM').certificates.values_list('kind', flat=True))
        self.assertEqual(kinds, {'client_cert', 'client_key'})

    def test_edit_removes_certificate_and_deletes_orphan(self):
        self._create(ca_pem=self.cert_pem)
        endpoint = ModelEndpoint.objects.get(name='Secure LLM')
        cert = endpoint.certificates.get()
        data = {**self.base, 'remove_certificates': [cert.pk]}
        self.assertEqual(self.client.post(f'/manage/models/{endpoint.pk}/edit/', data).status_code, 302)
        self.assertFalse(endpoint.certificates.exists())
        self.assertFalse(Certificate.objects.filter(pk=cert.pk).exists())

    def test_new_client_pair_replaces_old(self):
        self._create(client_cert_pem=self.cert_pem, client_key_pem=self.key_pem)
        endpoint = ModelEndpoint.objects.get(name='Secure LLM')
        old = set(endpoint.certificates.values_list('pk', flat=True))
        new_cert, new_key = make_pem()
        self.client.post(f'/manage/models/{endpoint.pk}/edit/', {**self.base, 'client_cert_pem': new_cert, 'client_key_pem': new_key})
        current = set(endpoint.certificates.values_list('pk', flat=True))
        self.assertEqual(len(current), 2)
        self.assertFalse(current & old)

    def test_removing_only_key_of_pair_rejected(self):
        self._create(client_cert_pem=self.cert_pem, client_key_pem=self.key_pem)
        endpoint = ModelEndpoint.objects.get(name='Secure LLM')
        key = endpoint.certificates.get(kind='client_key')
        response = self.client.post(f'/manage/models/{endpoint.pk}/edit/', {**self.base, 'remove_certificates': [key.pk]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(endpoint.certificates.count(), 2)

    def test_deleting_model_removes_its_private_certificates(self):
        self._create(ca_pem=self.cert_pem)
        endpoint = ModelEndpoint.objects.get(name='Secure LLM')
        self.client.post(f'/manage/models/{endpoint.pk}/delete/')
        self.assertFalse(Certificate.objects.exists())

    def test_form_page_renders_certificate_section(self):
        html = self.client.get('/manage/models/new/').content.decode()
        self.assertIn('SSL / TLS certificates', html)
        self.assertIn('multipart/form-data', html)


def fake_response(payload=None, status=200, text=None):
    import json as _json
    body = text if text is not None else _json.dumps(payload)
    return mock.Mock(ok=200 <= status < 300, status_code=status, text=body, reason='err', json=lambda: _json.loads(body))


class InvokeModelTests(APITestCase):
    def setUp(self):
        self.admin = client_for(user_with_role('a', 'admin'))
        self.dev = client_for(user_with_role('d', 'developer'))

    def _endpoint(self, model_type, **kw):
        return ModelEndpoint.objects.create(
            name=f'm-{model_type}', model_type=model_type, model_id='the-model',
            endpoint_url='http://x/v1', api_key='k', **kw,
        )

    def _invoke(self, endpoint, **body):
        return self.admin.post(f'/api/v1/models/{endpoint.pk}/invoke/', {'prompt': 'hi', **body}, format='json')

    @mock.patch('registry.services.requests.post')
    def test_llm_chat_completion(self, post):
        post.return_value = fake_response({'choices': [{'message': {'content': ' Hello! '}}], 'usage': {'total_tokens': 9}})
        result = self._invoke(self._endpoint('llm')).data
        self.assertTrue(result['ok'])
        self.assertEqual(result['output'], 'Hello!')
        self.assertEqual(result['usage'], {'total_tokens': 9})
        args, kwargs = post.call_args
        self.assertEqual(args[0], 'http://x/v1/chat/completions')
        self.assertEqual(kwargs['json']['model'], 'the-model')
        self.assertEqual(kwargs['json']['messages'], [{'role': 'user', 'content': 'hi'}])
        self.assertEqual(kwargs['headers'], {'Authorization': 'Bearer k'})

    @mock.patch('registry.services.requests.post')
    def test_embedding_reports_dimension_and_truncates_raw(self, post):
        post.return_value = fake_response({'data': [{'index': 0, 'embedding': [0.1] * 1024}]})
        result = self._invoke(self._endpoint('embedding')).data
        self.assertTrue(result['ok'])
        self.assertIn('1024 dimensions', result['output'])
        self.assertIn('<1024 floats>', result['raw'])
        self.assertEqual(post.call_args[0][0], 'http://x/v1/embeddings')

    @mock.patch('registry.services.requests.post')
    def test_reranker_ranks_documents(self, post):
        post.return_value = fake_response({'results': [
            {'index': 0, 'relevance_score': 0.1}, {'index': 1, 'relevance_score': 0.9}]})
        result = self._invoke(self._endpoint('reranker'), documents=['alpha', 'beta']).data
        self.assertTrue(result['ok'])
        self.assertTrue(result['output'].startswith('1. score 0.9000: beta'))
        self.assertEqual(post.call_args[1]['json']['documents'], ['alpha', 'beta'])

    @mock.patch('registry.services.requests.post')
    def test_http_error_is_reported(self, post):
        post.return_value = fake_response(status=401, text='{"error":"bad key"}')
        result = self._invoke(self._endpoint('llm')).data
        self.assertFalse(result['ok'])
        self.assertEqual(result['status'], 401)
        self.assertIn('bad key', result['error'])

    @mock.patch('registry.services.requests.post', side_effect=requests.ConnectionError('refused'))
    def test_network_error_is_reported(self, _post):
        result = self._invoke(self._endpoint('llm')).data
        self.assertFalse(result['ok'])
        self.assertIn('refused', result['error'])

    @mock.patch('registry.services.requests.post')
    def test_unexpected_format_is_reported(self, post):
        post.return_value = fake_response({'unexpected': True})
        result = self._invoke(self._endpoint('llm')).data
        self.assertFalse(result['ok'])
        self.assertIn('Unexpected response format', result['error'])

    def test_unsupported_type(self):
        result = self._invoke(self._endpoint('stt')).data
        self.assertFalse(result['ok'])
        self.assertIn('Test Connection', result['error'])

    def test_prompt_required_and_developer_denied(self):
        endpoint = self._endpoint('llm')
        self.assertEqual(self.admin.post(f'/api/v1/models/{endpoint.pk}/invoke/', {}, format='json').status_code, 400)
        self.assertEqual(self.dev.post(f'/api/v1/models/{endpoint.pk}/invoke/', {'prompt': 'x'}, format='json').status_code, 403)

    @mock.patch('registry.services.requests.post')
    def test_ui_page(self, post):
        post.return_value = fake_response({'choices': [{'message': {'content': 'Hi from model'}}]})
        endpoint = self._endpoint('llm')
        self.client.force_login(user_with_role('ui-admin', 'admin'))
        self.assertIn('Say hello', self.client.get(f'/manage/models/{endpoint.pk}/try/').content.decode())
        html = self.client.post(f'/manage/models/{endpoint.pk}/try/', {'prompt': 'hello'}).content.decode()
        self.assertIn('Hi from model', html)
        self.assertIn('Success', html)

    def test_ui_page_access_and_labels(self):
        endpoint = self._endpoint('llm')
        self.client.force_login(user_with_role('ui-dev', 'developer'))
        self.assertEqual(self.client.get(f'/manage/models/{endpoint.pk}/try/').status_code, 403)
        self.client.force_login(user_with_role('ui-admin2', 'admin'))
        listing = self.client.get('/manage/models/').content.decode()
        self.assertIn('Test Connection', listing)
        self.assertIn('Test Model', listing)
        stt = self._endpoint('stt')
        self.assertIn('LLM, VLM, Embedding and Reranker', self.client.get(f'/manage/models/{stt.pk}/try/').content.decode())


class ConnectionPathTests(APITestCase):
    def _url_called(self, **endpoint_kwargs):
        from . import services
        endpoint = ModelEndpoint.objects.create(name='probe', endpoint_url='http://svc:7750', **endpoint_kwargs)
        with mock.patch('registry.services.requests.get') as get:
            get.return_value = mock.Mock(ok=True, status_code=200)
            services.test_connection(endpoint)
        return get.call_args[0][0]

    def test_default_paths_by_type(self):
        self.assertEqual(self._url_called(model_type='llm'), 'http://svc:7750/models')

    def test_colpali_defaults_to_health(self):
        self.assertEqual(self._url_called(model_type='colpali'), 'http://svc:7750/health')

    def test_config_health_path_wins(self):
        self.assertEqual(self._url_called(model_type='llm', config={'health_path': 'ping'}), 'http://svc:7750/ping')


PNG_1PX = (b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89'
           b'\x00\x00\x00\rIDATx\x9cc\xf8\xcf\xc0\xf0\x1f\x00\x05\x00\x01\xff\x89\x99=\x1d\x00\x00\x00\x00IEND\xaeB`\x82')


class VlmImageTests(APITestCase):
    def setUp(self):
        self.admin = client_for(user_with_role('a', 'admin'))
        self.vlm = ModelEndpoint.objects.create(name='vision', model_type='vlm', model_id='qwen-vl', endpoint_url='http://x/v1')
        self.llm = ModelEndpoint.objects.create(name='text', model_type='llm', model_id='qwen', endpoint_url='http://x/v1')

    def png(self, name='cat.png', content_type='image/png', data=PNG_1PX):
        return SimpleUploadedFile(name, data, content_type=content_type)

    @mock.patch('registry.services.requests.post')
    def test_api_sends_image_as_openai_vision_message(self, post):
        post.return_value = fake_response({'choices': [{'message': {'content': 'A tiny pixel.'}}]})
        response = self.admin.post(f'/api/v1/models/{self.vlm.pk}/invoke/',
                                   {'prompt': 'Describe this image', 'image': self.png()}, format='multipart')
        self.assertTrue(response.data['ok'], response.data)
        content = post.call_args.kwargs['json']['messages'][0]['content']
        self.assertEqual(content[0], {'type': 'text', 'text': 'Describe this image'})
        self.assertEqual(content[1]['type'], 'image_url')
        self.assertTrue(content[1]['image_url']['url'].startswith('data:image/png;base64,'))

    @mock.patch('registry.services.requests.post')
    def test_vlm_without_image_stays_plain_text(self, post):
        post.return_value = fake_response({'choices': [{'message': {'content': 'hi'}}]})
        self.admin.post(f'/api/v1/models/{self.vlm.pk}/invoke/', {'prompt': 'hello'}, format='json')
        self.assertEqual(post.call_args.kwargs['json']['messages'][0]['content'], 'hello')

    def test_image_rejected_for_non_vlm_and_bad_types(self):
        wrong_model = self.admin.post(f'/api/v1/models/{self.llm.pk}/invoke/',
                                      {'prompt': 'x', 'image': self.png()}, format='multipart')
        self.assertEqual(wrong_model.status_code, 400)
        not_image = self.admin.post(f'/api/v1/models/{self.vlm.pk}/invoke/',
                                    {'prompt': 'x', 'image': self.png('a.pdf', 'application/pdf', b'%PDF')}, format='multipart')
        self.assertEqual(not_image.status_code, 400)

    @mock.patch('registry.services.requests.post')
    def test_ui_upload_form_shows_preview_and_sends_image(self, post):
        post.return_value = fake_response({'choices': [{'message': {'content': 'A tiny pixel.'}}]})
        self.client.force_login(user_with_role('ui-admin', 'admin'))
        page = self.client.get(f'/manage/models/{self.vlm.pk}/try/').content.decode()
        self.assertIn('type="file"', page)
        self.assertIn('multipart/form-data', page)
        html = self.client.post(f'/manage/models/{self.vlm.pk}/try/', {'prompt': 'Describe', 'image': self.png()}).content.decode()
        self.assertIn('A tiny pixel.', html)
        self.assertIn('data:image/png;base64,', html)  # small image echoed beside the answer
        self.assertIsInstance(post.call_args.kwargs['json']['messages'][0]['content'], list)

    def test_ui_hides_image_field_for_text_models(self):
        self.client.force_login(user_with_role('ui-admin', 'admin'))
        self.assertNotIn('type="file"', self.client.get(f'/manage/models/{self.llm.pk}/try/').content.decode())

    def test_ui_rejects_non_image_upload(self):
        self.client.force_login(user_with_role('ui-admin', 'admin'))
        html = self.client.post(f'/manage/models/{self.vlm.pk}/try/', {
            'prompt': 'x', 'image': self.png('a.txt', 'text/plain', b'hello')}).content.decode()
        self.assertIn('Upload a PNG, JPEG, WebP or GIF image.', html)
