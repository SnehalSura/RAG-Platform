from unittest import mock

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings
from rest_framework.test import APIClient, APITestCase

from accounts.roles import sync_profile
from instances.models import Instance, InstanceFileTypeConfig
from registry.models import ModelEndpoint

from .models import Document

User = get_user_model()


def make_user(name, role):
    user = User.objects.create(username=name)
    sync_profile(user, [role])
    return User.objects.get(pk=user.pk)


def api(user):
    client = APIClient()
    client.force_authenticate(user)
    return client


@mock.patch('documents.storage.remove_file')
@mock.patch('documents.storage.put_file')
class DocumentUploadTests(APITestCase):
    def setUp(self):
        self.admin = make_user('admin', 'admin')
        self.dev = make_user('dev', 'developer')
        self.dev2 = make_user('dev2', 'developer')
        self.end_user = make_user('enduser', 'end_user')
        llm = ModelEndpoint.objects.create(name='llm', model_type='llm', endpoint_url='http://x/v1')
        self.instance = Instance.objects.create(name='Docs', owner=self.dev, llm=llm)
        for file_type, approach in (('pdf', 'basic_parsing'), ('text', 'basic_parsing')):
            InstanceFileTypeConfig.objects.create(instance=self.instance, file_type=file_type, approach_id=approach)

    def url(self):
        return f'/api/v1/instances/{self.instance.pk}/documents/'

    def upload(self, user, *files):
        return api(user).post(self.url(), {'files': list(files)}, format='multipart')

    @staticmethod
    def file(name, content=b'data', content_type='application/octet-stream'):
        return SimpleUploadedFile(name, content, content_type=content_type)

    def test_admin_uploads_to_instance_they_do_not_own(self, put, remove):
        response = self.upload(self.admin, self.file('report.pdf'))
        self.assertEqual(response.status_code, 201, response.data)
        document = Document.objects.get()
        self.assertEqual((document.file_type, document.status, document.uploaded_by), ('pdf', 'uploaded', self.admin))
        self.assertTrue(document.object_key.startswith(f'instances/{self.instance.pk}/'))
        self.assertTrue(document.object_key.endswith('/report.pdf'))
        key, _file, size, _type = put.call_args.args
        self.assertEqual((key, size), (document.object_key, 4))

    def test_owner_developer_can_upload_multiple(self, put, remove):
        response = self.upload(self.dev, self.file('a.pdf'), self.file('b.TXT', b'hello'))
        self.assertEqual(len(response.data['uploaded']), 2)
        self.assertEqual(sorted(Document.objects.values_list('file_type', flat=True)), ['pdf', 'text'])

    def test_file_type_not_configured_is_rejected_with_reason(self, put, remove):
        response = self.upload(self.dev, self.file('song.mp3'))
        self.assertEqual(response.status_code, 400)
        self.assertIn('only accepts PDF, TXT', response.data['errors'][0])
        self.assertFalse(Document.objects.exists())
        put.assert_not_called()

    def test_unknown_extension_empty_file_and_partial_success(self, put, remove):
        response = self.upload(self.dev, self.file('x.exe'), self.file('empty.pdf', b''), self.file('ok.pdf'))
        self.assertEqual(response.status_code, 201)
        self.assertEqual(len(response.data['uploaded']), 1)
        self.assertEqual(len(response.data['errors']), 2)

    @override_settings(MAX_UPLOAD_MB=0)
    def test_size_limit(self, put, remove):
        self.assertIn('larger than', self.upload(self.dev, self.file('big.pdf')).data['errors'][0])

    def test_storage_failure_is_reported_and_nothing_recorded(self, put, remove):
        put.side_effect = ConnectionError('minio down')
        response = self.upload(self.dev, self.file('a.pdf'))
        self.assertEqual(response.status_code, 400)
        self.assertIn('minio down', response.data['errors'][0])
        self.assertFalse(Document.objects.exists())

    def test_permissions(self, put, remove):
        self.assertEqual(self.upload(self.end_user, self.file('a.pdf')).status_code, 403)
        self.assertEqual(self.upload(self.dev2, self.file('a.pdf')).status_code, 404)  # not their Instance
        self.assertEqual(APIClient().post(self.url()).status_code, 401)
        self.assertEqual(api(self.dev).post(self.url(), {}, format='multipart').status_code, 400)

    def test_list_and_delete_remove_stored_object(self, put, remove):
        self.upload(self.dev, self.file('a.pdf'))
        document = Document.objects.get()
        self.assertEqual([d['name'] for d in api(self.dev).get(self.url()).data], ['a.pdf'])
        self.assertEqual(api(self.dev2).delete(f'/api/v1/documents/{document.pk}/').status_code, 404)
        self.assertEqual(api(self.dev).delete(f'/api/v1/documents/{document.pk}/').status_code, 204)
        remove.assert_called_once_with(document.object_key)

    def test_deleting_instance_removes_stored_objects(self, put, remove):
        self.upload(self.dev, self.file('a.pdf'), self.file('b.pdf'))
        keys = set(Document.objects.values_list('object_key', flat=True))
        self.instance.delete()
        self.assertEqual({c.args[0] for c in remove.call_args_list}, keys)

    def test_ui_upload_and_error_messages(self, put, remove):
        self.client.force_login(self.dev)
        url = f'/instances/{self.instance.pk}/documents/upload/'
        self.client.post(url, {'files': [self.file('ok.pdf'), self.file('no.mp3')]})
        self.assertEqual(Document.objects.count(), 1)
        page = self.client.get(f'/instances/{self.instance.pk}/').content.decode()
        self.assertIn('ok.pdf', page)
        self.assertIn('only accepts', page)  # error flashed for the rejected file
        self.client.post(f'/instances/{self.instance.pk}/documents/{Document.objects.get().pk}/delete/')
        self.assertFalse(Document.objects.exists())

    def test_ui_denied_for_end_user_and_other_developer(self, put, remove):
        url = f'/instances/{self.instance.pk}/documents/upload/'
        self.client.force_login(self.end_user)
        self.assertEqual(self.client.post(url, {'files': [self.file('a.pdf')]}).status_code, 403)
        self.client.force_login(self.dev2)
        self.assertEqual(self.client.post(url, {'files': [self.file('a.pdf')]}).status_code, 404)
        self.assertFalse(Document.objects.exists())
