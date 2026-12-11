from django.test import SimpleTestCase, override_settings
from rest_framework.test import APIClient

from .crypto import decrypt, encrypt


class CryptoTests(SimpleTestCase):
    @override_settings(SECRETS_ALLOW_DERIVED_KEY=True, SECRETS_ENCRYPTION_KEY='')
    def test_roundtrip(self):
        token = encrypt('s3cret')
        self.assertNotIn('s3cret', token)
        self.assertEqual(decrypt(token), 's3cret')

    @override_settings(SECRETS_ALLOW_DERIVED_KEY=False, SECRETS_ENCRYPTION_KEY='')
    def test_missing_key_fails_outside_dev(self):
        with self.assertRaises(RuntimeError):
            encrypt('x')


class HealthTests(SimpleTestCase):
    def test_health_is_public(self):
        response = APIClient().get('/api/v1/health/')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {'status': 'ok'})
