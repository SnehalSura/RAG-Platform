import base64
import hashlib

from cryptography.fernet import Fernet
from django.conf import settings


def _fernet():
    key = settings.SECRETS_ENCRYPTION_KEY
    if not key:
        if not settings.SECRETS_ALLOW_DERIVED_KEY:
            raise RuntimeError('SECRETS_ENCRYPTION_KEY must be set outside local development.')
        # Dev-only fallback so local setup works without extra config.
        key = base64.urlsafe_b64encode(hashlib.sha256(settings.SECRET_KEY.encode()).digest()).decode()
    return Fernet(key.encode() if isinstance(key, str) else key)


def encrypt(plaintext):
    return _fernet().encrypt(plaintext.encode()).decode()


def decrypt(token):
    return _fernet().decrypt(token.encode()).decode()
