from urllib.parse import urlparse

from cryptography import x509
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from django.core.exceptions import ValidationError


def validate_pem(kind, pem):
    """Raise ValidationError unless `pem` parses as the given certificate kind."""
    data = (pem or '').strip().encode()
    try:
        if kind == 'client_key':
            load_pem_private_key(data, password=None)
        else:
            if not x509.load_pem_x509_certificates(data):
                raise ValueError('empty')
    except (ValueError, TypeError) as exc:
        if kind == 'client_key':
            raise ValidationError('Not a valid unencrypted PEM private key.') from exc
        raise ValidationError('Not a valid PEM certificate.') from exc


def validate_endpoint_url(value):
    """http(s) URL with a host. Unlike URLField this accepts single-label hosts (Docker service names)."""
    parsed = urlparse(value)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValidationError('Enter a valid http(s) URL, e.g. http://vllm:8000/v1')
