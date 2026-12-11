from django.conf import settings
from django.db import models

from core.fields import EncryptedTextField

from .validators import validate_endpoint_url


class Certificate(models.Model):
    """TLS material an endpoint needs (custom CA, or client cert + key for mTLS). Stored encrypted."""

    class Kind(models.TextChoices):
        CA = 'ca', 'CA certificate (trust bundle)'
        CLIENT_CERT = 'client_cert', 'Client certificate'
        CLIENT_KEY = 'client_key', 'Client private key'

    name = models.CharField(max_length=120, unique=True)
    kind = models.CharField(max_length=20, choices=Kind.choices)
    pem = EncryptedTextField()
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL, related_name='+'
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['name']

    def __str__(self):
        return f'{self.name} ({self.get_kind_display()})'


class ModelEndpoint(models.Model):
    """Admin-registered model/service endpoint, selectable when configuring RAG approaches."""

    class ModelType(models.TextChoices):
        EMBEDDING = 'embedding', 'Embedding'
        LLM = 'llm', 'LLM'
        VLM = 'vlm', 'VLM'
        RERANKER = 'reranker', 'Reranker'
        STT = 'stt', 'Speech-to-text'
        DIARIZATION = 'diarization', 'Speaker diarization'
        COLPALI = 'colpali', 'ColPali'
        MINERU = 'mineru', 'MinerU'
        TTS = 'tts', 'Text-to-speech'
        CLIP = 'clip', 'CLIP'
        OTHER = 'other', 'Other'

    class Provider(models.TextChoices):
        OPENAI_COMPATIBLE = 'openai_compatible', 'OpenAI-compatible'
        OTHER = 'other', 'Other'

    name = models.CharField(max_length=120, unique=True, help_text='Display name shown in pickers.')
    model_type = models.CharField(max_length=20, choices=ModelType.choices)
    provider = models.CharField(max_length=30, choices=Provider.choices, default=Provider.OPENAI_COMPATIBLE)
    model_id = models.CharField(
        max_length=200, blank=True, help_text='Model identifier sent to the endpoint (e.g. "gpt-4o", "bge-m3").'
    )
    endpoint_url = models.CharField(
        max_length=500, validators=[validate_endpoint_url], help_text='Base URL, e.g. http://vllm:8000/v1'
    )
    api_key = EncryptedTextField(blank=True, default='')
    verify_ssl = models.BooleanField(default=True)
    certificates = models.ManyToManyField(Certificate, blank=True, related_name='endpoints')
    config = models.JSONField(default=dict, blank=True, help_text='Model-specific settings (dimension, timeout, ...).')
    is_active = models.BooleanField(default=True)
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL, related_name='+'
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['model_type', 'name']

    def __str__(self):
        return f'{self.name} [{self.model_type}]'
