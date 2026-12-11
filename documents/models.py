from django.conf import settings
from django.db import models


class Document(models.Model):
    """A file uploaded to an Instance. The bytes live in MinIO under `object_key`."""

    class Status(models.TextChoices):
        UPLOADED = 'uploaded', 'Queued'
        PROCESSING = 'processing', 'Processing'
        READY = 'ready', 'Ready'
        FAILED = 'failed', 'Failed'

    instance = models.ForeignKey('instances.Instance', on_delete=models.CASCADE, related_name='documents')
    file_type = models.CharField(max_length=30)
    original_name = models.CharField(max_length=255)
    object_key = models.CharField(max_length=500, unique=True)
    size = models.BigIntegerField()
    content_type = models.CharField(max_length=150, blank=True)
    status = models.CharField(max_length=20, choices=Status.choices, default=Status.UPLOADED)
    error = models.TextField(blank=True)
    chunk_count = models.PositiveIntegerField(default=0)
    uploaded_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL, related_name='+'
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'{self.instance}: {self.original_name}'


class Chunk(models.Model):
    """A searchable piece of a Document. Text lives here; the vector lives in Milvus keyed by this id."""

    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name='chunks')
    index = models.PositiveIntegerField()
    text = models.TextField()
    # Larger surrounding text (hierarchical chunking). Used as answer context when set.
    context_text = models.TextField(blank=True)
    metadata = models.JSONField(default=dict, blank=True)  # page, sheet, rows, ...
    collection = models.CharField(max_length=120)

    class Meta:
        ordering = ['document_id', 'index']
        indexes = [models.Index(fields=['document', 'index'])]

    def __str__(self):
        return f'{self.document_id}#{self.index}'


class IngestionJob(models.Model):
    """One processing run of a Document through its file type's configured pipeline."""

    class Status(models.TextChoices):
        PENDING = 'pending', 'Pending'
        RUNNING = 'running', 'Running'
        SUCCEEDED = 'succeeded', 'Succeeded'
        FAILED = 'failed', 'Failed'

    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name='jobs')
    status = models.CharField(max_length=12, choices=Status.choices, default=Status.PENDING)
    stage = models.CharField(max_length=20, blank=True)  # parse | chunk | embed | index
    progress = models.PositiveSmallIntegerField(default=0)  # 0-100
    error = models.TextField(blank=True)
    chunk_count = models.PositiveIntegerField(default=0)
    # Configuration used for this run, so later Instance edits never change what history says happened.
    config_snapshot = models.JSONField(default=dict, blank=True)
    celery_task_id = models.CharField(max_length=64, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'Job {self.pk} for document {self.document_id}: {self.status}'
