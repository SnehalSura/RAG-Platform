import os
import uuid

from django.conf import settings

from catalog import registry

from django.db import transaction

from . import storage
from .models import Document, IngestionJob
from .pipeline import parsers


class UploadError(Exception):
    """A user-facing reason the file was refused."""


def file_type_for(filename):
    """Catalog file type id for a filename, by extension (None if unknown)."""
    extension = os.path.splitext(filename)[1].lower()
    for spec in registry.FILE_TYPES.values():
        if extension in spec.extensions:
            return spec.id
    return None


def accepted_extensions(instance):
    """{file_type: [extensions]} for the file types this Instance is configured to process."""
    configured = instance.file_type_configs.values_list('file_type', flat=True)
    return {ft: list(registry.FILE_TYPES[ft].extensions) for ft in configured if ft in registry.FILE_TYPES}


def upload_document(instance, uploaded_file, user):
    """Validate against the Instance configuration, store in MinIO and record the Document."""
    name = os.path.basename(uploaded_file.name or '')
    if not name:
        raise UploadError('The file has no name.')
    file_type = file_type_for(name)
    accepted = accepted_extensions(instance)
    if file_type is None:
        raise UploadError(f'"{name}": unsupported file format.')
    if file_type not in accepted:
        allowed = ', '.join(registry.FILE_TYPES[t].label for t in accepted) or 'none'
        raise UploadError(
            f'"{name}" ({registry.FILE_TYPES[file_type].label}) is not accepted: this Instance only accepts {allowed}.')
    config = instance.file_type_configs.filter(file_type=file_type).first()
    approach = registry.APPROACHES.get(config.approach_id) if config else None
    if approach is not None and not approach.implemented:
        raise UploadError(f'"{name}": the "{approach.name}" approach for {registry.FILE_TYPES[file_type].label} '
                          'files is not available yet. Edit the Instance and choose another approach.')
    reason = parsers.unreadable_reason(file_type, name, approach.id if approach else None)
    if reason:
        raise UploadError(f'"{name}": {reason}')
    limit = settings.MAX_UPLOAD_MB * 1024 * 1024
    if uploaded_file.size > limit:
        raise UploadError(f'"{name}" is larger than {settings.MAX_UPLOAD_MB} MB.')
    if uploaded_file.size == 0:
        raise UploadError(f'"{name}" is empty.')

    object_key = f'instances/{instance.pk}/{uuid.uuid4().hex}/{name}'
    try:
        storage.put_file(object_key, uploaded_file, uploaded_file.size, uploaded_file.content_type)
    except Exception as exc:  # network / credentials / bucket problems must surface to the uploader
        raise UploadError(f'Storage error while saving "{name}": {exc}') from exc
    document = Document.objects.create(
        instance=instance, file_type=file_type, original_name=name, object_key=object_key,
        size=uploaded_file.size, content_type=uploaded_file.content_type or '', uploaded_by=user,
    )
    queue_processing(document)
    return document


def queue_processing(document):
    """Create a job and hand it to the Celery worker once the transaction commits."""
    from .tasks import process_job

    job = IngestionJob.objects.create(document=document)
    document.status, document.error = Document.Status.UPLOADED, ''
    document.save(update_fields=['status', 'error'])

    def enqueue():
        result = process_job.delay(job.pk)
        IngestionJob.objects.filter(pk=job.pk).update(celery_task_id=result.id or '')

    transaction.on_commit(enqueue)
    return job

