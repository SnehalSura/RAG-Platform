"""MinIO access for uploaded files and processing artifacts."""
from django.conf import settings
from minio import Minio
from minio.error import S3Error

_client = None
_bucket_ready = False


def get_client():
    global _client
    if _client is None:
        _client = Minio(
            settings.MINIO_ENDPOINT, access_key=settings.MINIO_ACCESS_KEY,
            secret_key=settings.MINIO_SECRET_KEY, secure=settings.MINIO_SECURE,
        )
    return _client


def ensure_bucket():
    global _bucket_ready
    if not _bucket_ready:
        client = get_client()
        if not client.bucket_exists(settings.MINIO_BUCKET):
            client.make_bucket(settings.MINIO_BUCKET)
        _bucket_ready = True


def put_file(object_key, file_obj, size, content_type):
    ensure_bucket()
    get_client().put_object(
        settings.MINIO_BUCKET, object_key, file_obj, length=size,
        content_type=content_type or 'application/octet-stream',
    )


def remove_file(object_key):
    """Best effort: a missing object is not an error."""
    try:
        get_client().remove_object(settings.MINIO_BUCKET, object_key)
    except S3Error:
        pass


def get_bytes(object_key):
    """Download an object fully into memory (uploads are capped by MAX_UPLOAD_MB)."""
    response = get_client().get_object(settings.MINIO_BUCKET, object_key)
    try:
        return response.read()
    finally:
        response.close()
        response.release_conn()


def put_bytes(object_key, data, content_type='application/octet-stream'):
    import io as _io

    ensure_bucket()
    get_client().put_object(settings.MINIO_BUCKET, object_key, _io.BytesIO(data), length=len(data), content_type=content_type)


def presigned_url(object_key, expires_seconds=3600):
    """A time-limited download link on MINIO_PUBLIC_ENDPOINT, for services that fetch files themselves."""
    from datetime import timedelta

    client = Minio(
        settings.MINIO_PUBLIC_ENDPOINT, access_key=settings.MINIO_ACCESS_KEY,
        secret_key=settings.MINIO_SECRET_KEY, secure=settings.MINIO_SECURE, region='us-east-1',  # region set: no network call
    )
    return client.presigned_get_object(settings.MINIO_BUCKET, object_key, expires=timedelta(seconds=expires_seconds))


def remove_prefix(prefix):
    """Delete every object under a key prefix (best effort)."""
    client = get_client()
    try:
        for obj in list(client.list_objects(settings.MINIO_BUCKET, prefix=prefix, recursive=True)):
            client.remove_object(settings.MINIO_BUCKET, obj.object_name)
    except S3Error:
        pass
