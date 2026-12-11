import logging

from django.db.models.signals import post_delete, pre_delete
from django.dispatch import receiver

from instances.models import Instance

from . import storage, vectorstore
from .models import Document

logger = logging.getLogger(__name__)


@receiver(post_delete, sender=Document)
def remove_stored_file(sender, instance, **kwargs):
    """Remove the file and its vectors. Also fires when an Instance is deleted and its documents cascade."""
    storage.remove_file(instance.object_key)
    if instance.chunk_count:
        try:
            vectorstore.delete_document(vectorstore.collection_name(instance.instance_id, instance.file_type), instance.pk)
            storage.remove_prefix(f'instances/{instance.instance_id}/pages/{instance.pk}/')
        except Exception:  # Milvus being down must not block deleting a document
            logger.exception('Could not remove vectors of document %s', instance.pk)


@receiver(pre_delete, sender=Instance)
def drop_instance_vectors(sender, instance, **kwargs):
    if Document.objects.filter(instance=instance, chunk_count__gt=0).exists():
        try:
            vectorstore.drop_instance_collections(instance.pk)
        except Exception:
            logger.exception('Could not drop collections of instance %s', instance.pk)
