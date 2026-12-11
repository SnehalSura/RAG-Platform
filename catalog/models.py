from django.db import models


class CatalogToggle(models.Model):
    """Admin on/off switch for a catalog entry. Only overrides are stored: no row means enabled."""

    class Kind(models.TextChoices):
        FILE_TYPE = 'file_type', 'File type'
        APPROACH = 'approach', 'Approach'
        CHUNKER = 'chunker', 'Chunking strategy'
        RETRIEVAL = 'retrieval', 'Retrieval strategy'

    kind = models.CharField(max_length=20, choices=Kind.choices)
    key = models.CharField(max_length=60)
    enabled = models.BooleanField(default=False)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        constraints = [models.UniqueConstraint(fields=['kind', 'key'], name='unique_catalog_toggle')]
        ordering = ['kind', 'key']

    def __str__(self):
        return f'{self.kind}:{self.key} = {"on" if self.enabled else "off"}'
