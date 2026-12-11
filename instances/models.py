from django.conf import settings
from django.db import models
from django.db.models.functions import Lower

from core.fields import EncryptedTextField


class InstanceQuerySet(models.QuerySet):
    def manageable_by(self, user):
        """Instances the user may configure: Admin = all, Developer = their own, anyone else = none."""
        from accounts.roles import get_role

        role = get_role(user)
        if role == 'admin':
            return self
        if role == 'developer':
            return self.filter(owner=user)
        return self.none()


    def chat_accessible_to(self, user):
        """Instances the user may chat with: Admin = all, Developer = own + granted, End User = granted only."""
        from accounts.roles import get_role

        role = get_role(user)
        if role == 'admin':
            return self
        if role == 'developer':
            return self.filter(models.Q(owner=user) | models.Q(access_grants__user=user)).distinct()
        if role == 'end_user':
            return self.filter(access_grants__user=user).distinct()
        return self.none()


class Instance(models.Model):
    """Isolated RAG workspace: which file types it accepts, how each is processed, optional DB access."""

    name = models.CharField(max_length=120)
    description = models.TextField(blank=True)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name='instances')
    llm = models.ForeignKey(
        'registry.ModelEndpoint', on_delete=models.PROTECT, related_name='+',
        help_text='Admin-registered LLM used to write answers.',
    )
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    objects = InstanceQuerySet.as_manager()

    class Meta:
        ordering = ['name']
        constraints = [models.UniqueConstraint(Lower('name'), name='unique_instance_name_ci')]

    def __str__(self):
        return self.name

    @property
    def has_database(self):
        return hasattr(self, 'database_config')


class InstanceFileTypeConfig(models.Model):
    """How one file type is processed inside an Instance (validated against the catalog on save)."""

    instance = models.ForeignKey(Instance, on_delete=models.CASCADE, related_name='file_type_configs')
    file_type = models.CharField(max_length=30)
    approach_id = models.CharField(max_length=60)
    options = models.JSONField(default=dict, blank=True)
    chunking = models.JSONField(null=True, blank=True)  # {"strategy": ..., "params": {...}}
    retrieval = models.JSONField(null=True, blank=True)
    reranking = models.JSONField(null=True, blank=True)  # {"params": {...}}

    class Meta:
        ordering = ['file_type']
        constraints = [models.UniqueConstraint(fields=['instance', 'file_type'], name='unique_filetype_per_instance')]

    def __str__(self):
        return f'{self.instance} / {self.file_type} -> {self.approach_id}'


class ConfigModelBinding(models.Model):
    """Which registered model fills a role (embedding, reranker, vlm, ...) in a file-type config."""

    config = models.ForeignKey(InstanceFileTypeConfig, on_delete=models.CASCADE, related_name='bindings')
    role = models.CharField(max_length=40)
    # PROTECT: a model that an Instance depends on cannot be deleted from the registry.
    model_endpoint = models.ForeignKey('registry.ModelEndpoint', on_delete=models.PROTECT, related_name='+')

    class Meta:
        ordering = ['role']
        constraints = [models.UniqueConstraint(fields=['config', 'role'], name='unique_role_per_config')]

    def __str__(self):
        return f'{self.config}: {self.role} = {self.model_endpoint}'


class InstanceDatabaseConfig(models.Model):
    """Trino connection used by the DB Agent. Exists only when Database Configuration is enabled."""

    instance = models.OneToOneField(Instance, on_delete=models.CASCADE, related_name='database_config')
    host = models.CharField(max_length=255)
    port = models.PositiveIntegerField(default=8080)
    catalog = models.CharField(max_length=120)
    schema = models.CharField(max_length=120)
    username = models.CharField(max_length=120)
    password = EncryptedTextField(blank=True, default='')
    use_https = models.BooleanField(default=False, help_text='Trino requires HTTPS when a password is used.')

    def __str__(self):
        return f'{self.instance}: {self.username}@{self.host}:{self.port}'


class InstanceAccess(models.Model):
    """Explicit grant letting a user (typically an End User) chat with an Instance."""

    instance = models.ForeignKey(Instance, on_delete=models.CASCADE, related_name='access_grants')
    user = models.ForeignKey(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='instance_grants')
    granted_by = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL, related_name='+'
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['user__username']
        constraints = [models.UniqueConstraint(fields=['instance', 'user'], name='unique_instance_grant')]

    def __str__(self):
        return f'{self.user} -> {self.instance}'
