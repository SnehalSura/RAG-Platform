from django.db import transaction

from registry.models import ModelEndpoint

from .models import (
    ConfigModelBinding, Instance, InstanceAccess, InstanceDatabaseConfig, InstanceFileTypeConfig,
)


def instance_queryset():
    return (Instance.objects.select_related('owner', 'llm', 'database_config')
            .prefetch_related('file_type_configs__bindings__model_endpoint'))


@transaction.atomic
def save_instance(validated, owner, instance=None):
    """Create or update an Instance from serializer-validated data. File types are replaced as a set."""
    if instance is None:
        instance = Instance(owner=owner)
    for field in ('name', 'description'):
        if field in validated:
            setattr(instance, field, validated[field])
    if 'llm' in validated:
        instance.llm_id = validated['llm']
    instance.save()

    if 'file_type_configs' in validated:
        instance.file_type_configs.all().delete()
        for config in validated['file_type_configs']:
            row = InstanceFileTypeConfig.objects.create(
                instance=instance, file_type=config['file_type'], approach_id=config['approach_id'],
                options=config['options'], chunking=config['chunking'], retrieval=config['retrieval'],
                reranking=config['reranking'],
            )
            for role, model_id in config['models'].items():
                ConfigModelBinding.objects.create(config=row, role=role, model_endpoint_id=model_id)

    if 'database' in validated:
        _save_database(instance, validated['database'])
    return instance


def _save_database(instance, data):
    if not data:
        InstanceDatabaseConfig.objects.filter(instance=instance).delete()
        return
    existing = InstanceDatabaseConfig.objects.filter(instance=instance).first()
    password = data.get('password')
    if password is None or (password == '' and existing):
        password = existing.password if existing else ''  # blank = keep the stored password
    InstanceDatabaseConfig.objects.update_or_create(instance=instance, defaults={
        'host': data['host'], 'port': data['port'], 'catalog': data['catalog'], 'schema': data['schema'],
        'username': data['username'], 'use_https': data['use_https'], 'password': password,
    })


def grant_access(instance, user, granted_by):
    grant, _ = InstanceAccess.objects.get_or_create(instance=instance, user=user, defaults={'granted_by': granted_by})
    return grant


def models_in_use(endpoint: ModelEndpoint):
    """Names of Instances that depend on a model, either as the LLM or in a file-type binding."""
    names = set(Instance.objects.filter(llm=endpoint).values_list('name', flat=True))
    names |= set(ConfigModelBinding.objects.filter(model_endpoint=endpoint)
                 .values_list('config__instance__name', flat=True))
    return sorted(names)
