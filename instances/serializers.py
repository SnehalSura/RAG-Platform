from rest_framework import serializers

from accounts.roles import display_name
from catalog.services import CatalogState
from catalog.validation import validate_config

from .models import Instance


class DatabaseSerializer(serializers.Serializer):
    host = serializers.CharField(max_length=255)
    port = serializers.IntegerField(min_value=1, max_value=65535, default=8080)
    catalog = serializers.CharField(max_length=120)
    schema = serializers.CharField(max_length=120)
    username = serializers.CharField(max_length=120)
    password = serializers.CharField(required=False, allow_blank=True, write_only=True, trim_whitespace=False)
    use_https = serializers.BooleanField(default=False)


class InstanceWriteSerializer(serializers.Serializer):
    """Validates a whole Instance at once, including every file-type configuration."""

    name = serializers.CharField(max_length=120)
    description = serializers.CharField(required=False, allow_blank=True)
    llm = serializers.IntegerField()
    file_types = serializers.ListField(child=serializers.DictField(), required=False)
    database = DatabaseSerializer(required=False, allow_null=True)

    def validate_name(self, value):
        value = value.strip()
        clash = Instance.objects.filter(name__iexact=value)
        if self.context.get('instance'):
            clash = clash.exclude(pk=self.context['instance'].pk)
        if clash.exists():
            raise serializers.ValidationError('An Instance with this name already exists.')
        return value

    def validate(self, attrs):
        state = self.context.get('state') or CatalogState()
        errors = {}

        if 'llm' in attrs:
            llm = state.models_by_id.get(attrs['llm'])
            if llm is None or llm.model_type != 'llm':
                errors['llm'] = 'Select an active LLM model.'

        if 'file_types' in attrs:
            configs, seen = [], set()
            for position, raw in enumerate(attrs['file_types']):
                file_type = raw.get('file_type') or f'#{position + 1}'
                if file_type in seen:
                    errors[f'file_types.{file_type}'] = 'This file type is configured twice.'
                    continue
                seen.add(file_type)
                config, config_errors = validate_config(raw, state)
                for path, message in config_errors.items():
                    errors[f'file_types.{file_type}.{path}'] = message
                if config:
                    configs.append(config)
            attrs['file_type_configs'] = configs

        existing = self.context.get('instance')
        if 'file_types' in attrs:
            has_file_types = bool(attrs['file_type_configs'])
        else:
            has_file_types = bool(existing and existing.file_type_configs.exists())
        if 'database' in attrs:
            has_database = bool(attrs['database'])
        else:
            has_database = bool(existing and existing.has_database)
        if not errors and not (has_file_types or has_database):
            errors['file_types'] = 'Select at least one file type, or enable Database Configuration.'

        if errors:
            raise serializers.ValidationError(errors)
        return attrs


def serialize_instance(instance):
    """Plain dict for API and UI. Never includes the database password."""
    configs = []
    for config in instance.file_type_configs.all():
        configs.append({
            'file_type': config.file_type,
            'approach_id': config.approach_id,
            'options': config.options,
            'chunking': config.chunking,
            'retrieval': config.retrieval,
            'reranking': config.reranking,
            'models': {b.role: {'id': b.model_endpoint_id, 'name': b.model_endpoint.name} for b in config.bindings.all()},
        })
    database = None
    if instance.has_database:
        db = instance.database_config
        database = {'host': db.host, 'port': db.port, 'catalog': db.catalog, 'schema': db.schema,
                    'username': db.username, 'use_https': db.use_https, 'has_password': bool(db.password)}
    return {
        'id': instance.pk,
        'name': instance.name,
        'description': instance.description,
        'owner': {'id': instance.owner_id, 'username': display_name(instance.owner)},
        'llm': {'id': instance.llm_id, 'name': instance.llm.name},
        'file_types': configs,
        'database': database,
        'created_at': instance.created_at,
        'updated_at': instance.updated_at,
    }
