from django.core.exceptions import ValidationError as DjangoValidationError
from rest_framework import serializers

from .models import Certificate, ModelEndpoint
from .validators import validate_pem


class CertificateSerializer(serializers.ModelSerializer):
    pem = serializers.CharField(write_only=True, style={'base_template': 'textarea.html'})

    class Meta:
        model = Certificate
        fields = ['id', 'name', 'kind', 'pem', 'created_at']
        read_only_fields = ['id', 'created_at']

    def validate(self, attrs):
        try:
            validate_pem(attrs['kind'], attrs['pem'])
        except DjangoValidationError as exc:
            raise serializers.ValidationError({'pem': exc.messages})
        return attrs


class ModelEndpointSerializer(serializers.ModelSerializer):
    """Full view for Admins. `api_key` is write-only; send '' to clear it."""

    api_key = serializers.CharField(write_only=True, required=False, allow_blank=True)
    has_api_key = serializers.SerializerMethodField()
    certificates = serializers.PrimaryKeyRelatedField(many=True, queryset=Certificate.objects.all(), required=False)

    class Meta:
        model = ModelEndpoint
        fields = [
            'id', 'name', 'model_type', 'provider', 'model_id', 'endpoint_url', 'api_key', 'has_api_key',
            'verify_ssl', 'certificates', 'config', 'is_active', 'created_at', 'updated_at',
        ]
        read_only_fields = ['id', 'created_at', 'updated_at']

    def get_has_api_key(self, obj) -> bool:
        return bool(obj.api_key)

    def validate_config(self, value):
        if not isinstance(value, dict):
            raise serializers.ValidationError('Config must be a JSON object.')
        return value


class ModelEndpointPublicSerializer(serializers.ModelSerializer):
    """What Developers see when picking models: no URL, key, certificates or config."""

    class Meta:
        model = ModelEndpoint
        fields = ['id', 'name', 'model_type', 'provider', 'model_id', 'is_active']
        read_only_fields = fields


class InvokeSerializer(serializers.Serializer):
    prompt = serializers.CharField(max_length=4000)
    image = serializers.FileField(required=False, help_text='VLMs only. PNG, JPEG, WebP or GIF, up to 8 MB.')
    documents = serializers.ListField(child=serializers.CharField(), required=False, help_text='Rerankers only.')

    def validate_image(self, upload):
        from . import services

        if upload.content_type not in services.IMAGE_TYPES:
            raise serializers.ValidationError('Upload a PNG, JPEG, WebP or GIF image.')
        if upload.size > services.MAX_IMAGE_BYTES:
            raise serializers.ValidationError('The image is larger than 8 MB.')
        return upload
