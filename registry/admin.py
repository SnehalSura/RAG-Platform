from django.contrib import admin

from .models import Certificate, ModelEndpoint


@admin.register(Certificate)
class CertificateAdmin(admin.ModelAdmin):
    list_display = ('name', 'kind', 'created_by', 'created_at')
    list_filter = ('kind',)
    search_fields = ('name',)
    exclude = ('pem',)  # never display stored key material
    readonly_fields = ('created_by', 'created_at')


@admin.register(ModelEndpoint)
class ModelEndpointAdmin(admin.ModelAdmin):
    list_display = ('name', 'model_type', 'provider', 'model_id', 'endpoint_url', 'has_api_key', 'is_active')
    list_filter = ('model_type', 'provider', 'is_active')
    search_fields = ('name', 'model_id', 'endpoint_url')
    filter_horizontal = ('certificates',)
    exclude = ('api_key',)  # secret: set via the Models page or API
    readonly_fields = ('created_by', 'created_at', 'updated_at')

    @admin.display(boolean=True, description='API key set')
    def has_api_key(self, obj):
        return bool(obj.api_key)
