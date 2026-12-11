from django.contrib import admin

from .models import CatalogToggle


@admin.register(CatalogToggle)
class CatalogToggleAdmin(admin.ModelAdmin):
    list_display = ('kind', 'key', 'enabled', 'updated_at')
    list_filter = ('kind', 'enabled')
    search_fields = ('key',)
