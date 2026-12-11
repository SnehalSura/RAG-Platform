from django.contrib import admin

from .models import ConfigModelBinding, Instance, InstanceAccess, InstanceDatabaseConfig, InstanceFileTypeConfig


class FileTypeConfigInline(admin.TabularInline):
    model = InstanceFileTypeConfig
    extra = 0
    show_change_link = True


class AccessInline(admin.TabularInline):
    model = InstanceAccess
    extra = 0
    readonly_fields = ('granted_by', 'created_at')


class DatabaseConfigInline(admin.StackedInline):
    model = InstanceDatabaseConfig
    extra = 0
    exclude = ('password',)  # secret


@admin.register(Instance)
class InstanceAdmin(admin.ModelAdmin):
    list_display = ('name', 'owner', 'llm', 'has_database', 'created_at')
    list_filter = ('owner',)
    search_fields = ('name', 'owner__username')
    inlines = [FileTypeConfigInline, DatabaseConfigInline, AccessInline]

    @admin.display(boolean=True, description='DB config')
    def has_database(self, obj):
        return obj.has_database


class BindingInline(admin.TabularInline):
    model = ConfigModelBinding
    extra = 0


@admin.register(InstanceFileTypeConfig)
class InstanceFileTypeConfigAdmin(admin.ModelAdmin):
    list_display = ('instance', 'file_type', 'approach_id')
    list_filter = ('file_type', 'approach_id')
    search_fields = ('instance__name',)
    inlines = [BindingInline]


@admin.register(ConfigModelBinding)
class ConfigModelBindingAdmin(admin.ModelAdmin):
    list_display = ('config', 'role', 'model_endpoint')
    list_filter = ('role',)


@admin.register(InstanceDatabaseConfig)
class InstanceDatabaseConfigAdmin(admin.ModelAdmin):
    list_display = ('instance', 'host', 'port', 'catalog', 'schema', 'username', 'use_https')
    exclude = ('password',)


@admin.register(InstanceAccess)
class InstanceAccessAdmin(admin.ModelAdmin):
    list_display = ('instance', 'user', 'granted_by', 'created_at')
    list_filter = ('instance',)
    search_fields = ('user__username', 'instance__name')
