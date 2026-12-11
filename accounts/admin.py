from django.contrib import admin

from .models import UserProfile


@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ('user', 'role', 'keycloak_sub', 'updated_at')
    list_filter = ('role',)
    search_fields = ('user__username', 'user__email', 'keycloak_sub')
    readonly_fields = ('updated_at',)
