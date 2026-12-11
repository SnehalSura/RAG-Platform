from django.conf import settings
from django.db import models


class Role(models.TextChoices):
    ADMIN = 'admin', 'Admin'
    DEVELOPER = 'developer', 'Developer / Data Scientist'
    END_USER = 'end_user', 'End User'


class UserProfile(models.Model):
    """Platform role of a user, synced from Keycloak realm roles on every login / API call."""

    user = models.OneToOneField(settings.AUTH_USER_MODEL, on_delete=models.CASCADE, related_name='profile')
    keycloak_sub = models.CharField(max_length=64, unique=True)
    role = models.CharField(max_length=20, choices=Role.choices, blank=True, default='')
    preferred_username = models.CharField(
        max_length=150, blank=True, default='', help_text='Human-readable login name from Keycloak.')
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self):
        return f'{self.user.username} ({self.role or "no role"})'
