from .models import Role, UserProfile

# Highest privilege first. A user holding several Keycloak roles gets the first match.
_PRIORITY = (Role.ADMIN, Role.DEVELOPER, Role.END_USER)


def resolve_role(keycloak_roles):
    """Map Keycloak role names to one platform role ('' when none match)."""
    held = set(keycloak_roles)
    for role in _PRIORITY:
        if role.value in held:
            return role.value
    return ''


def sync_profile(user, keycloak_roles, preferred_username=''):
    """Create/update the user's profile from token data. Admins also get Django admin access."""
    role = resolve_role(keycloak_roles)
    profile, created = UserProfile.objects.get_or_create(
        user=user,
        defaults={'keycloak_sub': user.username, 'role': role, 'preferred_username': preferred_username},
    )
    changed = []
    if not created and profile.role != role:
        profile.role = role
        changed.append('role')
    if not created and preferred_username and profile.preferred_username != preferred_username:
        profile.preferred_username = preferred_username
        changed.append('preferred_username')
    if changed:
        profile.save(update_fields=changed + ['updated_at'])

    is_admin = role == Role.ADMIN
    if user.is_staff != is_admin or user.is_superuser != is_admin:
        user.is_staff = user.is_superuser = is_admin
        user.save(update_fields=['is_staff', 'is_superuser'])
    return profile


def display_name(user):
    """Readable label for a user. Local usernames are Keycloak UUIDs, so prefer the real login name."""
    profile = getattr(user, 'profile', None)
    return (profile.preferred_username if profile else '') or user.get_full_name() or user.email or user.username


def get_role(user):
    """Platform role of an authenticated user ('' if none / no profile)."""
    profile = getattr(user, 'profile', None)
    return profile.role if profile else ''
