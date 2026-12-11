from rest_framework.permissions import BasePermission

from .models import Role
from .roles import get_role


class _RolePermission(BasePermission):
    allowed_roles = ()

    def has_permission(self, request, view):
        user = request.user
        return bool(user and user.is_authenticated and get_role(user) in self.allowed_roles)


class IsAdmin(_RolePermission):
    allowed_roles = (Role.ADMIN,)


class IsAdminOrDeveloper(_RolePermission):
    allowed_roles = (Role.ADMIN, Role.DEVELOPER)


class IsPlatformUser(_RolePermission):
    """Any user holding a recognised platform role (admin, developer or end user)."""

    allowed_roles = (Role.ADMIN, Role.DEVELOPER, Role.END_USER)
