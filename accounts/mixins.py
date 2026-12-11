from django.contrib.auth.mixins import AccessMixin
from django.core.exceptions import PermissionDenied

from .roles import get_role


class RoleRequiredMixin(AccessMixin):
    """Class-based-view guard for the template UI: anonymous -> login, wrong role -> 403."""

    allowed_roles = ()

    def dispatch(self, request, *args, **kwargs):
        if not request.user.is_authenticated:
            return self.handle_no_permission()
        if get_role(request.user) not in self.allowed_roles:
            raise PermissionDenied
        return super().dispatch(request, *args, **kwargs)


class AdminRequiredMixin(RoleRequiredMixin):
    allowed_roles = ('admin',)
