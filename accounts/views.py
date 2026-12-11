from django.contrib.auth import get_user_model
from django.db.models import Q
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import Role
from .permissions import IsAdminOrDeveloper, IsPlatformUser
from .roles import display_name, get_role

User = get_user_model()


class MeView(APIView):
    """Identity and platform role of the authenticated user."""

    permission_classes = [IsPlatformUser]

    def get(self, request):
        user = request.user
        claims = request.auth if isinstance(request.auth, dict) else {}
        return Response({
            'id': claims.get('sub', user.username),
            'username': claims.get('preferred_username', user.username),
            'email': claims.get('email', user.email),
            'name': claims.get('name', user.get_full_name()),
            'role': get_role(user),
        })


class UserListView(APIView):
    """Directory for pickers (e.g. granting Instance access). Only users who have signed in and hold a role."""

    permission_classes = [IsAdminOrDeveloper]
    LIMIT = 50

    def get(self, request):
        users = User.objects.select_related('profile').exclude(profile__role='').filter(profile__isnull=False)
        role = request.query_params.get('role')
        if role in Role.values:
            users = users.filter(profile__role=role)
        query = (request.query_params.get('q') or '').strip()
        if query:
            users = users.filter(Q(username__icontains=query) | Q(profile__preferred_username__icontains=query)
                                 | Q(email__icontains=query)
                                 | Q(first_name__icontains=query) | Q(last_name__icontains=query))
        return Response([
            {'id': u.pk, 'username': display_name(u), 'name': u.get_full_name(), 'email': u.email,
             'role': u.profile.role}
            for u in users.order_by('username')[:self.LIMIT]
        ])
