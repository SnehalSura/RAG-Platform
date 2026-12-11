from django.contrib.auth import get_user_model
from django.db.models import ProtectedError
from django.shortcuts import get_object_or_404
from rest_framework import serializers, status, viewsets
from rest_framework.decorators import action
from rest_framework.exceptions import NotFound
from rest_framework.response import Response

from accounts.permissions import IsAdminOrDeveloper
from accounts.roles import display_name, get_role
from catalog.services import CatalogState

from . import services, trino_client
from .models import Instance, InstanceAccess
from .serializers import DatabaseSerializer, InstanceWriteSerializer, serialize_instance

User = get_user_model()


class TestDatabaseSerializer(DatabaseSerializer):
    instance = serializers.IntegerField(required=False, help_text='Reuse this Instance\'s stored password when blank.')


class GrantSerializer(serializers.Serializer):
    user = serializers.IntegerField()


def serialize_grant(grant):
    user = grant.user
    return {'user': user.pk, 'username': display_name(user), 'name': user.get_full_name(), 'email': user.email,
            'role': get_role(user), 'granted_at': grant.created_at}


class InstanceViewSet(viewsets.ViewSet):
    """Admins manage every Instance; Developers manage the ones they own. End Users have no access."""

    permission_classes = [IsAdminOrDeveloper]

    def _queryset(self):
        return services.instance_queryset().manageable_by(self.request.user)

    def _get(self, pk):
        return get_object_or_404(self._queryset(), pk=pk)

    def list(self, request):
        return Response([serialize_instance(i) for i in self._queryset()])

    def retrieve(self, request, pk=None):
        return Response(serialize_instance(self._get(pk)))

    def create(self, request):
        data = InstanceWriteSerializer(data=request.data, context={'state': CatalogState()})
        data.is_valid(raise_exception=True)
        instance = services.save_instance(data.validated_data, owner=request.user)
        return Response(serialize_instance(self._get(instance.pk)), status=status.HTTP_201_CREATED)

    def _update(self, request, pk, partial):
        instance = self._get(pk)
        data = InstanceWriteSerializer(
            data=request.data, partial=partial, context={'state': CatalogState(), 'instance': instance})
        data.is_valid(raise_exception=True)
        services.save_instance(data.validated_data, owner=instance.owner, instance=instance)
        return Response(serialize_instance(self._get(pk)))

    def update(self, request, pk=None):
        return self._update(request, pk, partial=False)

    def partial_update(self, request, pk=None):
        return self._update(request, pk, partial=True)

    def destroy(self, request, pk=None):
        self._get(pk).delete()
        return Response(status=status.HTTP_204_NO_CONTENT)

    # --- Trino ----------------------------------------------------------------------------
    @action(detail=False, methods=['post'], url_path='test-db')
    def test_db(self, request):
        """Check Trino credentials before saving. A blank password reuses the stored one for `instance`."""
        data = TestDatabaseSerializer(data=request.data)
        data.is_valid(raise_exception=True)
        values = dict(data.validated_data)
        instance_id = values.pop('instance', None)
        password = values.pop('password', '')
        if not password and instance_id:
            stored = getattr(self._get(instance_id), 'database_config', None)
            password = stored.password if stored else ''
        return Response(trino_client.test_connection(
            values['host'], values['port'], values['username'], values['catalog'], values['schema'],
            password=password, use_https=values['use_https'],
        ))

    # --- End User access grants -------------------------------------------------------------
    @action(detail=True, methods=['get', 'post'])
    def access(self, request, pk=None):
        instance = self._get(pk)
        if request.method == 'GET':
            grants = instance.access_grants.select_related('user__profile')
            return Response([serialize_grant(g) for g in grants])
        data = GrantSerializer(data=request.data)
        data.is_valid(raise_exception=True)
        user = User.objects.filter(pk=data.validated_data['user']).select_related('profile').first()
        if user is None or get_role(user) not in ('end_user', 'developer'):
            raise serializers.ValidationError({'user': 'Choose an existing End User or Developer.'})
        if user.pk == instance.owner_id:
            raise serializers.ValidationError({'user': 'The owner already has access.'})
        grant = services.grant_access(instance, user, request.user)
        return Response(serialize_grant(grant), status=status.HTTP_201_CREATED)

    @action(detail=True, methods=['delete'], url_path=r'access/(?P<user_id>[0-9]+)')
    def revoke(self, request, pk=None, user_id=None):
        instance = self._get(pk)
        deleted, _ = InstanceAccess.objects.filter(instance=instance, user_id=user_id).delete()
        if not deleted:
            raise NotFound('No such grant.')
        return Response(status=status.HTTP_204_NO_CONTENT)
