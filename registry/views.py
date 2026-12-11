from rest_framework import status, viewsets
from rest_framework.decorators import action
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.response import Response

from accounts.permissions import IsAdmin, IsAdminOrDeveloper
from accounts.roles import get_role

from . import services
from .models import Certificate, ModelEndpoint
from .serializers import CertificateSerializer, InvokeSerializer, ModelEndpointPublicSerializer, ModelEndpointSerializer


class ModelEndpointViewSet(viewsets.ModelViewSet):
    """Admins manage endpoints. Developers get a read-only list of active ones, without secrets."""

    def get_permissions(self):
        read_only = self.action in ('list', 'retrieve')
        return [(IsAdminOrDeveloper if read_only else IsAdmin)()]

    def _is_admin(self):
        return get_role(self.request.user) == 'admin'

    def get_queryset(self):
        qs = ModelEndpoint.objects.prefetch_related('certificates')
        if not self._is_admin():
            qs = qs.filter(is_active=True)
        model_type = self.request.query_params.get('model_type')
        if model_type:
            qs = qs.filter(model_type=model_type)
        return qs

    def get_serializer_class(self):
        return ModelEndpointSerializer if self._is_admin() else ModelEndpointPublicSerializer

    def perform_create(self, serializer):
        serializer.save(created_by=self.request.user)

    def destroy(self, request, *args, **kwargs):
        from instances.services import models_in_use  # avoid a hard import cycle at app load

        endpoint = self.get_object()
        users = models_in_use(endpoint)
        if users:
            return Response({'detail': 'Model is used by Instances: ' + ', '.join(users)}, status=status.HTTP_409_CONFLICT)
        return super().destroy(request, *args, **kwargs)

    @action(detail=True, methods=['post'])
    def toggle(self, request, pk=None):
        endpoint = self.get_object()
        endpoint.is_active = not endpoint.is_active
        endpoint.save(update_fields=['is_active', 'updated_at'])
        return Response(self.get_serializer(endpoint).data)

    @action(detail=True, methods=['post'])
    def test(self, request, pk=None):
        return Response(services.test_connection(self.get_object()))

    @action(detail=True, methods=['post'], parser_classes=[JSONParser, MultiPartParser, FormParser])
    def invoke(self, request, pk=None):
        """Make a real call to the model (chat, embedding or rerank) with a sample prompt.

        VLMs also accept an `image` file (multipart) sent with the prompt.
        """
        endpoint = self.get_object()
        body = InvokeSerializer(data=request.data)
        body.is_valid(raise_exception=True)
        data = body.validated_data
        image = None
        if data.get('image'):
            if not services.supports_image(endpoint):
                return Response({'image': ['Only VLM models accept an image.']}, status=status.HTTP_400_BAD_REQUEST)
            image = (data['image'].content_type, data['image'].read())
        return Response(services.invoke_model(endpoint, data['prompt'], data.get('documents'), image=image))


class CertificateViewSet(viewsets.ModelViewSet):
    """Admin only. PEM contents are write-only."""

    queryset = Certificate.objects.all()
    serializer_class = CertificateSerializer
    permission_classes = [IsAdmin]
    http_method_names = ['get', 'post', 'delete', 'head', 'options']

    def perform_create(self, serializer):
        serializer.save(created_by=self.request.user)
