from rest_framework import serializers
from rest_framework.exceptions import NotFound
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.permissions import IsAdmin, IsAdminOrDeveloper

from . import registry, services
from .validation import validate_config


class CatalogView(APIView):
    """Everything the Create Instance wizard needs: file types with their available approaches."""

    permission_classes = [IsAdminOrDeveloper]

    def get(self, request):
        return Response({'file_types': services.build_tree(services.CatalogState())})


class FileTypeListView(APIView):
    permission_classes = [IsAdminOrDeveloper]

    def get(self, request):
        state = services.CatalogState()
        return Response([services.serialize_file_type(s, state) for s in registry.FILE_TYPES.values()])


class ApproachListView(APIView):
    """Available approaches, optionally for one file type (?file_type=pdf)."""

    permission_classes = [IsAdminOrDeveloper]

    def get(self, request):
        state = services.CatalogState()
        file_type = request.query_params.get('file_type')
        if file_type:
            if file_type not in registry.FILE_TYPES:
                raise NotFound('Unknown file type.')
            approaches = state.available_approaches(file_type)
        else:
            approaches = [a for a in registry.APPROACHES.values() if not state.unavailable_reasons(a)]
        return Response([services.serialize_approach(a, state, file_type) for a in approaches])


class ApproachDetailView(APIView):
    permission_classes = [IsAdminOrDeveloper]

    def get(self, request, approach_id):
        approach = registry.APPROACHES.get(approach_id)
        if approach is None:
            raise NotFound('Unknown approach.')
        state = services.CatalogState()
        data = services.serialize_approach(approach, state, request.query_params.get('file_type'))
        data['unavailable_reasons'] = state.unavailable_reasons(approach)
        return Response(data)


class ValidateConfigView(APIView):
    """Check one file-type configuration. Returns the normalised config (defaults filled) or errors."""

    permission_classes = [IsAdminOrDeveloper]

    def post(self, request):
        config, errors = validate_config(request.data if isinstance(request.data, dict) else {})
        if errors:
            return Response({'valid': False, 'errors': errors}, status=400)
        return Response({'valid': True, 'config': config})


class AdminOverviewView(APIView):
    """Admin: every catalog entry with its switch and why an approach is unavailable."""

    permission_classes = [IsAdmin]

    def get(self, request):
        return Response(services.build_admin_overview(services.CatalogState()))


class ToggleSerializer(serializers.Serializer):
    kind = serializers.ChoiceField(choices=list(services.KIND_REGISTRIES))
    key = serializers.CharField()
    enabled = serializers.BooleanField()


class ToggleView(APIView):
    permission_classes = [IsAdmin]

    def put(self, request):
        data = ToggleSerializer(data=request.data)
        data.is_valid(raise_exception=True)
        try:
            services.set_toggle(**data.validated_data)
        except KeyError:
            raise NotFound('Unknown catalog entry.')
        return Response(data.validated_data)

    post = put
