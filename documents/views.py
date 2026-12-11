from django.http import Http404, HttpResponse
from django.shortcuts import get_object_or_404
from rest_framework import status
from rest_framework.parsers import FormParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.permissions import IsAdminOrDeveloper, IsPlatformUser
from accounts.roles import display_name
from instances.models import Instance

from . import services, storage
from .models import Chunk, Document, IngestionJob


def serialize_document(document):
    return {
        'id': document.pk, 'instance': document.instance_id, 'file_type': document.file_type,
        'name': document.original_name, 'size': document.size, 'status': document.status, 'chunk_count': document.chunk_count,
        'error': document.error, 'uploaded_by': display_name(document.uploaded_by) if document.uploaded_by else None,
        'created_at': document.created_at,
    }


def manageable_instance(request, pk):
    return get_object_or_404(Instance.objects.manageable_by(request.user), pk=pk)


class InstanceDocumentsView(APIView):
    """List or upload documents. Admins: any Instance. Developers: their own."""

    permission_classes = [IsAdminOrDeveloper]
    parser_classes = [MultiPartParser, FormParser]

    def get(self, request, pk):
        instance = manageable_instance(request, pk)
        return Response([serialize_document(d) for d in instance.documents.select_related('uploaded_by')])

    def post(self, request, pk):
        instance = manageable_instance(request, pk)
        files = request.FILES.getlist('files') or request.FILES.getlist('file')
        if not files:
            return Response({'detail': 'Attach at least one file (form field "files").'},
                            status=status.HTTP_400_BAD_REQUEST)
        uploaded, errors = [], []
        for file in files:
            try:
                uploaded.append(serialize_document(services.upload_document(instance, file, request.user)))
            except services.UploadError as exc:
                errors.append(str(exc))
        return Response({'uploaded': uploaded, 'errors': errors},
                        status=status.HTTP_201_CREATED if uploaded else status.HTTP_400_BAD_REQUEST)


def serialize_job(job):
    return {
        'id': job.pk, 'document': job.document_id, 'status': job.status, 'stage': job.stage, 'progress': job.progress,
        'error': job.error, 'chunk_count': job.chunk_count, 'created_at': job.created_at,
        'started_at': job.started_at, 'finished_at': job.finished_at,
    }


class DocumentDetailView(APIView):
    permission_classes = [IsAdminOrDeveloper]

    def _get(self, request, pk):
        return get_object_or_404(
            Document.objects.filter(instance__in=Instance.objects.manageable_by(request.user)), pk=pk)

    def get(self, request, pk):
        return Response(serialize_document(self._get(request, pk)))

    def delete(self, request, pk):
        self._get(request, pk).delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class DocumentReprocessView(APIView):
    """Run the document through its pipeline again (e.g. after fixing the Instance configuration)."""

    permission_classes = [IsAdminOrDeveloper]

    def post(self, request, pk):
        document = get_object_or_404(
            Document.objects.filter(instance__in=Instance.objects.manageable_by(request.user)), pk=pk)
        job = services.queue_processing(document)
        return Response(serialize_job(job), status=status.HTTP_202_ACCEPTED)


class DocumentChunksView(APIView):
    """The chunks a document was split into, in order. ?limit= (default 50, max 200) and ?offset=."""

    permission_classes = [IsAdminOrDeveloper]

    def get(self, request, pk):
        document = get_object_or_404(
            Document.objects.filter(instance__in=Instance.objects.manageable_by(request.user)), pk=pk)
        params = request.query_params
        limit = min(int(params['limit']), 200) if params.get('limit', '').isdigit() and int(params['limit']) > 0 else 50
        offset = int(params['offset']) if params.get('offset', '').isdigit() else 0
        chunks = document.chunks.order_by('index')
        return Response({
            'document': document.pk, 'count': chunks.count(),
            'results': [{'id': c.pk, 'index': c.index, 'text': c.text, 'metadata': c.metadata,
                         'has_image': bool((c.metadata or {}).get('image_key'))} for c in chunks[offset:offset + limit]],
        })


class JobListView(APIView):
    """Processing jobs, newest first. Filter with ?instance=<id> or ?document=<id>."""

    permission_classes = [IsAdminOrDeveloper]

    def get(self, request):
        jobs = IngestionJob.objects.filter(document__instance__in=Instance.objects.manageable_by(request.user))
        for param, field in (('instance', 'document__instance_id'), ('document', 'document_id')):
            value = request.query_params.get(param)
            if value and value.isdigit():
                jobs = jobs.filter(**{field: int(value)})
        return Response([serialize_job(j) for j in jobs[:100]])


class JobDetailView(APIView):
    permission_classes = [IsAdminOrDeveloper]

    def get(self, request, pk):
        job = get_object_or_404(
            IngestionJob.objects.filter(document__instance__in=Instance.objects.manageable_by(request.user)), pk=pk)
        return Response(serialize_job(job))


class ChunkImageView(APIView):
    """The picture of a ColPali page, for the sources shown in chat. Anyone who may chat with the Instance can see it."""

    permission_classes = [IsPlatformUser]

    def get(self, request, pk):
        chunk = get_object_or_404(Chunk.objects.select_related('document'), pk=pk)
        if not Instance.objects.chat_accessible_to(request.user).filter(pk=chunk.document.instance_id).exists():
            raise Http404
        key = (chunk.metadata or {}).get('image_key')
        if not key:
            raise Http404
        try:
            data = storage.get_bytes(key)
        except Exception as exc:  # noqa: BLE001
            raise Http404 from exc
        response = HttpResponse(data, content_type='image/jpeg')
        response['Cache-Control'] = 'private, max-age=3600'
        return response
