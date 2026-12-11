"""REST API for evaluation. The template UI and the MCP tools use the same services."""
from django.http import HttpResponse
from django.shortcuts import get_object_or_404
from rest_framework import serializers, status
from rest_framework.parsers import FormParser, JSONParser, MultiPartParser
from rest_framework.response import Response
from rest_framework.views import APIView

from accounts.permissions import IsAdminOrDeveloper
from instances.models import Instance
from registry.models import ModelEndpoint

from . import metrics as metric_catalog
from . import services
from .models import EvaluationSample


def _bad(message):
    return Response({'detail': message}, status=status.HTTP_400_BAD_REQUEST)


class MetricListView(APIView):
    permission_classes = [IsAdminOrDeveloper]

    def get(self, request):
        return Response([{
            'key': m.key, 'label': m.label, 'description': m.description, 'kind': m.kind,
            'needs_reference': m.needs_reference, 'needs_documents': m.needs_documents, 'needs_embedding': m.needs_embedding,
            'default': m.key in metric_catalog.DEFAULT_METRICS} for m in metric_catalog.METRICS.values()])


class SampleSerializer(serializers.Serializer):
    question = serializers.CharField()
    reference_answer = serializers.CharField(required=False, allow_blank=True, default='')
    reference_documents = serializers.ListField(child=serializers.CharField(), required=False, default=list)
    unanswerable = serializers.BooleanField(required=False, default=False)


class DatasetSerializer(serializers.Serializer):
    name = serializers.CharField(max_length=160)
    description = serializers.CharField(required=False, allow_blank=True, default='')
    samples = SampleSerializer(many=True, required=False)


class DatasetListView(APIView):
    permission_classes = [IsAdminOrDeveloper]

    def get(self, request):
        return Response([services.serialize_dataset(d) for d in services.datasets_for(request.user)])

    def post(self, request):
        data = DatasetSerializer(data=request.data)
        data.is_valid(raise_exception=True)
        try:
            dataset = services.create_dataset(request.user, data.validated_data['name'], data.validated_data['description'],
                                              data.validated_data.get('samples') or [])
        except services.EvaluationError as exc:
            return _bad(str(exc))
        return Response(services.serialize_dataset(dataset, with_samples=True), status=status.HTTP_201_CREATED)


class DatasetDetailView(APIView):
    permission_classes = [IsAdminOrDeveloper]

    def _get(self, request, pk):
        return get_object_or_404(services.datasets_for(request.user), pk=pk)

    def get(self, request, pk):
        return Response(services.serialize_dataset(self._get(request, pk), with_samples=True))

    def patch(self, request, pk):
        dataset = self._get(request, pk)
        for field in ('name', 'description'):
            if field in request.data:
                setattr(dataset, field, str(request.data[field]).strip())
        if not dataset.name:
            return _bad('Give the dataset a name.')
        dataset.save()
        return Response(services.serialize_dataset(dataset))

    def delete(self, request, pk):
        self._get(request, pk).delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class DatasetSamplesView(APIView):
    """Add samples: JSON {"samples": [...]} or a CSV / JSON file in the form field "file"."""

    permission_classes = [IsAdminOrDeveloper]
    parser_classes = [JSONParser, MultiPartParser, FormParser]

    def post(self, request, pk):
        dataset = get_object_or_404(services.datasets_for(request.user), pk=pk)
        try:
            if request.FILES.get('file'):
                upload = request.FILES['file']
                samples = services.parse_samples(upload.read().decode('utf-8-sig', errors='replace'), upload.name)
            else:
                data = SampleSerializer(data=request.data.get('samples') or [], many=True)
                data.is_valid(raise_exception=True)
                samples = data.validated_data
                if not samples:
                    return _bad('Send "samples" or a file.')
            services.add_samples(dataset, samples)
        except services.EvaluationError as exc:
            return _bad(str(exc))
        return Response(services.serialize_dataset(dataset, with_samples=True), status=status.HTTP_201_CREATED)


class DatasetSampleView(APIView):
    permission_classes = [IsAdminOrDeveloper]

    def delete(self, request, pk, sample_id):
        dataset = get_object_or_404(services.datasets_for(request.user), pk=pk)
        get_object_or_404(EvaluationSample, pk=sample_id, dataset=dataset).delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class RunSerializer(serializers.Serializer):
    dataset = serializers.IntegerField()
    instance = serializers.IntegerField()
    metrics = serializers.ListField(child=serializers.CharField(), required=False)
    judge_llm = serializers.IntegerField(required=False, allow_null=True)
    judge_embedding = serializers.IntegerField(required=False, allow_null=True)
    name = serializers.CharField(required=False, allow_blank=True, default='')
    note = serializers.CharField(required=False, allow_blank=True, default='')


def _endpoint(pk, model_type):
    return ModelEndpoint.objects.filter(pk=pk, model_type=model_type, is_active=True).first() if pk else None


class RunListView(APIView):
    permission_classes = [IsAdminOrDeveloper]

    def get(self, request):
        runs = services.runs_for(request.user)
        for param, field in (('dataset', 'dataset_id'), ('instance', 'instance_id')):
            value = request.query_params.get(param)
            if value and value.isdigit():
                runs = runs.filter(**{field: int(value)})
        return Response([services.serialize_run(r) for r in runs[:200]])

    def post(self, request):
        data = RunSerializer(data=request.data)
        data.is_valid(raise_exception=True)
        body = data.validated_data
        dataset = get_object_or_404(services.datasets_for(request.user), pk=body['dataset'])
        instance = get_object_or_404(Instance.objects.manageable_by(request.user), pk=body['instance'])
        try:
            run = services.start_run(
                request.user, dataset, instance, body.get('metrics') or services.default_metrics_for(dataset),
                _endpoint(body.get('judge_llm'), 'llm'), _endpoint(body.get('judge_embedding'), 'embedding'),
                body['name'], body['note'])
        except services.EvaluationError as exc:
            return _bad(str(exc))
        return Response(services.serialize_run(run), status=status.HTTP_202_ACCEPTED)


class RunDetailView(APIView):
    permission_classes = [IsAdminOrDeveloper]

    def get(self, request, pk):
        return Response(services.serialize_run(get_object_or_404(services.runs_for(request.user), pk=pk), with_results=True))

    def delete(self, request, pk):
        get_object_or_404(services.runs_for(request.user), pk=pk).delete()
        return Response(status=status.HTTP_204_NO_CONTENT)


class RunResultsCsvView(APIView):
    permission_classes = [IsAdminOrDeveloper]

    def get(self, request, pk):
        run = get_object_or_404(services.runs_for(request.user), pk=pk)
        response = HttpResponse(services.results_csv(run), content_type='text/csv; charset=utf-8')
        response['Content-Disposition'] = f'attachment; filename="evaluation-run-{run.pk}.csv"'
        return response


class RunCompareView(APIView):
    """?ids=1,2,3: the summary numbers of several runs side by side."""

    permission_classes = [IsAdminOrDeveloper]

    def get(self, request):
        ids = [int(i) for i in request.query_params.get('ids', '').split(',') if i.strip().isdigit()]
        runs = list(services.runs_for(request.user).filter(pk__in=ids))
        if len(runs) < 2:
            return _bad('Pick at least two of your runs with ?ids=1,2.')
        comparison = services.compare(runs)
        return Response({'metrics': comparison['metrics'], 'best': comparison['best'], 'runs': [
            {**services.serialize_run(row['run']), 'values': row['values'], 'config': row['config']} for row in comparison['rows']]})
