"""Template UI for evaluation (Admin and Developer)."""
from django.contrib import messages
from django.http import Http404, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.views import View

from accounts.mixins import RoleRequiredMixin
from instances.models import Instance
from registry.models import ModelEndpoint

from . import metrics as metric_catalog
from . import services


class EvalView(RoleRequiredMixin, View):
    allowed_roles = ('admin', 'developer')


def _score_class(value):
    if value is None:
        return 'na'
    return 'good' if value >= 0.8 else 'mid' if value >= 0.5 else 'low'


class HomeView(EvalView):
    def get(self, request):
        runs = list(services.runs_for(request.user)[:40])
        return render(request, 'evaluation/home.html', {
            'datasets': services.datasets_for(request.user), 'runs': runs,
            'running': any(r.status in ('queued', 'running') for r in runs)})

    def post(self, request):
        """Create a dataset, optionally from an uploaded CSV / JSON file."""
        try:
            samples = []
            upload = request.FILES.get('file')
            if upload:
                samples = services.parse_samples(upload.read().decode('utf-8-sig', errors='replace'), upload.name)
            dataset = services.create_dataset(request.user, request.POST.get('name'), request.POST.get('description', ''), samples)
        except services.EvaluationError as exc:
            messages.error(request, str(exc))
            return redirect('evaluation_home')
        messages.success(request, f'Created "{dataset.name}"' + (f' with {len(samples)} samples.' if samples else '.'))
        return redirect('evaluation_dataset_page', pk=dataset.pk)


class DatasetView(EvalView):
    def _dataset(self, request, pk):
        return get_object_or_404(services.datasets_for(request.user), pk=pk)

    def get(self, request, pk):
        dataset = self._dataset(request, pk)
        return render(request, 'evaluation/dataset.html', {
            'dataset': dataset, 'samples': dataset.samples.all(), 'runs': services.runs_for(request.user).filter(dataset=dataset)[:10]})

    def post(self, request, pk):
        dataset = self._dataset(request, pk)
        action = request.POST.get('action')
        try:
            if action == 'add':
                question = (request.POST.get('question') or '').strip()
                if not question:
                    raise services.EvaluationError('Enter a question.')
                services.add_samples(dataset, [{'question': question, 'reference_answer': request.POST.get('reference_answer', '').strip(),
                                                'reference_documents': request.POST.get('reference_documents', ''),
                                                'unanswerable': bool(request.POST.get('unanswerable'))}])
                messages.success(request, 'Sample added.')
            elif action == 'import':
                upload = request.FILES.get('file')
                text = upload.read().decode('utf-8-sig', errors='replace') if upload else request.POST.get('text', '')
                samples = services.parse_samples(text, upload.name if upload else '')
                services.add_samples(dataset, samples)
                messages.success(request, f'Imported {len(samples)} samples.')
            elif action == 'delete_sample':
                dataset.samples.filter(pk=request.POST.get('sample')).delete()
            elif action == 'rename':
                name = (request.POST.get('name') or '').strip()
                if not name:
                    raise services.EvaluationError('Give the dataset a name.')
                dataset.name, dataset.description = name, request.POST.get('description', '').strip()
                dataset.save()
            elif action == 'delete':
                dataset.delete()
                messages.success(request, 'Dataset deleted.')
                return redirect('evaluation_home')
        except services.EvaluationError as exc:
            messages.error(request, str(exc))
        return redirect('evaluation_dataset_page', pk=dataset.pk)


class NewRunView(EvalView):
    def _context(self, request, dataset, form=None):
        instances = Instance.objects.manageable_by(request.user).order_by('name')
        metric_list = [{'metric': m, 'checked': m.key in (form['metrics'] if form else services.default_metrics_for(dataset))}
                       for m in metric_catalog.METRICS.values()]
        samples = list(dataset.samples.all())
        return {'dataset': dataset, 'instances': instances, 'metric_list': metric_list, 'form': form or {},
                'llms': ModelEndpoint.objects.filter(model_type='llm', is_active=True),
                'embeddings': ModelEndpoint.objects.filter(model_type='embedding', is_active=True),
                'with_reference': sum(1 for s in samples if s.reference_answer.strip()),
                'with_documents': sum(1 for s in samples if s.reference_documents), 'total': len(samples)}

    def get(self, request, pk):
        dataset = get_object_or_404(services.datasets_for(request.user), pk=pk)
        return render(request, 'evaluation/run_form.html', self._context(request, dataset))

    def post(self, request, pk):
        dataset = get_object_or_404(services.datasets_for(request.user), pk=pk)
        post = request.POST
        form = {'metrics': post.getlist('metrics'), 'instance': post.get('instance'), 'judge_llm': post.get('judge_llm'),
                'judge_embedding': post.get('judge_embedding'), 'name': post.get('name', ''), 'note': post.get('note', '')}
        instance = Instance.objects.manageable_by(request.user).filter(pk=post.get('instance') or 0).first()
        if instance is None:
            messages.error(request, 'Choose an Instance to evaluate.')
            return render(request, 'evaluation/run_form.html', self._context(request, dataset, form))
        llm = ModelEndpoint.objects.filter(pk=post.get('judge_llm') or 0, model_type='llm', is_active=True).first()
        embedding = ModelEndpoint.objects.filter(pk=post.get('judge_embedding') or 0, model_type='embedding', is_active=True).first()
        try:
            run = services.start_run(request.user, dataset, instance, form['metrics'], llm, embedding, form['name'], form['note'])
        except services.EvaluationError as exc:
            messages.error(request, str(exc))
            return render(request, 'evaluation/run_form.html', self._context(request, dataset, form))
        return redirect('evaluation_run_page', pk=run.pk)


class RunView(EvalView):
    def _run(self, request, pk):
        return get_object_or_404(services.runs_for(request.user), pk=pk)

    def get(self, request, pk):
        run = self._run(request, pk)
        summary = run.summary or {}
        cards = []
        for key in run.metrics:
            metric = metric_catalog.METRICS[key]
            entry = (summary.get('metrics') or {}).get(key) or {}
            cards.append({'metric': metric, 'mean': entry.get('mean'), 'count': entry.get('count', 0),
                          'cls': _score_class(entry.get('mean')), 'error': (summary.get('errors') or {}).get(key)})
        results = []
        for r in run.results.all():
            results.append({'r': r, 'scores': [{'key': k, 'value': r.scores.get(k), 'cls': _score_class(r.scores.get(k))} for k in run.metrics]})
        return render(request, 'evaluation/run.html', {
            'run': run, 'cards': cards, 'results': results, 'summary': summary, 'metric_catalog': metric_catalog.METRICS,
            'config': services.describe_config(run.config_snapshot), 'active': run.status in ('queued', 'running')})

    def post(self, request, pk):
        run = self._run(request, pk)
        if request.POST.get('action') == 'delete':
            run.delete()
            messages.success(request, 'Run deleted.')
            return redirect('evaluation_home')
        return redirect('evaluation_run_page', pk=pk)


class RunStatusView(EvalView):
    def get(self, request, pk):
        run = get_object_or_404(services.runs_for(request.user), pk=pk)
        return JsonResponse({'status': run.status, 'stage': run.stage, 'progress': run.progress, 'error': run.error})


class CompareView(EvalView):
    def get(self, request):
        ids = [int(i) for i in request.GET.get('ids', '').split(',') if i.strip().isdigit()]
        runs = list(services.runs_for(request.user).filter(pk__in=ids))
        if len(runs) < 2:
            messages.error(request, 'Select at least two runs to compare.')
            return redirect('evaluation_home')
        comparison = services.compare(runs)
        labels = {k: metric_catalog.METRICS[k].label for k in comparison['metrics']}
        columns = [{'key': k, 'label': labels[k]} for k in comparison['metrics']]
        columns += [{'key': 'answered_rate', 'label': 'Answered'}, {'key': 'avg_latency_ms', 'label': 'Avg latency (ms)'}]
        rows = []
        for row in comparison['rows']:
            cells = [{'value': row['values'].get(c['key']), 'latency': c['key'] == 'avg_latency_ms', 'best': row['run'].pk in comparison['best'].get(c['key'], []),
                      'cls': '' if c['key'] == 'avg_latency_ms' else _score_class(row['values'].get(c['key']))} for c in columns]
            rows.append({'run': row['run'], 'cells': cells, 'config': row['config']})
        return render(request, 'evaluation/compare.html', {'columns': columns, 'rows': rows})
