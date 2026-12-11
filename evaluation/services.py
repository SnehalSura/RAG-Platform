"""Evaluation: datasets, running an Instance over a dataset, scoring, and comparing runs."""
import csv
import io
import json
import time

from django.core.serializers.json import DjangoJSONEncoder
from django.db import transaction
from django.db.models import Q
from django.utils import timezone

from accounts.roles import get_role
from chat import services as chat_services
from instances.models import Instance
from instances.serializers import serialize_instance
from registry.models import ModelEndpoint

from . import metrics as metric_catalog
from .models import EvaluationDataset, EvaluationResult, EvaluationRun, EvaluationSample

MAX_SAMPLES = 500
QUESTION_KEYS = ('question', 'user_input', 'query')
ANSWER_KEYS = ('reference_answer', 'ground_truth', 'reference', 'expected_answer', 'answer')
DOCUMENT_KEYS = ('reference_documents', 'expected_documents', 'documents', 'sources')
UNANSWERABLE_KEYS = ('unanswerable', 'no_answer', 'should_refuse')


class EvaluationError(Exception):
    """A request that cannot be carried out; the message is shown to the user."""


# ---- access ------------------------------------------------------------------------------------------------------
def datasets_for(user):
    role = get_role(user)
    if role == 'admin':
        return EvaluationDataset.objects.all()
    if role == 'developer':
        return EvaluationDataset.objects.filter(owner=user)
    return EvaluationDataset.objects.none()


def runs_for(user):
    role = get_role(user)
    runs = EvaluationRun.objects.select_related('dataset', 'created_by')
    if role == 'admin':
        return runs
    if role == 'developer':
        return runs.filter(Q(created_by=user) | Q(dataset__owner=user))
    return runs.none()


# ---- datasets ------------------------------------------------------------------------------------------------------
def _documents(value):
    if isinstance(value, str):
        value = [part for part in value.replace('|', ';').split(';')]
    return [str(v).strip() for v in value or [] if str(v).strip()]


def _truthy(value):
    return str(value).strip().lower() in ('1', 'true', 'yes', 'y', 'x')


def _first(row, keys):
    lowered = {str(k).strip().lower(): v for k, v in row.items()}
    for key in keys:
        if lowered.get(key) not in (None, ''):
            return lowered[key]
    return ''


def parse_samples(text, filename=''):
    """[{'question', 'reference_answer', 'reference_documents'}] from CSV or JSON text. Raises EvaluationError."""
    text = (text or '').strip().lstrip('﻿')
    if not text:
        raise EvaluationError('The file is empty.')
    try:
        if filename.lower().endswith('.json') or text[:1] in '[{':
            data = json.loads(text)
            rows = data.get('samples', data) if isinstance(data, dict) else data
            if not isinstance(rows, list):
                raise ValueError('expected a list of samples')
        else:
            rows = list(csv.DictReader(io.StringIO(text)))
    except ValueError as exc:
        raise EvaluationError(f'The file could not be read: {exc}') from exc
    samples = []
    for number, row in enumerate(rows, 1):
        if isinstance(row, str):
            row = {'question': row}
        if not isinstance(row, dict):
            raise EvaluationError(f'Row {number} is not an object.')
        question = str(_first(row, QUESTION_KEYS)).strip()
        if not question:
            raise EvaluationError(f'Row {number} has no question (column "question").')
        samples.append({'question': question, 'reference_answer': str(_first(row, ANSWER_KEYS)).strip(),
                        'reference_documents': _documents(_first(row, DOCUMENT_KEYS)),
                        'unanswerable': _truthy(_first(row, UNANSWERABLE_KEYS))})
    if not samples:
        raise EvaluationError('The file has no samples.')
    return samples


def add_samples(dataset, samples):
    existing = dataset.samples.count()
    if existing + len(samples) > MAX_SAMPLES:
        raise EvaluationError(f'A dataset holds at most {MAX_SAMPLES} samples.')
    created = EvaluationSample.objects.bulk_create([
        EvaluationSample(dataset=dataset, order=existing + i, question=s['question'],
                         reference_answer=s.get('reference_answer', ''), reference_documents=_documents(s.get('reference_documents')),
                         unanswerable=bool(s.get('unanswerable')))
        for i, s in enumerate(samples)])
    dataset.save(update_fields=['updated_at'])
    return created


def create_dataset(user, name, description='', samples=()):
    name = (name or '').strip()
    if not name:
        raise EvaluationError('Give the dataset a name.')
    with transaction.atomic():
        dataset = EvaluationDataset.objects.create(name=name, description=description or '', owner=user)
        if samples:
            add_samples(dataset, samples)
    return dataset


def serialize_dataset(dataset, with_samples=False):
    data = {'id': dataset.pk, 'name': dataset.name, 'description': dataset.description,
            'sample_count': dataset.samples.count(), 'created_at': dataset.created_at, 'updated_at': dataset.updated_at}
    if with_samples:
        data['samples'] = [serialize_sample(s) for s in dataset.samples.all()]
    return data


def serialize_sample(sample):
    return {'id': sample.pk, 'question': sample.question, 'reference_answer': sample.reference_answer,
            'reference_documents': sample.reference_documents, 'unanswerable': sample.unanswerable}


def default_metrics_for(dataset):
    """The default metrics that this dataset can actually support."""
    samples = list(dataset.samples.all())
    has_reference = any(s.reference_answer.strip() for s in samples)
    has_documents = any(s.reference_documents for s in samples)
    return [k for k in metric_catalog.DEFAULT_METRICS
            if (not metric_catalog.METRICS[k].needs_reference or has_reference)
            and (not metric_catalog.METRICS[k].needs_documents or has_documents)]


# ---- starting a run --------------------------------------------------------------------------------------------------
def default_embedding():
    return ModelEndpoint.objects.filter(model_type='embedding', is_active=True).first()


def start_run(user, dataset, instance, metric_keys, judge_llm=None, judge_embedding=None, name='', note=''):
    """Validate, create the run and queue it. Raises EvaluationError with every problem found."""
    problems = []
    keys = [k for k in dict.fromkeys(metric_keys or []) if k]
    unknown = [k for k in keys if k not in metric_catalog.METRICS]
    if unknown:
        problems.append(f'Unknown metric(s): {", ".join(unknown)}.')
    if not keys:
        problems.append('Select at least one metric.')
    if not dataset.samples.exists():
        problems.append('The dataset has no samples.')
    if not instance.documents.filter(status='ready').exists() and not instance.has_database:
        problems.append('The Instance has no Ready documents yet.')
    wanted = [metric_catalog.METRICS[k] for k in keys if k in metric_catalog.METRICS]
    samples = list(dataset.samples.all())
    if any(m.needs_reference for m in wanted) and not any(s.reference_answer.strip() for s in samples):
        names = ', '.join(m.label for m in wanted if m.needs_reference)
        problems.append(f'{names} need reference answers, and no sample has one.')
    if any(m.needs_documents for m in wanted) and not any(s.reference_documents for s in samples):
        names = ', '.join(m.label for m in wanted if m.needs_documents)
        problems.append(f'{names} need expected documents, and no sample lists any.')
    judge_llm = judge_llm or instance.llm
    if any(m.kind == 'ragas' for m in wanted) and (judge_llm is None or not judge_llm.is_active):
        problems.append('Choose an active language model as the judge.')
    judge_embedding = judge_embedding or (default_embedding() if any(m.needs_embedding for m in wanted) else None)
    if any(m.needs_embedding for m in wanted) and judge_embedding is None:
        problems.append('Answer relevancy and answer similarity need an embedding model; none is registered.')
    if problems:
        raise EvaluationError(' '.join(problems))

    run = EvaluationRun.objects.create(
        name=(name or '').strip() or f'{dataset.name} on {instance.name}', note=note or '', dataset=dataset, instance=instance,
        instance_name=instance.name, metrics=keys, judge_llm=judge_llm if any(m.kind == 'ragas' for m in wanted) else None,
        judge_embedding=judge_embedding, config_snapshot=json.loads(json.dumps(serialize_instance(instance), cls=DjangoJSONEncoder)), created_by=user)
    transaction.on_commit(lambda: _queue(run.pk))
    return run


def _queue(run_id):
    from .tasks import run_evaluation

    run_evaluation.delay(run_id)


# ---- executing a run -----------------------------------------------------------------------------------------------
def _update(run, **fields):
    for key, value in fields.items():
        setattr(run, key, value)
    run.save(update_fields=list(fields))


def _ask(instance, sample):
    """One sample through the Instance's real RAG pipeline. Returns the unsaved-result fields."""
    trace = {}
    started = time.monotonic()
    fields = {'answer': '', 'found': False, 'contexts': [], 'retrieved_documents': [], 'sources': [], 'error': ''}
    try:
        result = chat_services.answer(instance, sample.question, trace=trace)
        fields.update(answer=result['answer'], sources=result['sources'], found=trace.get('found', False))
    except Exception as exc:  # noqa: BLE001 - one failing question must not stop the run
        fields['error'] = f'{type(exc).__name__}: {exc}'[:500]
    fields.update(contexts=trace.get('contexts', []), retrieved_documents=trace.get('retrieved_documents', []))
    fields['latency_ms'] = int((time.monotonic() - started) * 1000)
    return fields


def summarize(results, keys, errors=None):
    """Averages per metric (over the samples it applied to) plus answer rate and latency."""
    results = list(results)
    summary = {'samples': len(results), 'metrics': {}, 'errors': errors or {}}
    for key in keys:
        values = [r.scores.get(key) for r in results if r.scores.get(key) is not None]
        summary['metrics'][key] = {'mean': round(sum(values) / len(values), 4) if values else None, 'count': len(values)}
    clean = [r for r in results if not r.error]
    summary['answered_rate'] = round(sum(1 for r in clean if r.found) / len(clean), 4) if clean else None
    summary['avg_latency_ms'] = int(sum(r.latency_ms for r in clean) / len(clean)) if clean else None
    summary['failed_samples'] = len(results) - len(clean)
    return summary


def execute_run(run_id):
    """Run every sample through the Instance, then score. Failures are recorded on the run, never raised."""
    run = EvaluationRun.objects.select_related('instance', 'judge_llm', 'judge_embedding', 'dataset').get(pk=run_id)
    _update(run, status=EvaluationRun.Status.RUNNING, stage='answering', progress=2, started_at=timezone.now(), error='')
    try:
        if run.instance is None:
            raise EvaluationError('The Instance of this run no longer exists.')
        samples = list(run.dataset.samples.all())
        run.results.all().delete()
        saved = []
        for number, sample in enumerate(samples):
            fields = _ask(run.instance, sample)
            saved.append(EvaluationResult.objects.create(
                run=run, sample=sample, order=number, question=sample.question, reference_answer=sample.reference_answer,
                reference_documents=sample.reference_documents, unanswerable=sample.unanswerable, **fields))
            _update(run, progress=2 + int(58 * (number + 1) / len(samples)))

        _update(run, stage='scoring', progress=60)
        for result in saved:
            answerable = bool(result.reference_answer.strip() or result.reference_documents)
            result.scores = {**metric_catalog.retrieval_scores(result.reference_documents, result.retrieved_documents),
                             'answer_decision': None if result.error else metric_catalog.answer_decision(
                                 result.found, result.unanswerable, answerable)}
            result.scores = {k: v for k, v in result.scores.items() if k in run.metrics}
        errors = {}
        ragas_keys = [k for k in run.metrics if metric_catalog.METRICS[k].kind == 'ragas']
        if ragas_keys:
            llm, embeddings = metric_catalog.build_judges(run.judge_llm, run.judge_embedding)
            rows = [{'question': r.question, 'answer': r.answer, 'contexts': r.contexts, 'reference': r.reference_answer,
                     'found': r.found, 'unanswerable': r.unanswerable} for r in saved]
            scores, errors = metric_catalog.ragas_scores(
                rows, ragas_keys, llm, embeddings,
                progress=lambda done, total: _update(run, progress=60 + int(35 * done / total)))
            for index, result in enumerate(saved):
                result.scores.update(scores[index])
        for result in saved:
            result.save(update_fields=['scores'])
        _update(run, summary=summarize(saved, run.metrics, errors), stage='done', progress=100,
                status=EvaluationRun.Status.COMPLETED, finished_at=timezone.now())
    except Exception as exc:  # noqa: BLE001
        _update(run, status=EvaluationRun.Status.FAILED, stage='', error=f'{type(exc).__name__}: {exc}'[:500],
                finished_at=timezone.now())


# ---- reading results ------------------------------------------------------------------------------------------------
def serialize_run(run, with_results=False):
    data = {
        'id': run.pk, 'name': run.name, 'note': run.note, 'dataset': run.dataset_id, 'dataset_name': run.dataset.name,
        'instance': run.instance_id, 'instance_name': run.instance_name, 'metrics': run.metrics, 'status': run.status,
        'stage': run.stage, 'progress': run.progress, 'summary': run.summary, 'error': run.error,
        'judge_llm': run.judge_llm.name if run.judge_llm else None,
        'judge_embedding': run.judge_embedding.name if run.judge_embedding else None,
        'created_at': run.created_at, 'started_at': run.started_at, 'finished_at': run.finished_at,
    }
    if with_results:
        data['results'] = [serialize_result(r) for r in run.results.all()]
        data['config_snapshot'] = run.config_snapshot
    return data


def serialize_result(result):
    return {'id': result.pk, 'question': result.question, 'reference_answer': result.reference_answer,
            'reference_documents': result.reference_documents, 'unanswerable': result.unanswerable,
            'answer': result.answer, 'found': result.found,
            'retrieved_documents': result.retrieved_documents, 'contexts': result.contexts, 'sources': result.sources,
            'scores': result.scores, 'latency_ms': result.latency_ms, 'error': result.error}


def results_csv(run):
    keys = run.metrics
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(['question', 'reference_answer', 'unanswerable', 'answer', 'found', 'retrieved_documents', 'latency_ms', *keys, 'error'])
    for r in run.results.all():
        writer.writerow([r.question, r.reference_answer, int(r.unanswerable), r.answer, int(r.found), '; '.join(r.retrieved_documents), r.latency_ms,
                         *[('' if r.scores.get(k) is None else r.scores[k]) for k in keys], r.error])
    return out.getvalue()


def compare(runs):
    """Side-by-side numbers for runs: {'metrics': [keys], 'rows': [{'run', 'values': {key: mean}, ...}], 'best': {key: [ids of the best run(s)]}}."""
    keys = [k for k in metric_catalog.METRICS if any(k in r.metrics for r in runs)]
    rows = []
    for run in runs:
        summary = run.summary or {}
        values = {k: (summary.get('metrics', {}).get(k) or {}).get('mean') for k in keys}
        values['answered_rate'] = summary.get('answered_rate')
        values['avg_latency_ms'] = summary.get('avg_latency_ms')
        rows.append({'run': run, 'values': values, 'config': describe_config(run.config_snapshot)})
    best = {}
    for key in [*keys, 'answered_rate']:
        scored = [(row['values'][key], row['run'].pk) for row in rows if row['values'].get(key) is not None]
        if len({value for value, _ in scored}) > 1:  # no winner when every run scored the same
            top = max(value for value, _ in scored)
            best[key] = [pk for value, pk in scored if value == top]
    return {'metrics': keys, 'rows': rows, 'best': best}


def describe_config(snapshot):
    """One short line per file type of the Instance configuration a run used."""
    lines = []
    if (snapshot or {}).get('llm'):
        lines.append({'file_type': 'answer model', 'approach': snapshot['llm'].get('name'), 'chunking': '', 'retrieval': '',
                      'top_k': None, 'min_score': None, 'models': ''})
    for ft in (snapshot or {}).get('file_types', []):
        retrieval = ft.get('retrieval') or {}
        chunking = ft.get('chunking') or {}
        models = ', '.join(f'{role}: {m.get("name")}' for role, m in (ft.get('models') or {}).items() if m)
        lines.append({'file_type': ft.get('file_type'), 'approach': ft.get('approach_id'),
                      'chunking': chunking.get('strategy') or '', 'retrieval': retrieval.get('strategy') or '',
                      'top_k': (retrieval.get('params') or {}).get('top_k'), 'min_score': (retrieval.get('params') or {}).get('score_threshold'),
                      'models': models})
    if (snapshot or {}).get('database'):
        lines.append({'file_type': 'database', 'approach': 'Trino DB agent', 'chunking': '', 'retrieval': '', 'top_k': None,
                      'min_score': None, 'models': ''})
    return lines
