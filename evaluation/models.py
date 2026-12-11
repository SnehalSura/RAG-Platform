from django.conf import settings
from django.db import models


class EvaluationDataset(models.Model):
    """A reusable set of test questions (with optional reference answers and expected documents)."""

    name = models.CharField(max_length=160)
    description = models.TextField(blank=True)
    owner = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, on_delete=models.SET_NULL, related_name='+')
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ['-updated_at']

    def __str__(self):
        return self.name


class EvaluationSample(models.Model):
    dataset = models.ForeignKey(EvaluationDataset, on_delete=models.CASCADE, related_name='samples')
    order = models.PositiveIntegerField(default=0)
    question = models.TextField()
    reference_answer = models.TextField(blank=True, help_text='Ground truth. Needed for correctness and recall metrics.')
    reference_documents = models.JSONField(
        default=list, blank=True, help_text='File names that should be retrieved. Needed for hit rate / MRR / recall.')
    unanswerable = models.BooleanField(
        default=False, help_text='The documents do not contain the answer, so the right behaviour is to say so.')

    class Meta:
        ordering = ['dataset', 'order', 'id']

    def __str__(self):
        return self.question[:80]


class EvaluationRun(models.Model):
    """One experiment: a dataset run against an Instance, scored with the chosen metrics."""

    class Status(models.TextChoices):
        QUEUED = 'queued', 'Queued'
        RUNNING = 'running', 'Running'
        COMPLETED = 'completed', 'Completed'
        FAILED = 'failed', 'Failed'

    name = models.CharField(max_length=160, blank=True)
    note = models.TextField(blank=True)
    dataset = models.ForeignKey(EvaluationDataset, on_delete=models.CASCADE, related_name='runs')
    instance = models.ForeignKey('instances.Instance', null=True, on_delete=models.SET_NULL, related_name='evaluation_runs')
    instance_name = models.CharField(max_length=160, blank=True)  # kept when the Instance is deleted
    metrics = models.JSONField(default=list)
    judge_llm = models.ForeignKey('registry.ModelEndpoint', null=True, on_delete=models.SET_NULL, related_name='+')
    judge_embedding = models.ForeignKey('registry.ModelEndpoint', null=True, blank=True, on_delete=models.SET_NULL, related_name='+')
    config_snapshot = models.JSONField(default=dict, blank=True, help_text='The Instance configuration when the run started.')
    status = models.CharField(max_length=12, choices=Status.choices, default=Status.QUEUED)
    stage = models.CharField(max_length=40, blank=True)
    progress = models.PositiveSmallIntegerField(default=0)
    summary = models.JSONField(default=dict, blank=True)
    error = models.TextField(blank=True)
    created_by = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, on_delete=models.SET_NULL, related_name='+')
    created_at = models.DateTimeField(auto_now_add=True)
    started_at = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return self.name or f'Run {self.pk}'


class EvaluationResult(models.Model):
    run = models.ForeignKey(EvaluationRun, on_delete=models.CASCADE, related_name='results')
    sample = models.ForeignKey(EvaluationSample, null=True, on_delete=models.SET_NULL, related_name='+')
    order = models.PositiveIntegerField(default=0)
    question = models.TextField()
    reference_answer = models.TextField(blank=True)
    reference_documents = models.JSONField(default=list, blank=True)
    unanswerable = models.BooleanField(default=False)
    answer = models.TextField(blank=True)
    found = models.BooleanField(default=False, help_text='False when the Instance said it could not find an answer.')
    contexts = models.JSONField(default=list, blank=True)
    retrieved_documents = models.JSONField(default=list, blank=True)
    sources = models.JSONField(default=list, blank=True)
    scores = models.JSONField(default=dict, blank=True)
    latency_ms = models.PositiveIntegerField(default=0)
    error = models.TextField(blank=True)

    class Meta:
        ordering = ['run', 'order', 'id']
