from django.contrib import admin

from .models import EvaluationDataset, EvaluationResult, EvaluationRun, EvaluationSample


class SampleInline(admin.TabularInline):
    model = EvaluationSample
    extra = 0


@admin.register(EvaluationDataset)
class EvaluationDatasetAdmin(admin.ModelAdmin):
    list_display = ('name', 'owner', 'updated_at')
    inlines = [SampleInline]


@admin.register(EvaluationSample)
class EvaluationSampleAdmin(admin.ModelAdmin):
    list_display = ('question', 'dataset', 'order')
    list_filter = ('dataset',)


class ResultInline(admin.TabularInline):
    model = EvaluationResult
    extra = 0
    fields = ('question', 'found', 'latency_ms', 'scores', 'error')
    readonly_fields = fields
    can_delete = False


@admin.register(EvaluationRun)
class EvaluationRunAdmin(admin.ModelAdmin):
    list_display = ('name', 'dataset', 'instance_name', 'status', 'progress', 'created_by', 'created_at')
    list_filter = ('status',)
    readonly_fields = ('config_snapshot', 'summary')
    inlines = [ResultInline]


@admin.register(EvaluationResult)
class EvaluationResultAdmin(admin.ModelAdmin):
    list_display = ('question', 'run', 'found', 'latency_ms')
    list_filter = ('run', 'found')
