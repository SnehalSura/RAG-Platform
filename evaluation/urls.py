from django.urls import path

from . import views as v

urlpatterns = [
    path('evaluation/metrics/', v.MetricListView.as_view(), name='evaluation_metrics'),
    path('evaluation/datasets/', v.DatasetListView.as_view(), name='evaluation_datasets'),
    path('evaluation/datasets/<int:pk>/', v.DatasetDetailView.as_view(), name='evaluation_dataset'),
    path('evaluation/datasets/<int:pk>/samples/', v.DatasetSamplesView.as_view(), name='evaluation_samples'),
    path('evaluation/datasets/<int:pk>/samples/<int:sample_id>/', v.DatasetSampleView.as_view(), name='evaluation_sample'),
    path('evaluation/runs/', v.RunListView.as_view(), name='evaluation_runs'),
    path('evaluation/runs/compare/', v.RunCompareView.as_view(), name='evaluation_compare'),
    path('evaluation/runs/<int:pk>/', v.RunDetailView.as_view(), name='evaluation_run'),
    path('evaluation/runs/<int:pk>/results.csv', v.RunResultsCsvView.as_view(), name='evaluation_run_csv'),
]
