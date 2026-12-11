from django.urls import path

from . import ui_views as v

urlpatterns = [
    path('', v.HomeView.as_view(), name='evaluation_home'),
    path('compare/', v.CompareView.as_view(), name='evaluation_compare_page'),
    path('datasets/<int:pk>/', v.DatasetView.as_view(), name='evaluation_dataset_page'),
    path('datasets/<int:pk>/run/', v.NewRunView.as_view(), name='evaluation_new_run'),
    path('runs/<int:pk>/', v.RunView.as_view(), name='evaluation_run_page'),
    path('runs/<int:pk>/status/', v.RunStatusView.as_view(), name='evaluation_run_status'),
]
