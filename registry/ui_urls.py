from django.urls import path

from . import ui_views as v

urlpatterns = [
    path('models/', v.ModelListView.as_view(), name='model_list'),
    path('models/new/', v.ModelFormView.as_view(), name='model_create'),
    path('models/<int:pk>/edit/', v.ModelFormView.as_view(), name='model_edit'),
    path('models/<int:pk>/try/', v.ModelTryView.as_view(), name='model_try'),
    path('models/<int:pk>/toggle/', v.ModelToggleView.as_view(), name='model_toggle'),
    path('models/<int:pk>/test/', v.ModelTestView.as_view(), name='model_test'),
    path('models/<int:pk>/delete/', v.ModelDeleteView.as_view(), name='model_delete'),
]
