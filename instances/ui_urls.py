from django.urls import path

from . import ui_views as v

urlpatterns = [
    path('', v.InstanceListView.as_view(), name='instance_list'),
    path('new/', v.InstanceWizardView.as_view(), name='instance_create'),
    path('<int:pk>/', v.InstanceDetailView.as_view(), name='instance_detail'),
    path('<int:pk>/edit/', v.InstanceWizardView.as_view(), name='instance_edit'),
    path('<int:pk>/delete/', v.InstanceDeleteView.as_view(), name='instance_delete'),
    path('<int:pk>/access/add/', v.AccessAddView.as_view(), name='instance_access_add'),
    path('<int:pk>/access/<int:user_id>/remove/', v.AccessRemoveView.as_view(), name='instance_access_remove'),
]
