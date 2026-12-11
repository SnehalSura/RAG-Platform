from django.urls import path

from . import ui_views as v

urlpatterns = [
    path('<int:pk>/documents/upload/', v.DocumentUploadView.as_view(), name='document_upload'),
    path('<int:pk>/documents/<int:doc_id>/reprocess/', v.DocumentReprocessUIView.as_view(), name='document_reprocess_ui'),
    path('<int:pk>/documents/<int:doc_id>/delete/', v.DocumentDeleteView.as_view(), name='document_delete'),
]
