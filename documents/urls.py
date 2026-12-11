from django.urls import path

from .views import (
    ChunkImageView, DocumentChunksView, DocumentDetailView, DocumentReprocessView, InstanceDocumentsView, JobDetailView, JobListView,
)

urlpatterns = [
    path('instances/<int:pk>/documents/', InstanceDocumentsView.as_view(), name='instance_documents'),
    path('documents/<int:pk>/', DocumentDetailView.as_view(), name='document_detail'),
    path('documents/<int:pk>/chunks/', DocumentChunksView.as_view(), name='document_chunks'),
    path('documents/<int:pk>/reprocess/', DocumentReprocessView.as_view(), name='document_reprocess'),
    path('chunks/<int:pk>/image/', ChunkImageView.as_view(), name='chunk_image'),
    path('jobs/', JobListView.as_view(), name='job_list'),
    path('jobs/<int:pk>/', JobDetailView.as_view(), name='job_detail'),
]
