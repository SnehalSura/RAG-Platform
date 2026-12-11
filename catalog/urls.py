from django.urls import path

from . import views

urlpatterns = [
    path('catalog/', views.CatalogView.as_view(), name='catalog'),
    path('catalog/file-types/', views.FileTypeListView.as_view(), name='catalog_file_types'),
    path('catalog/approaches/', views.ApproachListView.as_view(), name='catalog_approaches'),
    path('catalog/approaches/<str:approach_id>/', views.ApproachDetailView.as_view(), name='catalog_approach'),
    path('catalog/validate/', views.ValidateConfigView.as_view(), name='catalog_validate'),
    path('catalog/admin/', views.AdminOverviewView.as_view(), name='catalog_admin'),
    path('catalog/toggles/', views.ToggleView.as_view(), name='catalog_toggle'),
]
