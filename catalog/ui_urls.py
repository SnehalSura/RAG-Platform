from django.urls import path

from . import ui_views as v

urlpatterns = [
    path('catalog/', v.CatalogAdminView.as_view(), name='catalog_admin_page'),
    path('catalog/toggle/', v.CatalogToggleView.as_view(), name='catalog_toggle_ui'),
]
