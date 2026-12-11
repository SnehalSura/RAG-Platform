from django.urls import path

from .ui_views import MCPPageView

urlpatterns = [
    path('', MCPPageView.as_view(), name='mcp_page'),
]
