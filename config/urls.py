from django.contrib import admin
from django.urls import include, path
from drf_spectacular.views import SpectacularAPIView

from core.docs_views import ReDocView, SessionTokenView, SwaggerView

api_v1 = [
    path('', include('core.urls')),
    path('auth/', include('accounts.urls')),
    path('', include('registry.urls')),
    path('', include('catalog.urls')),
    path('', include('instances.urls')),
    path('', include('documents.urls')),
    path('', include('chat.urls')),
    path('', include('evaluation.urls')),
]

urlpatterns = [
    path('admin/', admin.site.urls),
    path('oidc/', include('mozilla_django_oidc.urls')),
    path('mcp/', include('mcp_layer.urls')),
    path('api/v1/', include(api_v1)),
    path('api/schema/', SpectacularAPIView.as_view(), name='schema'),
    path('api/docs/', SwaggerView.as_view(url_name='schema'), name='docs'),
    path('api/docs/token/', SessionTokenView.as_view(), name='docs_session_token'),
    path('api/redoc/', ReDocView.as_view(url_name='schema'), name='redoc'),
    path('manage/', include('registry.ui_urls')),
    path('manage/', include('catalog.ui_urls')),
    path('manage/mcp/', include('mcp_layer.ui_urls')),
    path('evaluation/', include('evaluation.ui_urls')),
    path('instances/', include('instances.ui_urls')),
    path('instances/', include('documents.ui_urls')),
    path('chat/', include('chat.ui_urls')),
    path('', include('web.urls')),
]
