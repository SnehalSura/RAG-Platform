from rest_framework.routers import SimpleRouter

from .views import CertificateViewSet, ModelEndpointViewSet

router = SimpleRouter()
router.register('models', ModelEndpointViewSet, basename='model')
router.register('certificates', CertificateViewSet, basename='certificate')

urlpatterns = router.urls
