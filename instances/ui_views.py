from django.contrib import messages
from django.contrib.auth import get_user_model
from django.shortcuts import get_object_or_404, redirect, render
from django.views import View

from accounts.mixins import RoleRequiredMixin
from accounts.roles import get_role
from catalog.services import CatalogState, build_tree

from documents.services import accepted_extensions

from . import services
from .models import InstanceAccess
from .serializers import serialize_instance

User = get_user_model()


class ManagerRequiredMixin(RoleRequiredMixin):
    allowed_roles = ('admin', 'developer')

    def get_instance(self, pk):
        return get_object_or_404(services.instance_queryset().manageable_by(self.request.user), pk=pk)


class InstanceListView(ManagerRequiredMixin, View):
    def get(self, request):
        instances = services.instance_queryset().manageable_by(request.user)
        return render(request, 'instances/instance_list.html', {'instances': instances})


class InstanceWizardView(ManagerRequiredMixin, View):
    """Create / edit page. The form itself talks to the REST API, which owns all validation."""

    def get(self, request, pk=None):
        instance = self.get_instance(pk) if pk else None
        state = CatalogState()
        context = {
            'instance': instance,
            'catalog': build_tree(state),
            'llms': [{'id': e.pk, 'name': e.name, 'model_id': e.model_id} for e in state.models_by_type.get('llm', [])],
            'initial': serialize_instance(instance) if instance else None,
        }
        return render(request, 'instances/instance_wizard.html', context)


class InstanceDetailView(ManagerRequiredMixin, View):
    def get(self, request, pk):
        instance = self.get_instance(pk)
        granted = instance.access_grants.select_related('user__profile')
        taken = {g.user_id for g in granted} | {instance.owner_id}
        candidates = (User.objects.select_related('profile').filter(profile__role__in=['end_user', 'developer'])
                      .exclude(pk__in=taken).order_by('username'))
        return render(request, 'instances/instance_detail.html', {
            'instance': instance, 'data': serialize_instance(instance), 'grants': granted, 'candidates': candidates,
            'documents': instance.documents.select_related('uploaded_by').prefetch_related('jobs'),
            'accepted': accepted_extensions(instance),
        })


class InstanceDeleteView(ManagerRequiredMixin, View):
    http_method_names = ['post']

    def post(self, request, pk):
        instance = self.get_instance(pk)
        name = instance.name
        instance.delete()
        messages.success(request, f'Deleted Instance "{name}".')
        return redirect('instance_list')


class AccessAddView(ManagerRequiredMixin, View):
    http_method_names = ['post']

    def post(self, request, pk):
        instance = self.get_instance(pk)
        user = User.objects.filter(pk=request.POST.get('user') or 0).select_related('profile').first()
        if user is None or get_role(user) not in ('end_user', 'developer') or user.pk == instance.owner_id:
            messages.error(request, 'Choose an existing End User or Developer.')
        else:
            services.grant_access(instance, user, request.user)
            messages.success(request, f'{user.username} can now chat with "{instance.name}".')
        return redirect('instance_detail', pk=pk)


class AccessRemoveView(ManagerRequiredMixin, View):
    http_method_names = ['post']

    def post(self, request, pk, user_id):
        instance = self.get_instance(pk)
        InstanceAccess.objects.filter(instance=instance, user_id=user_id).delete()
        messages.success(request, 'Access removed.')
        return redirect('instance_detail', pk=pk)
