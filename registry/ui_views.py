from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect, render
from django.views import View
from django.views.generic import ListView

from accounts.mixins import AdminRequiredMixin

from . import services
from .forms import ModelEndpointForm, TryModelForm
from .models import ModelEndpoint


class ModelListView(AdminRequiredMixin, ListView):
    template_name = 'registry/model_list.html'
    context_object_name = 'endpoints'
    queryset = ModelEndpoint.objects.prefetch_related('certificates')


class ModelFormView(AdminRequiredMixin, View):
    template_name = 'registry/model_form.html'

    def _render(self, request, form, endpoint):
        return render(request, self.template_name, {'form': form, 'endpoint': endpoint})

    def get(self, request, pk=None):
        endpoint = get_object_or_404(ModelEndpoint, pk=pk) if pk else None
        return self._render(request, ModelEndpointForm(instance=endpoint), endpoint)

    def post(self, request, pk=None):
        endpoint = get_object_or_404(ModelEndpoint, pk=pk) if pk else None
        form = ModelEndpointForm(request.POST, request.FILES, instance=endpoint)
        if not form.is_valid():
            return self._render(request, form, endpoint)
        saved = form.save(user=request.user)
        messages.success(request, f'Saved "{saved.name}".')
        return redirect('model_list')


class _ModelActionView(AdminRequiredMixin, View):
    http_method_names = ['post']

    def post(self, request, pk):
        endpoint = get_object_or_404(ModelEndpoint, pk=pk)
        self.act(request, endpoint)
        return redirect('model_list')


class ModelToggleView(_ModelActionView):
    def act(self, request, endpoint):
        endpoint.is_active = not endpoint.is_active
        endpoint.save(update_fields=['is_active', 'updated_at'])
        messages.success(request, f'"{endpoint.name}" is now {"active" if endpoint.is_active else "inactive"}.')


class ModelDeleteView(_ModelActionView):
    def act(self, request, endpoint):
        from instances.services import models_in_use

        name = endpoint.name
        users = models_in_use(endpoint)
        if users:
            messages.error(request, f'Cannot delete "{name}": used by Instances {", ".join(users)}.')
            return
        for certificate in list(endpoint.certificates.all()):
            if certificate.endpoints.count() == 1:  # only this model uses it
                certificate.delete()
        endpoint.delete()
        messages.success(request, f'Deleted "{name}".')


class ModelTestView(_ModelActionView):
    def act(self, request, endpoint):
        result = services.test_connection(endpoint)
        level = messages.success if result['ok'] else messages.error
        status = f' (HTTP {result["status"]})' if result['status'] else ''
        level(request, f'Test Connection "{endpoint.name}"{status}: {result["detail"]}')


_DEFAULT_PROMPTS = {
    'llm': 'Say hello in one short sentence.',
    'vlm': 'Say hello in one short sentence.',
    'embedding': 'The quick brown fox jumps over the lazy dog.',
    'reranker': 'What is the capital of France?',
}


class ModelTryView(AdminRequiredMixin, View):
    """Send a sample prompt to the configured model and show the real response (or error)."""

    template_name = 'registry/model_try.html'

    def _render(self, request, endpoint, form, result=None, preview=None):
        context = {'endpoint': endpoint, 'form': form, 'result': result, 'preview': preview,
                   'supported': services.supports_invoke(endpoint), 'accepts_image': services.supports_image(endpoint)}
        return render(request, self.template_name, context)

    def get(self, request, pk):
        endpoint = get_object_or_404(ModelEndpoint, pk=pk)
        form = TryModelForm(initial={'prompt': _DEFAULT_PROMPTS.get(endpoint.model_type, '')})
        return self._render(request, endpoint, form)

    def post(self, request, pk):
        endpoint = get_object_or_404(ModelEndpoint, pk=pk)
        form = TryModelForm(request.POST, request.FILES)
        if not form.is_valid() or not services.supports_invoke(endpoint):
            return self._render(request, endpoint, form)
        image = preview = None
        upload = form.cleaned_data.get('image')
        if upload and services.supports_image(endpoint):
            image = (upload.content_type, upload.read())
            if len(image[1]) <= 2 * 1024 * 1024:  # echo small images back next to the answer
                preview = services.image_data_url(*image)
        result = services.invoke_model(endpoint, form.cleaned_data['prompt'], form.documents_list(), image=image)
        return self._render(request, endpoint, form, result, preview)
