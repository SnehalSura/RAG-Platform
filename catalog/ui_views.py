from django.contrib import messages
from django.http import Http404
from django.shortcuts import redirect, render
from django.urls import reverse
from django.views import View

from accounts.mixins import AdminRequiredMixin

from . import services

_SECTIONS = (
    ('file_types', 'File types', 'Turn a file type off to stop it being used in new Instances.'),
    ('approaches', 'RAG approaches', 'An approach is offered only when it is enabled and every required model type has an active registered model.'),
    ('chunkers', 'Chunking strategies', 'Disabled strategies disappear from the Instance wizard.'),
    ('retrieval_strategies', 'Retrieval strategies', 'Disabled strategies disappear from the Instance wizard.'),
)


_ICONS = {  # SVG path data, drawn with the shared stroke style
    'file_types': '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>',
    'approaches': '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 12 10 5 10-5"/><path d="m2 17 10 5 10-5"/>',
    'chunkers': '<path d="M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z"/>',
    'retrieval_strategies': '<circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/>',
}


# toggle `kind` -> section id on the page
_SECTION_FOR_KIND = {'file_type': 'file_types', 'approach': 'approaches',
                     'chunker': 'chunkers', 'retrieval': 'retrieval_strategies'}


class CatalogAdminView(AdminRequiredMixin, View):
    template_name = 'catalog/catalog_admin.html'

    def get(self, request):
        overview = services.build_admin_overview(services.CatalogState())
        open_section = request.GET.get('open', '')
        sections = []
        for key, title, help_text in _SECTIONS:
            items = overview[key]
            sections.append({
                'id': key, 'title': title, 'help': help_text, 'items': items, 'icon': _ICONS[key],
                'total': len(items),
                'enabled': sum(1 for i in items if i['enabled']),
                'not_offered': sum(1 for i in items if i['enabled'] and i.get('unavailable_reasons')),
                'open': key == open_section,
            })
        return render(request, self.template_name, {'sections': sections})


class CatalogToggleView(AdminRequiredMixin, View):
    http_method_names = ['post']

    def post(self, request):
        kind, key = request.POST.get('kind', ''), request.POST.get('key', '')
        enabled = request.POST.get('enabled') == '1'
        if kind not in services.KIND_REGISTRIES:
            raise Http404
        try:
            services.set_toggle(kind, key, enabled)
        except KeyError:
            raise Http404
        messages.success(request, f'{key} is now {"enabled" if enabled else "disabled"}.')
        return redirect(f"{reverse('catalog_admin_page')}?open={_SECTION_FOR_KIND[kind]}")
