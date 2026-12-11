from django.contrib import messages
from django.shortcuts import get_object_or_404, redirect
from django.views import View

from instances.ui_views import ManagerRequiredMixin

from . import services
from .models import Document


class DocumentUploadView(ManagerRequiredMixin, View):
    http_method_names = ['post']

    def post(self, request, pk):
        instance = self.get_instance(pk)
        files = request.FILES.getlist('files')
        if not files:
            messages.error(request, 'Choose at least one file to upload.')
            return redirect('instance_detail', pk=pk)
        stored = 0
        for file in files:
            try:
                services.upload_document(instance, file, request.user)
                stored += 1
            except services.UploadError as exc:
                messages.error(request, str(exc))
        if stored:
            messages.success(request, f'Uploaded {stored} file{"s" if stored != 1 else ""}.')
        return redirect('instance_detail', pk=pk)


class DocumentReprocessUIView(ManagerRequiredMixin, View):
    http_method_names = ['post']

    def post(self, request, pk, doc_id):
        instance = self.get_instance(pk)
        document = get_object_or_404(Document, pk=doc_id, instance=instance)
        services.queue_processing(document)
        messages.success(request, f'Processing "{document.original_name}" again.')
        return redirect('instance_detail', pk=pk)


class DocumentDeleteView(ManagerRequiredMixin, View):
    http_method_names = ['post']

    def post(self, request, pk, doc_id):
        instance = self.get_instance(pk)
        document = get_object_or_404(Document, pk=doc_id, instance=instance)
        name = document.original_name
        document.delete()
        messages.success(request, f'Deleted "{name}".')
        return redirect('instance_detail', pk=pk)
