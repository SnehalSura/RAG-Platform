import json

from django import forms
from django.db import transaction

from .models import Certificate, ModelEndpoint
from .validators import validate_pem

_CERT_SLOTS = (
    # (field prefix, Certificate.Kind, label)
    ('ca', Certificate.Kind.CA, 'CA certificate'),
    ('client_cert', Certificate.Kind.CLIENT_CERT, 'Client certificate'),
    ('client_key', Certificate.Kind.CLIENT_KEY, 'Client private key'),
)


class ModelEndpointForm(forms.ModelForm):
    api_key = forms.CharField(
        required=False,
        widget=forms.PasswordInput(render_value=False, attrs={'autocomplete': 'new-password'}),
        help_text='Sent as "Authorization: Bearer ...". Leave blank to keep the current key.',
    )
    clear_api_key = forms.BooleanField(required=False, label='Remove stored API key')
    config = forms.CharField(
        required=False,
        widget=forms.Textarea(attrs={'rows': 4}),
        help_text='JSON object with model-specific settings, e.g. {"dimension": 1024, "timeout": 30}.',
    )
    remove_certificates = forms.ModelMultipleChoiceField(
        queryset=Certificate.objects.none(),
        required=False,
        widget=forms.CheckboxSelectMultiple,
        label='Attached certificates',
        help_text='Tick the ones to remove when you save.',
    )

    # Certificates can be pasted or uploaded right here. One pair of fields per kind.
    ca_pem = forms.CharField(required=False, widget=forms.Textarea(attrs={'rows': 5, 'spellcheck': 'false'}))
    ca_file = forms.FileField(required=False)
    client_cert_pem = forms.CharField(required=False, widget=forms.Textarea(attrs={'rows': 5, 'spellcheck': 'false'}))
    client_cert_file = forms.FileField(required=False)
    client_key_pem = forms.CharField(required=False, widget=forms.Textarea(attrs={'rows': 5, 'spellcheck': 'false'}))
    client_key_file = forms.FileField(required=False)

    class Meta:
        model = ModelEndpoint
        fields = [
            'name', 'model_type', 'provider', 'model_id', 'endpoint_url', 'api_key', 'clear_api_key',
            'verify_ssl', 'config', 'is_active',
        ]
        labels = {'verify_ssl': 'Verify the server\'s SSL certificate'}
        help_texts = {
            'verify_ssl': 'Keep on in production. Turn off only for self-signed endpoints you cannot add a CA for.',
        }

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.instance.pk:
            self.initial['config'] = json.dumps(self.instance.config, indent=2)
            self.fields['remove_certificates'].queryset = self.instance.certificates.all()
        else:
            self.initial['config'] = '{}'
            self.fields.pop('clear_api_key')
            self.fields.pop('remove_certificates')

    # --- validation -------------------------------------------------------------------------
    def clean_config(self):
        raw = self.cleaned_data.get('config') or '{}'
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise forms.ValidationError(f'Invalid JSON: {exc}')
        if not isinstance(value, dict):
            raise forms.ValidationError('Config must be a JSON object.')
        return value

    def _new_pem(self, prefix):
        """PEM text for a slot: uploaded file wins over pasted text. '' when neither was given."""
        upload = self.cleaned_data.get(f'{prefix}_file')
        if upload:
            try:
                return upload.read().decode('utf-8').strip()
            except UnicodeDecodeError:
                self.add_error(f'{prefix}_file', 'File is not a text PEM file.')
                return ''
        return (self.cleaned_data.get(f'{prefix}_pem') or '').strip()

    def clean(self):
        cleaned = super().clean()
        self.new_pems = {}
        for prefix, kind, _label in _CERT_SLOTS:
            pem = self._new_pem(prefix)
            if not pem:
                continue
            try:
                validate_pem(kind, pem)
            except forms.ValidationError as exc:
                self.add_error(f'{prefix}_file' if cleaned.get(f'{prefix}_file') else f'{prefix}_pem', exc)
                continue
            self.new_pems[kind] = pem

        if not self.errors:
            self._check_client_pair(cleaned)
        return cleaned

    def _check_client_pair(self, cleaned):
        """Mutual TLS needs a client certificate AND its key. Judge the state after this save."""
        kept = set()
        if self.instance.pk:
            removed = set(cleaned.get('remove_certificates') or [])
            kept = {c.kind for c in self.instance.certificates.all() if c not in removed}
        final = kept | set(self.new_pems)
        has_cert, has_key = Certificate.Kind.CLIENT_CERT in final, Certificate.Kind.CLIENT_KEY in final
        if has_cert != has_key:
            missing = 'private key' if has_cert else 'certificate'
            field = 'client_key_pem' if has_cert else 'client_cert_pem'
            self.add_error(field, f'A client certificate needs its matching {missing} too.')

    # --- saving -----------------------------------------------------------------------------
    @transaction.atomic
    def save(self, commit=True, user=None):
        endpoint = super().save(commit=False)
        new_key = self.cleaned_data.get('api_key')
        if new_key:
            endpoint.api_key = new_key
        elif self.cleaned_data.get('clear_api_key'):
            endpoint.api_key = ''
        elif self.instance.pk:  # blank password field must not wipe the stored key
            endpoint.api_key = ModelEndpoint.objects.get(pk=self.instance.pk).api_key
        if user and not endpoint.pk:
            endpoint.created_by = user
        endpoint.save()
        self._apply_certificates(endpoint, user)
        return endpoint

    def _apply_certificates(self, endpoint, user):
        removed = list(self.cleaned_data.get('remove_certificates') or [])
        # A new client cert/key replaces the old one; CA certs are added to the trust bundle.
        for certificate in endpoint.certificates.exclude(kind=Certificate.Kind.CA):
            if certificate.kind in self.new_pems and certificate not in removed:
                removed.append(certificate)
        for certificate in removed:
            endpoint.certificates.remove(certificate)
            if not certificate.endpoints.exists():  # nothing else uses it: don't leave key material behind
                certificate.delete()

        labels = {kind: label for _prefix, kind, label in _CERT_SLOTS}
        for kind, pem in self.new_pems.items():
            certificate = Certificate.objects.create(
                name=self._unique_cert_name(f'{endpoint.name} - {labels[kind]}'),
                kind=kind, pem=pem, created_by=user,
            )
            endpoint.certificates.add(certificate)

    @staticmethod
    def _unique_cert_name(base):
        name, n = base[:110], 1
        while Certificate.objects.filter(name=name).exists():
            n += 1
            name = f'{base[:105]} ({n})'
        return name


class TryModelForm(forms.Form):
    image = forms.FileField(
        label='Image', required=False,
        help_text='PNG, JPEG, WebP or GIF, up to 8 MB. Sent together with the prompt.',
        widget=forms.ClearableFileInput(attrs={'accept': 'image/png,image/jpeg,image/webp,image/gif'}),
    )
    prompt = forms.CharField(
        label='Sample prompt', max_length=4000, widget=forms.Textarea(attrs={'rows': 4}),
    )
    documents = forms.CharField(
        label='Documents to rank', required=False, widget=forms.Textarea(attrs={'rows': 4}),
        help_text='One per line. Leave blank to use built-in sample documents. Used by rerankers only.',
    )

    def clean_image(self):
        from . import services

        upload = self.cleaned_data.get('image')
        if not upload:
            return None
        if upload.content_type not in services.IMAGE_TYPES:
            raise forms.ValidationError('Upload a PNG, JPEG, WebP or GIF image.')
        if upload.size > services.MAX_IMAGE_BYTES:
            raise forms.ValidationError('The image is larger than 8 MB.')
        return upload

    def documents_list(self):
        return [line.strip() for line in (self.cleaned_data.get('documents') or '').splitlines() if line.strip()]
