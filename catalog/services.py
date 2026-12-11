"""What is actually offered right now: static catalog + Admin toggles + registered models."""
from __future__ import annotations

from collections import defaultdict

from registry.models import ModelEndpoint

from . import registry
from .models import CatalogToggle


class CatalogState:
    """Snapshot of Admin toggles and active models. Build once per request (two queries)."""

    def __init__(self):
        self.disabled = {
            (t.kind, t.key) for t in CatalogToggle.objects.filter(enabled=False)
        }
        self.models_by_type = defaultdict(list)
        for endpoint in ModelEndpoint.objects.filter(is_active=True).order_by('name'):
            self.models_by_type[endpoint.model_type].append(endpoint)
        self.models_by_id = {e.pk: e for items in self.models_by_type.values() for e in items}

    # --- toggles
    def is_enabled(self, kind, key):
        return (kind, key) not in self.disabled

    def chunkers(self, approach):
        return [registry.CHUNKERS[c] for c in approach.chunkers if self.is_enabled('chunker', c)]

    def retrieval_strategies(self, approach):
        return [registry.RETRIEVAL_STRATEGIES[r] for r in approach.retrieval_strategies
                if self.is_enabled('retrieval', r)]

    # --- models
    def candidates(self, role):
        return [e for t in role.model_types for e in self.models_by_type.get(t, [])]

    # --- availability
    def unavailable_reasons(self, approach, file_type=None):
        """Why the approach cannot be offered (empty list = available)."""
        reasons = []
        if not self.is_enabled('approach', approach.id):
            reasons.append('Disabled by an administrator.')
        types = [file_type] if file_type else list(approach.file_types)
        if not any(self.is_enabled('file_type', t) for t in types):
            reasons.append('File type is disabled.')
        for role in approach.model_roles:
            if role.required and not self.candidates(role):
                needed = ' / '.join(role.model_types)
                reasons.append(f'Register an active "{needed}" model ({role.label}).')
        if approach.uses_chunking and not self.chunkers(approach):
            reasons.append('No chunking strategy is enabled for this approach.')
        if approach.retrieval_strategies and not self.retrieval_strategies(approach):
            reasons.append('No retrieval strategy is enabled for this approach.')
        return reasons

    def available_approaches(self, file_type):
        if not self.is_enabled('file_type', file_type):
            return []
        return [a for a in registry.approaches_for(file_type) if not self.unavailable_reasons(a, file_type)]


# --- serialisation ----------------------------------------------------------------------------
def _options(specs, file_type=None):
    return [s.to_dict() for s in specs if file_type is None or s.applies_to(file_type)]


def _retrieval_options(specs, approach):
    """Retrieval options, with the approach's own default Minimum score when it has one (short questions score low
    against long transcripts and descriptions, so those approaches start lower)."""
    options = _options(specs)
    if approach.default_score_threshold is not None:
        for option in options:
            if option['key'] == 'score_threshold':
                option['default'] = approach.default_score_threshold
    return options


def serialize_approach(approach, state, file_type=None):
    from .definitions.base import RERANKING_OPTIONS  # local: avoids import cycle at app load

    return {
        'id': approach.id,
        'name': approach.name,
        'description': approach.description,
        'category': approach.category,
        'file_types': list(approach.file_types),
        'reference_url': approach.reference_url,
        'note': approach.note,
        'implemented': approach.implemented,
        'uses': {
            'parsing': approach.uses_parsing,
            'chunking': approach.uses_chunking,
            'embedding': approach.uses_embedding_config,
            'retrieval': bool(approach.retrieval_strategies),
            'reranking': approach.supports_reranking,
        },
        'options': _options(approach.options, file_type),
        'chunkers': [
            {'id': c.id, 'name': c.name, 'description': c.description, 'options': _options(c.options)}
            for c in state.chunkers(approach)
        ],
        'retrieval_strategies': [
            {'id': r.id, 'name': r.name, 'description': r.description,
             'options': _retrieval_options(r.options, approach)}
            for r in state.retrieval_strategies(approach)
        ],
        'reranking_options': _options(RERANKING_OPTIONS) if approach.supports_reranking else [],
        'model_roles': [
            {
                'role': r.role, 'label': r.label, 'required': r.required, 'help': r.help,
                'model_types': list(r.model_types),
                'candidates': [{'id': e.pk, 'name': e.name, 'model_id': e.model_id} for e in state.candidates(r)],
            }
            for r in approach.model_roles
        ],
    }


def serialize_file_type(spec, state):
    return {
        'id': spec.id,
        'label': spec.label,
        'extensions': list(spec.extensions),
        'description': spec.description,
        'enabled': state.is_enabled('file_type', spec.id),
        'available_approaches': len(state.available_approaches(spec.id)),
    }


def build_tree(state):
    """Everything the Create Instance wizard needs in one payload (available entries only)."""
    tree = []
    for spec in registry.FILE_TYPES.values():
        approaches = state.available_approaches(spec.id)
        if approaches:
            entry = serialize_file_type(spec, state)
            entry['approaches'] = [serialize_approach(a, state, spec.id) for a in approaches]
            tree.append(entry)
    return tree


def build_admin_overview(state):
    """Admin view: every entry with its switch and, for approaches, why it is unavailable."""
    def entry(kind, spec):
        return {'kind': kind, 'key': spec.id, 'name': getattr(spec, 'name', None) or spec.label,
                'enabled': state.is_enabled(kind, spec.id)}

    approaches = []
    for approach in registry.APPROACHES.values():
        item = entry('approach', approach)
        item.update(file_types=list(approach.file_types), category=approach.category,
                    unavailable_reasons=state.unavailable_reasons(approach))
        approaches.append(item)
    return {
        'file_types': [entry('file_type', s) for s in registry.FILE_TYPES.values()],
        'approaches': approaches,
        'chunkers': [entry('chunker', s) for s in registry.CHUNKERS.values()],
        'retrieval_strategies': [entry('retrieval', s) for s in registry.RETRIEVAL_STRATEGIES.values()],
    }


KIND_REGISTRIES = {
    'file_type': registry.FILE_TYPES,
    'approach': registry.APPROACHES,
    'chunker': registry.CHUNKERS,
    'retrieval': registry.RETRIEVAL_STRATEGIES,
}


def set_toggle(kind, key, enabled):
    """Raises KeyError for unknown entries."""
    if key not in KIND_REGISTRIES[kind]:
        raise KeyError(key)
    CatalogToggle.objects.update_or_create(kind=kind, key=key, defaults={'enabled': enabled})
