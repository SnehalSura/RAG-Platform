"""Validate and normalise one file-type configuration against the catalog.

Input (what the wizard produces for one selected file type):
    {
      "file_type": "pdf", "approach_id": "advanced_docling",
      "options": {...},
      "chunking": {"strategy": "semantic", "params": {...}},
      "retrieval": {"strategy": "similarity", "params": {...}},
      "reranking": {"params": {"top_n": 5}},
      "models": {"embedding": 3, "reranker": 4}
    }
Output: (normalised_config, errors) where errors maps a dotted field path to a message.
Defaults are filled in and parts the approach does not use are rejected, not silently dropped.
"""
from __future__ import annotations

from . import registry
from .definitions.base import RERANKING_OPTIONS
from .services import CatalogState
from .specs import normalize_options


def _cross_checks(params, errors, prefix):
    size, overlap = params.get('chunk_size'), params.get('chunk_overlap')
    if size is not None and overlap is not None and overlap >= size:
        errors[f'{prefix}.chunk_overlap'] = 'Overlap must be smaller than the chunk size.'
    parent, child = params.get('parent_chunk_size'), params.get('child_chunk_size')
    if parent is not None and child is not None and child >= parent:
        errors[f'{prefix}.child_chunk_size'] = 'Child chunks must be smaller than parent chunks.'
    low, high = params.get('min_speakers'), params.get('max_speakers')
    if low is not None and high is not None and low > high:
        errors[f'{prefix}.max_speakers'] = 'Maximum speakers must be at least the minimum.'
    window, win_overlap = params.get('window_seconds'), params.get('overlap_seconds')
    if window is not None and win_overlap is not None and win_overlap >= window:
        errors[f'{prefix}.overlap_seconds'] = 'Overlap must be shorter than the window.'
    fetch_k, top_k = params.get('fetch_k'), params.get('top_k')
    if fetch_k is not None and top_k is not None and fetch_k < top_k:
        errors[f'{prefix}.fetch_k'] = 'Candidates must be at least Top K.'


def _merge(errors, prefix, part_errors):
    for key, message in part_errors.items():
        errors[f'{prefix}.{key}'] = message


def _validate_choice_block(block, allowed_specs, errors, prefix, *, required, label):
    """Shared by `chunking` and `retrieval`: {strategy, params} against enabled specs."""
    if not allowed_specs:
        if block:
            errors[prefix] = f'This approach does not use {label}.'
        return None
    if not block:
        if required:
            errors[prefix] = f'Choose a {label} strategy.'
        return None
    strategy = block.get('strategy')
    spec = next((s for s in allowed_specs if s.id == strategy), None)
    if spec is None:
        allowed = ', '.join(s.id for s in allowed_specs)
        errors[f'{prefix}.strategy'] = f'Not available. Choose one of: {allowed}.'
        return None
    params, part_errors = normalize_options(spec.options, block.get('params'))
    _merge(errors, f'{prefix}.params', part_errors)
    _cross_checks(params, errors, f'{prefix}.params')
    return {'strategy': spec.id, 'params': params}


def validate_config(config, state=None):
    state = state or CatalogState()
    errors = {}
    config = config or {}

    file_type = config.get('file_type')
    approach = registry.APPROACHES.get(config.get('approach_id'))
    if file_type not in registry.FILE_TYPES:
        return None, {'file_type': 'Unknown file type.'}
    if approach is None or file_type not in approach.file_types:
        return None, {'approach_id': 'Unknown approach for this file type.'}
    reasons = state.unavailable_reasons(approach, file_type)
    if reasons:
        return None, {'approach_id': 'Not available: ' + ' '.join(reasons)}

    options, option_errors = normalize_options(approach.options, config.get('options'), file_type=file_type)
    _merge(errors, 'options', option_errors)
    _cross_checks(options, errors, 'options')

    chunking = _validate_choice_block(
        config.get('chunking'), state.chunkers(approach), errors, 'chunking',
        required=True, label='chunking',
    )
    retrieval = _validate_choice_block(
        config.get('retrieval'), state.retrieval_strategies(approach), errors, 'retrieval',
        required=True, label='retrieval',
    )

    models = _validate_models(approach, config.get('models') or {}, state, errors)

    reranking = None
    wants_rerank = 'reranker' in models
    given = config.get('reranking')
    if given and not approach.supports_reranking:
        errors['reranking'] = 'This approach does not support reranking.'
    elif given and not wants_rerank:
        errors['reranking'] = 'Select a reranker model to configure reranking.'
    elif wants_rerank:
        params, part_errors = normalize_options(RERANKING_OPTIONS, (given or {}).get('params'))
        _merge(errors, 'reranking.params', part_errors)
        reranking = {'params': params}

    if errors:
        return None, errors
    return {
        'file_type': file_type, 'approach_id': approach.id, 'options': options,
        'chunking': chunking, 'retrieval': retrieval, 'reranking': reranking, 'models': models,
    }, {}


def _validate_models(approach, given, state, errors):
    models = {}
    known = {r.role for r in approach.model_roles}
    for role_name in given:
        if role_name not in known:
            errors[f'models.{role_name}'] = 'Not used by this approach.'
    for role in approach.model_roles:
        value = given.get(role.role)
        if value in (None, ''):
            if role.required:
                errors[f'models.{role.role}'] = f'Select a model for: {role.label}.'
            continue
        endpoint = state.models_by_id.get(value) if isinstance(value, int) and not isinstance(value, bool) else None
        if endpoint is None or endpoint.model_type not in role.model_types:
            errors[f'models.{role.role}'] = 'Select an active model of the right type.'
            continue
        models[role.role] = endpoint.pk
    return models
