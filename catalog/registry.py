"""In-process registries. Adding a new approach later = one `register_approach(...)` call."""
from __future__ import annotations

from .specs import ApproachSpec, ChunkerSpec, FileTypeSpec, RetrievalSpec

FILE_TYPES: dict = {}
CHUNKERS: dict = {}
RETRIEVAL_STRATEGIES: dict = {}
APPROACHES: dict = {}


def _register(store, spec):
    if spec.id in store:
        raise ValueError(f'Duplicate catalog id: {spec.id}')
    store[spec.id] = spec
    return spec


def register_file_type(spec: FileTypeSpec):
    return _register(FILE_TYPES, spec)


def register_chunker(spec: ChunkerSpec):
    return _register(CHUNKERS, spec)


def register_retrieval(spec: RetrievalSpec):
    return _register(RETRIEVAL_STRATEGIES, spec)


def register_approach(spec: ApproachSpec):
    for file_type in spec.file_types:
        if file_type not in FILE_TYPES:
            raise ValueError(f'{spec.id}: unknown file type {file_type}')
    for chunker in spec.chunkers:
        if chunker not in CHUNKERS:
            raise ValueError(f'{spec.id}: unknown chunker {chunker}')
    for strategy in spec.retrieval_strategies:
        if strategy not in RETRIEVAL_STRATEGIES:
            raise ValueError(f'{spec.id}: unknown retrieval strategy {strategy}')
    return _register(APPROACHES, spec)


def unregister_approach(approach_id):
    """For tests / plugins that need to remove an approach."""
    APPROACHES.pop(approach_id, None)


def approaches_for(file_type):
    return [a for a in APPROACHES.values() if file_type in a.file_types]
