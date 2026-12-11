"""Static metadata describing what the platform can do. No processing logic lives here.

An *approach* is one way of turning a file type into searchable vectors (e.g. Docling parsing,
ColPali, STT + diarization). Each approach declares the options, chunkers, retrieval strategies and
Admin-registered model roles it needs, so the UI and the API validator can be driven entirely by it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple

OPTION_TYPES = ('int', 'float', 'bool', 'string', 'text', 'choice')


@dataclass(frozen=True)
class OptionSpec:
    key: str
    label: str
    type: str
    default: Any = None
    required: bool = False
    min: Optional[float] = None
    max: Optional[float] = None
    choices: Tuple[Tuple[str, str], ...] = ()  # (value, label)
    help: str = ''
    file_types: Tuple[str, ...] = ()  # show only for these file types; empty = all

    def __post_init__(self):
        assert self.type in OPTION_TYPES, self.type

    def applies_to(self, file_type):
        return not self.file_types or file_type in self.file_types

    def to_dict(self):
        return {
            'key': self.key, 'label': self.label, 'type': self.type, 'default': self.default,
            'required': self.required, 'min': self.min, 'max': self.max, 'help': self.help,
            'choices': [{'value': v, 'label': label} for v, label in self.choices],
        }

    def normalize(self, value):
        """Return the cleaned value or raise ValueError with a user-facing message."""
        t = self.type
        if t == 'bool':
            if not isinstance(value, bool):
                raise ValueError('Must be true or false.')
            return value
        if t in ('int', 'float'):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError('Must be a number.')
            if t == 'int':
                if isinstance(value, float) and not value.is_integer():
                    raise ValueError('Must be a whole number.')
                value = int(value)
            else:
                value = float(value)
            if self.min is not None and value < self.min:
                raise ValueError(f'Must be at least {self.min:g}.')
            if self.max is not None and value > self.max:
                raise ValueError(f'Must be at most {self.max:g}.')
            return value
        if not isinstance(value, str):
            raise ValueError('Must be text.')
        value = value.strip()
        if t == 'choice':
            if value not in {v for v, _ in self.choices}:
                raise ValueError('Must be one of: ' + ', '.join(v for v, _ in self.choices) + '.')
        elif self.required and not value:
            raise ValueError('This field is required.')
        return value


def normalize_options(specs, values, *, file_type=None):
    """Validate `values` against `specs`. Returns (normalized_dict, {key: error_message})."""
    values = values or {}
    applicable = [s for s in specs if file_type is None or s.applies_to(file_type)]
    known = {s.key for s in applicable}
    errors = {key: 'Unknown option.' for key in values if key not in known}
    result = {}
    for spec in applicable:
        if spec.key in values and values[spec.key] not in (None, ''):
            try:
                result[spec.key] = spec.normalize(values[spec.key])
            except ValueError as exc:
                errors[spec.key] = str(exc)
        elif spec.required and spec.default in (None, ''):
            errors[spec.key] = 'This field is required.'
        elif spec.default is not None:
            result[spec.key] = spec.default
    return result, errors


@dataclass(frozen=True)
class FileTypeSpec:
    id: str
    label: str
    extensions: Tuple[str, ...]
    description: str = ''


@dataclass(frozen=True)
class ChunkerSpec:
    id: str
    name: str
    description: str
    options: Tuple[OptionSpec, ...] = ()


@dataclass(frozen=True)
class RetrievalSpec:
    id: str
    name: str
    description: str
    options: Tuple[OptionSpec, ...] = ()


@dataclass(frozen=True)
class ModelRole:
    """A slot an approach needs filled with an Admin-registered model."""

    role: str
    label: str
    model_types: Tuple[str, ...]  # acceptable ModelEndpoint.model_type values
    required: bool = True
    help: str = ''


@dataclass(frozen=True)
class ApproachSpec:
    id: str
    name: str
    description: str
    category: str  # basic_parsing | advanced_parsing | visual | vlm | audio | video | tabular
    file_types: Tuple[str, ...]
    model_roles: Tuple[ModelRole, ...] = ()
    options: Tuple[OptionSpec, ...] = ()
    chunkers: Tuple[str, ...] = ()  # allowed chunker ids; empty = approach does no chunking
    retrieval_strategies: Tuple[str, ...] = ()  # allowed ids; empty = fixed built-in retrieval
    uses_parsing: bool = True
    uses_embedding_config: bool = True
    reference_url: str = ''
    note: str = ''
    implemented: bool = False  # True once the processing pipeline for this approach exists
    default_score_threshold: float = None  # overrides the catalog default Minimum score for this approach

    @property
    def uses_chunking(self):
        return bool(self.chunkers)

    @property
    def supports_reranking(self):
        return any(r.role == 'reranker' for r in self.model_roles)

    def role(self, name):
        return next((r for r in self.model_roles if r.role == name), None)
