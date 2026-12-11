"""Document processing: parse -> chunk -> embed -> index (Milvus). Retrieval lives in documents.retrieval."""


class PipelineError(Exception):
    """A document could not be processed. The message is shown to the user."""
