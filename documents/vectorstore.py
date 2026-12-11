"""Milvus access. One collection per Instance and file type; vectors only. Text stays in PostgreSQL."""
from django.conf import settings
from pymilvus import DataType, MilvusClient

from .pipeline import PipelineError

_client = None


def get_client():
    global _client
    if _client is None:
        _client = MilvusClient(uri=settings.MILVUS_URI)
    return _client


def collection_name(instance_id, file_type):
    return f'inst_{instance_id}_{file_type}'


def ensure_collection(name, dimension):
    """Create the collection on first use. A different vector size than the stored one is an error."""
    client = get_client()
    if client.has_collection(name):
        for field in client.describe_collection(name)['fields']:
            if field['name'] == 'vector':
                existing = int(field['params']['dim'])
                if existing != dimension:
                    raise PipelineError(
                        f'The embedding model now returns {dimension}-dimension vectors but this Instance\'s '
                        f'{name.rsplit("_", 1)[-1]} index uses {existing}. Re-create the Instance or delete its documents first.')
        return
    schema = MilvusClient.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field('id', DataType.INT64, is_primary=True, auto_id=True)
    schema.add_field('vector', DataType.FLOAT_VECTOR, dim=dimension)
    schema.add_field('chunk_id', DataType.INT64)
    schema.add_field('document_id', DataType.INT64)
    index = client.prepare_index_params()
    index.add_index('vector', index_type='HNSW', metric_type='COSINE', params={'M': 16, 'efConstruction': 200})
    client.create_collection(name, schema=schema, index_params=index)


def insert(name, rows, batch=500):
    client = get_client()
    for start in range(0, len(rows), batch):
        client.insert(name, rows[start:start + batch])


def search(name, vector, limit, with_vectors=False):
    """Nearest chunks: [{'chunk_id', 'document_id', 'score', 'vector'?}], best first (score = cosine similarity)."""
    client = get_client()
    if not client.has_collection(name):
        return []
    fields = ['chunk_id', 'document_id'] + (['vector'] if with_vectors else [])
    hits = client.search(name, data=[vector], limit=limit, output_fields=fields, consistency_level='Strong')[0]
    results = []
    for hit in hits:
        entity = hit['entity']
        item = {'chunk_id': entity['chunk_id'], 'document_id': entity['document_id'], 'score': float(hit['distance'])}
        if with_vectors:
            item['vector'] = entity['vector']
        results.append(item)
    return results


def delete_document(name, document_id):
    client = get_client()
    if client.has_collection(name):
        client.delete(name, filter=f'document_id == {int(document_id)}')


def drop_instance_collections(instance_id):
    client = get_client()
    for name in client.list_collections():
        if name.startswith(f'inst_{int(instance_id)}_'):
            client.drop_collection(name)


def search_many(name, vectors, limit):
    """Nearest chunk ids for each of several query vectors: [[{'chunk_id', 'score'}, ...], ...] (one list per vector)."""
    client = get_client()
    if not client.has_collection(name):
        return [[] for _ in vectors]
    results = client.search(name, data=vectors, limit=limit, output_fields=['chunk_id'], consistency_level='Strong')
    return [[{'chunk_id': hit['entity']['chunk_id'], 'score': float(hit['distance'])} for hit in hits] for hits in results]


def fetch_vectors(name, chunk_ids, batch=12):
    """All stored vectors of the given chunks: {chunk_id: [[...], ...]}. Used for exact ColPali scoring."""
    client = get_client()
    found = {}
    ids = [int(c) for c in chunk_ids]
    for start in range(0, len(ids), batch):
        rows = client.query(name, filter=f'chunk_id in {ids[start:start + batch]}',
                            output_fields=['chunk_id', 'vector'], limit=16384, consistency_level='Strong')
        for row in rows:
            found.setdefault(row['chunk_id'], []).append(row['vector'])
    return found
