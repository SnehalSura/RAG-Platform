"""Create a RAG Instance end to end through MCP (Admin or Developer): configure it, load a document, ask it a question.

    python example_create_instance.py path/to/notes.txt "What does the file say about refunds?"
    python example_create_instance.py path/to/notes.txt "..." --keep      # do not delete the Instance at the end
    python example_create_instance.py path/to/notes.txt "..." --share <user id>   # also let that user chat with it

Tools used: list_models, get_approach, validate_file_type_config, create_instance, upload_document, list_jobs, ask,
list_users, grant_instance_access, delete_instance.

The file must be a .txt file here (this example configures the "text" file type). For other file types call
`get_approach` with e.g. approach_id="colpali" or "vlm_caption" and file_type="pdf" / "image" to see what to send.
"""
import base64
import os
import sys
import time

from mcp_client import McpError, RagMcp

args = [a for a in sys.argv[1:] if not a.startswith('--')]
keep = '--keep' in sys.argv
share = int(sys.argv[sys.argv.index('--share') + 1]) if '--share' in sys.argv else None
if len(args) < 2 or (share is not None and args[-1] == str(share)):
    sys.exit(__doc__)
path, question = args[0], args[1]

rag = RagMcp()

# 1. Which models can I use? An Instance needs an answering LLM, and the text approach an embedding model.
models = rag.call('list_models')['data']
llm = next((m for m in models if m['model_type'] == 'llm' and m['is_active']), None)
embedding = next((m for m in models if m['model_type'] == 'embedding' and m['is_active']), None)
if not llm or not embedding:
    sys.exit('Register an active LLM and an embedding model first (Models & Endpoints).')
print(f'Answering model: {llm["name"]}   embedding model: {embedding["name"]}')

# 2. What does the approach accept? (The platform's catalog, the same data the "Create Instance" wizard shows.)
approach = rag.call('get_approach', approach_id='basic_parsing', file_type='text')['data']
print('Chunking choices:', ', '.join(c['id'] for c in approach['chunkers']))
print('Retrieval choices:', ', '.join(r['id'] for r in approach['retrieval_strategies']))

# 3. One file-type configuration: how to parse, chunk, embed and search .txt files.
config = {
    'file_type': 'text',
    'approach_id': 'basic_parsing',
    'chunking': {'strategy': 'fixed', 'params': {'chunk_size': 600}},
    'retrieval': {'strategy': 'similarity', 'params': {'top_k': 4, 'score_threshold': 0.35}},
    'models': {'embedding': embedding['id']},
}
checked = rag.call('validate_file_type_config', **config)['data']['config']   # defaults filled in; raises when invalid
print('Configuration is valid. Chunk size:', checked['chunking']['params']['chunk_size'])

# 4. Create the Instance. Nothing is saved if any part is invalid.
instance = rag.call('create_instance', name=f'MCP demo {int(time.time())}', description='Created through MCP',
                    llm=llm['id'], file_types=[config])['data']
print(f'Created Instance {instance["id"]}: {instance["name"]}')

try:
    # 5. Load a document and wait until it is indexed.
    with open(path, 'rb') as handle:
        content = base64.b64encode(handle.read()).decode()
    document = rag.call('upload_document', instance_id=instance['id'], filename=os.path.basename(path),
                        content_base64=content)['data']['uploaded'][0]
    while True:
        job = rag.call('list_jobs', document=document['id'])['data'][0]
        print(f'  processing: {job["status"]} {job["progress"]}%')
        if job['status'] in ('succeeded', 'failed'):
            break
        time.sleep(3)
    if job['status'] == 'failed':
        sys.exit(f'Processing failed: {job["error"]}')

    # 6. Ask it.
    reply = rag.call('ask', instance=instance['id'], question=question)['data']['message']
    print(f'\nQ: {question}\nA: {reply["content"]}')
    for source in reply['sources']:
        print('   source:', source['document'], [p['ref'] for p in source['passages']])

    # 7. Optionally let someone else chat with it ("Who can chat with this Instance").
    if share is not None:
        rag.call('grant_instance_access', instance_id=instance['id'], user=share)
        print(f'User {share} can now chat with this Instance.')
finally:
    if keep:
        print(f'\nKept Instance {instance["id"]}.')
    else:
        rag.call('delete_instance', instance_id=instance['id'])
        print(f'\nDeleted Instance {instance["id"]} again (use --keep to keep it).')
