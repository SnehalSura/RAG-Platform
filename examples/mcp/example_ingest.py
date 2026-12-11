"""Upload a file into an Instance through MCP and follow its processing.

    python example_ingest.py <instance id> path/to/file.pdf

Tools used: upload_document, list_jobs, get_document, get_document_chunks (Admin or Developer; Developers only for their
own Instances). The Instance must accept the file's type (it must have that file type configured).
"""
import base64
import os
import sys
import time

from mcp_client import McpError, RagMcp

if len(sys.argv) < 3:
    sys.exit(__doc__)
instance_id, path = int(sys.argv[1]), sys.argv[2]

rag = RagMcp()

# 1. Upload. The file travels base64 encoded inside the JSON request.
with open(path, 'rb') as handle:
    content = base64.b64encode(handle.read()).decode()
try:
    reply = rag.call('upload_document', instance_id=instance_id, filename=os.path.basename(path), content_base64=content)
except McpError as error:
    sys.exit(f'Upload refused: {error}')
document = reply['data']['uploaded'][0]
print(f'Uploaded "{document["name"]}" as document {document["id"]} (status: {document["status"]})')

# 2. Parsing, chunking, embedding and indexing run in the background: poll the job.
while True:
    job = rag.call('list_jobs', document=document['id'])['data'][0]
    print(f'  {job["status"]:<10} stage={job["stage"] or "-":<7} {job["progress"]}%')
    if job['status'] in ('succeeded', 'failed'):
        break
    time.sleep(3)
if job['status'] == 'failed':
    sys.exit(f'Processing failed: {job["error"]}')

# 3. Look at what was produced.
print(f'\nReady: {rag.call("get_document", document_id=document["id"])["data"]["chunk_count"]} chunks. First chunks:')
for chunk in rag.call('get_document_chunks', document_id=document['id'], limit=3)['data']['results']:
    print(f'  chunk {chunk["index"] + 1}: {chunk["text"][:100].strip()!r} {chunk["metadata"]}')

print(f'\nTo remove it again:  rag.call("delete_document", document_id={document["id"]})')
