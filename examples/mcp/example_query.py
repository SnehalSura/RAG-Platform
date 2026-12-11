"""Ask questions of a RAG Instance through MCP.

    python example_query.py "pdf-mineru" "What is the part number of the HPE 25Gb SFP28 1m cable?"

Tools used: list_instances, retrieve, ask.
Works for every role: an End User only sees the Instances they were given access to.
"""
import sys

from mcp_client import RagMcp

instance_name = sys.argv[1] if len(sys.argv) > 1 else None
question = sys.argv[2] if len(sys.argv) > 2 else 'What is this about?'

rag = RagMcp()

# 1. Which Instances can I use?
instances = rag.call('list_instances')['data']
print('Instances you can chat with:')
for item in instances:
    print(f'  [{item["id"]}] {item["name"]} - {item["ready_count"]}/{item["document_count"]} documents ready')
if not instances:
    sys.exit('No Instances available to this user.')
instance = next((i for i in instances if i['name'] == instance_name), instances[0])
print(f'\nUsing "{instance["name"]}".')

# 2. Retrieval only: the ranked passages, without writing an answer
found = rag.call('retrieve', instance=instance['id'], query=question, limit=3)['data']
print(f'\nTop passages for: {question}')
for hit in found['hits']:
    where = f' ({hit["location"]})' if hit['location'] else ''
    print(f'  #{hit["rank"]} {hit["document"]}{where}  score {hit["score"]}')
    print(f'      {hit["text"][:120].strip()!r}')

# 3. The full RAG answer, with sources grouped by document
reply = rag.call('ask', instance=instance['id'], question=question)['data']
message = reply['message']
print(f'\nAnswer: {message["content"]}')
for source in message['sources']:
    refs = ', '.join(p['ref'] for p in source['passages'])
    print(f'  source: {source["document"]} [{refs}]')

# 4. A follow-up in the same conversation: pass the session id back
follow_up = rag.call('ask', instance=instance['id'], question='Summarise that in one sentence.', session=reply['session'])
print(f'\nFollow-up: {follow_up["data"]["message"]["content"]}')
