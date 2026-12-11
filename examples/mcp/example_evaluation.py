"""Run a complete evaluation through MCP: build a dataset, score an Instance, compare two runs.

    python example_evaluation.py <instance id> [second instance id]

Tools used: list_evaluation_metrics, create_evaluation_dataset, add_evaluation_samples, start_evaluation,
get_evaluation_run, list_evaluation_runs, compare_evaluation_runs (Admin or Developer).

Edit SAMPLES to match the documents in your Instance. Give the second Instance id (for example the same documents with a
different approach) to compare two configurations on the same questions.
"""
import sys
import time

from mcp_client import RagMcp

if len(sys.argv) < 2:
    sys.exit(__doc__)
instance_ids = [int(arg) for arg in sys.argv[1:3]]

# Each sample: a question, and optionally the correct answer, the files that should be retrieved, and
# "unanswerable": True for questions the documents cannot answer (the right behaviour is then to say so).
SAMPLES = [
    {'question': 'What is the part number of the HPE 25Gb SFP28 to SFP28 1m Direct Attach Copper Cable?',
     'reference_answer': 'The part number is 844474-B21.', 'reference_documents': ['doc 1.pdf']},
    {'question': 'What is the length of the HPE 25Gb SFP28 to SFP28 5m cable?',
     'reference_answer': 'It is 5 metres (16.4 ft).', 'reference_documents': ['doc 1.pdf']},
    {'question': 'What is the capital of France?', 'unanswerable': True},
]
METRICS = ['faithfulness', 'answer_relevancy', 'context_precision', 'context_recall', 'answer_decision', 'hit_rate', 'mrr']

rag = RagMcp()

# 1. What can be measured?
catalogue = rag.call('list_evaluation_metrics')['data']
print('Metrics:', ', '.join(f'{m["key"]}{" (needs reference)" if m["needs_reference"] else ""}' for m in catalogue), '\n')

# 2. A dataset. (Use add_evaluation_samples to extend an existing one.)
dataset = rag.call('create_evaluation_dataset', name=f'MCP example {int(time.time())}',
                   description='Created by example_evaluation.py', samples=SAMPLES)['data']
print(f'Dataset {dataset["id"]} created with {dataset["sample_count"]} samples.')

# 3. One run per Instance. Runs happen in the background on the server.
run_ids = []
for number, instance_id in enumerate(instance_ids, 1):
    run = rag.call('start_evaluation', dataset=dataset['id'], instance=instance_id, metrics=METRICS,
                   name=f'MCP example, instance {instance_id}')['data']
    run_ids.append(run['id'])
    print(f'Started run {run["id"]} on "{run["instance_name"]}"')

# 4. Wait for them and print the scores.
for run_id in run_ids:
    while True:
        run = rag.call('get_evaluation_run', run_id=run_id)['data']
        print(f'  run {run_id}: {run["status"]} {run["progress"]}% {run["stage"]}')
        if run['status'] in ('completed', 'failed'):
            break
        time.sleep(5)
    if run['status'] == 'failed':
        sys.exit(f'Run {run_id} failed: {run["error"]}')
    print(f'\nRun {run_id} on "{run["instance_name"]}" - answered {run["summary"]["answered_rate"]:.0%} of questions, '
          f'{run["summary"]["avg_latency_ms"]} ms on average')
    for key, entry in run['summary']['metrics'].items():
        score = 'n/a' if entry['mean'] is None else f'{entry["mean"]:.2f}'
        print(f'  {key:<22} {score:>5}   (over {entry["count"]} questions)')
    for result in run['results']:
        flag = 'found' if result['found'] else 'not found'
        print(f'  - {result["question"][:60]:<60} {flag}')

# 5. Side by side.
if len(run_ids) == 2:
    comparison = rag.call('compare_evaluation_runs', ids=','.join(map(str, run_ids)))['data']
    print('\nComparison (best value marked *):')
    print(f'  {"":<22} ' + '   '.join(f'run {item["id"]:<4}' for item in comparison['runs']))
    for key in comparison['metrics']:
        cells = []
        for item in comparison['runs']:
            value = item['values'].get(key)
            star = '*' if item['id'] in comparison['best'].get(key, []) else ' '
            cells.append(f'{"n/a" if value is None else f"{value:.2f}"}{star}')
        print(f'  {key:<22} ' + '   '.join(cells))
