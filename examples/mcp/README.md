# Using the RAG Platform through MCP

MCP lets an external program (a script, an AI agent, an MCP-capable app) use the platform's features as "tools".
The endpoint is `http://localhost:8001/mcp/`. Every tool calls the platform's own REST API as the user the token belongs
to, so roles still apply: an End User can only list and ask their authorised Instances; ingestion, models and evaluation
need an Admin or Developer.

## 1. Get an access token

Every request needs `Authorization: Bearer <Keycloak access token>`. Easiest way for scripts (local development):

```bash
export RAG_USERNAME=admin1
export RAG_PASSWORD=<password>
export KC_CLIENT_ID=rag-platform-web          # a Keycloak client with "Direct access grants" enabled
export KC_CLIENT_SECRET=<that client's secret> # Keycloak admin console > Clients > the client > Credentials
```

**Simplest: a `.env` file.** Copy `.env.example` to `.env` in this folder and fill it in; the scripts read it
automatically (it holds a password, so do not share it). Otherwise set the variables in your shell:

**Windows PowerShell** (`export` does not exist there):

```powershell
$env:RAG_USERNAME = "admin1"
$env:RAG_PASSWORD = "<password>"
$env:KC_CLIENT_ID = "rag-platform-web"
$env:KC_CLIENT_SECRET = "<client secret>"
```

These last only for that PowerShell window. If you set nothing, the scripts ask for the username, password and client
secret when you run them. The scripts request the token themselves with these values. To use a token you already have, set `RAG_TOKEN` instead. Tokens expire after a few minutes: request a new one.

For production use create a dedicated Keycloak client for your agent instead of reusing the web client.

## 2. Check the connection

```bash
cd examples/mcp
pip install requests
python mcp_client.py
```

You should see `Connected to rag-platform 1.0.0` and the list of tools. (The same check is the **Test connection** button
on the **MCP access** page in the platform.) `401` or `403` means a missing, expired or non-platform user's token.

## 3. Examples (each uses tools of the platform)

| Script | What it does | Tools used | Who |
|---|---|---|---|
| `example_query.py` | Lists your Instances, shows the top passages for a question, asks it, then asks a follow-up in the same conversation | `list_instances`, `retrieve`, `ask` | everyone |
| `example_create_instance.py` | Creates an Instance from scratch (picks models, checks the configuration, saves it), loads a document, asks a question, optionally shares it with a user | `list_models`, `get_approach`, `validate_file_type_config`, `create_instance`, `upload_document`, `ask`, `grant_instance_access`, `delete_instance` | Admin, Developer |
| `example_ingest.py` | Uploads a file into an Instance, waits for parsing / chunking / embedding, shows the chunks | `upload_document`, `list_jobs`, `get_document`, `get_document_chunks` | Admin, Developer |
| `example_evaluation.py` | Creates a dataset of questions, runs it on one or two Instances, prints the scores and compares the runs | `list_evaluation_metrics`, `create_evaluation_dataset`, `start_evaluation`, `get_evaluation_run`, `compare_evaluation_runs` | Admin, Developer |
| `example_sdk.py` | The same calls with the official MCP Python SDK, as an agent framework would make them | any | everyone |

```bash
python example_query.py "pdf-mineru" "What is the part number of the HPE 25Gb SFP28 1m cable?"
python example_create_instance.py ./policy.txt "How long is the return window?"   # creates, uses, then deletes an Instance
python example_ingest.py 18 ./policy.txt            # 18 = the Instance id (shown by list_instances)
python example_evaluation.py 14                      # one Instance
python example_evaluation.py 14 9                    # two Instances, with a comparison
```

Edit `SAMPLES` in `example_evaluation.py` so the questions match the documents in your Instance.

## 4. Calling a tool yourself

```python
from mcp_client import RagMcp

rag = RagMcp()
reply = rag.call('ask', instance=14, question='How long is the warranty?')
print(reply['data']['message']['content'])
```

`rag.call(tool_name, **arguments)` returns `{'status': <HTTP status of the underlying API call>, 'data': ...}` and raises
`McpError` for 4xx / 5xx. The tools and their inputs are listed by `python mcp_client.py`, and with descriptions on the
**MCP access** page.

What goes over the wire (one tool call):

```
POST /mcp/      Authorization: Bearer <token>
{"jsonrpc": "2.0", "id": 3, "method": "tools/call",
 "params": {"name": "retrieve", "arguments": {"instance": 14, "query": "warranty", "limit": 3}}}
```

## 5. Using it from an MCP-capable app or agent

* Apps with remote (HTTP) MCP support: add the server from `mcp_config.json` (URL + the `Authorization` header).
* Desktop apps that only start local programs: use `mcp_config_desktop.json`, which bridges with `mcp-remote` (needs Node.js).
* Agent frameworks: point their MCP client at the URL with the Bearer header, as `example_sdk.py` does.

Then ask the agent things like *"List my RAG instances, then ask pdf-mineru for the 1m cable's part number"* or
*"Create an evaluation dataset with these 5 questions and evaluate the pdf-mineru Instance"*; it picks the tools itself.

Access tokens are short-lived, so a static token in a config file stops working after a while. For a long-running agent,
fetch a fresh token (see `get_token()` in `mcp_client.py`) whenever a call returns 401.

## Files

* `mcp_client.py` - small client library used by the scripts (only needs `requests`)
* `example_*.py` - the examples above
* `mcp_config.json`, `mcp_config_desktop.json` - client configuration
