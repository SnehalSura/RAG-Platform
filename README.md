# RAG Platform

Django 4.2 + DRF API secured by Keycloak SSO (Bearer JWT, RS256 verified via realm JWKS).

## Setup
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python manage.py migrate
python manage.py runserver
```

## Keycloak
1. Create realm (`rag-platform`) and client `rag-platform-api`.
2. Frontend gets tokens via OIDC auth-code + PKCE, sends `Authorization: Bearer <token>`.
3. Add audience mapper so `aud` contains `rag-platform-api`, or set `KEYCLOAK_AUDIENCE=` empty.

## Endpoints
- `GET /api/v1/health/` public
- `GET /api/v1/auth/me/` any platform role (Bearer JWT or UI session)
- `/api/docs/` Swagger UI

Role guards: `accounts.permissions.IsAdmin`, `IsAdminOrDeveloper`, `IsPlatformUser`.

## Roles and SSO
Keycloak realm `rag-platform` is imported from `docker/keycloak/rag-platform-realm.json` on first start.
Realm roles: `admin`, `developer`, `end_user` (highest wins; synced into `accounts.UserProfile` on login / API call).
Clients: `rag-platform-api` (bearer-only), `rag-platform-web` (confidential, auth-code; dev secret in `.env.example`).
Dev users (password = `<name-prefix>123`): `admin1/admin123`, `dev1/dev123`, `user1/user123`, `norole1/norole123`.
Browser UI: http://localhost:8001/ (server-side OIDC). To re-import after editing the realm file, delete the realm in the Keycloak console and restart `keycloak`.

## Tests
`docker compose exec web python manage.py test` (run in the container: a host Postgres on :5432 may shadow Docker's).

## Docker (local infra)
```
copy .env.example .env
docker compose up -d --build
```
| Service | URL |
|---|---|
| Django API | http://localhost:8001 (`WEB_PORT`) |
| Keycloak | http://localhost:8080 (admin/admin) |
| MinIO console | http://localhost:9001 (minioadmin/minioadmin) |
| Milvus | localhost:19530 |
| PostgreSQL | localhost:5432 |

Named volumes (survive `down`, rebuilds): `postgres_data`, `minio_data`, `etcd_data`, `milvus_data`.
Source bind-mounted `.:/app`. `docker compose down -v` wipes data.

## MCP access

The platform is exposed to MCP clients/agents at `POST /mcp/` (Streamable HTTP transport, stateless JSON-RPC 2.0).
Authenticate like any API client: `Authorization: Bearer <Keycloak access token>`.

Every tool is a thin wrapper that calls the corresponding REST API in-process as the authenticated user, so API
permissions apply unchanged (end users only reach their authorised Instances; ingestion and model tools need Admin /
Developer). Tools: `list_instances`, `get_instance`, `list_documents`, `upload_document` (base64), `get_document`,
`get_document_chunks`, `reprocess_document`, `delete_document`, `list_jobs`, `get_job`, `retrieve`, `ask`,
`list_chat_sessions`, `get_chat_session`, `list_models`, `invoke_model`, `get_catalog`, instance management
(`get_approach`, `validate_file_type_config`, `create_instance`, `update_instance`, `delete_instance`,
`test_database_connection`, `list_users`, `list_instance_access`, `grant_instance_access`, `revoke_instance_access`)
and the evaluation tools. `GET /mcp/` lists them.

Client configuration example: URL `http://localhost:8001/mcp/`, header `Authorization: Bearer <token>`.

## Evaluation

Admins and Developers measure an Instance under **Evaluation** in the sidebar (`/evaluation/`, REST under
`/api/v1/evaluation/`, MCP tools `*_evaluation_*`):

1. **Dataset**: test questions, optionally with a reference answer, expected documents (file names) and an
   *unanswerable* flag (the documents do not contain the answer). Add them in the UI or import CSV / JSON.
2. **Run**: every question goes through the Instance's real pipeline (retrieval, reranking, answer; the Trino DB agent
   too), in a Celery task. The Instance configuration is snapshotted with the run.
3. **Metrics**: answer and context quality come from [Ragas](https://docs.ragas.io) (faithfulness, answer relevancy,
   context precision / recall, answer similarity, factual correctness), judged by a language model you choose.
   Retrieval metrics (hit rate, MRR, document recall) and answer / refuse accuracy are computed locally.
4. **Compare** runs side by side after changing an Instance's approach, chunking, retrieval or models.

Ragas needs the LangChain 0.3 line, so those packages are pinned in `requirements.txt`. Ragas usage tracking is turned off.

## API documentation (Swagger UI)

Interactive documentation of every REST endpoint (65 operations, grouped by area) is served by the platform itself:

* `/api/docs/` Swagger UI: browse, filter and **Try it out**. Signed in to the platform in the same browser? Requests run as
  you. To test with a Bearer token, use **Use my login token** (top bar) or **Authorize** and paste a token.
* `/api/redoc/` ReDoc: a read-only reference.
* `/api/schema/` the OpenAPI 3 schema (add `?format=json` for JSON), for client generators and Postman.

The descriptions live in `core/api_docs.py` (one place for tags, request / response shapes and notes). A test fails when an
endpoint is added without documentation or the schema stops validating. Swagger UI's assets are served by the app
(`drf-spectacular-sidecar`), so the page works without internet access.
