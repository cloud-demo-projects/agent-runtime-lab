# demo-agentic-ai

- Azure Python FunctionApp -> API
- LangChain -> Agent
- LLM -> Ollama
- Search Engine -> Duckduckgo

## HTTP API Contract

The Azure Functions host uses the default `/api` route prefix.

### `POST /api/generate_meal_plan`

Request JSON:

```json
{
  "goal": "steady energy",
  "purpose": "lunch"
}
```

Successful agent result:

```json
{
  "goal": "steady energy",
  "purpose": "lunch",
  "meal_plan": "...",
  "model": "ChatOllama"
}
```

Both request fields are required non-empty strings. Invalid JSON, non-object
JSON, and invalid or missing fields return HTTP 400 with a JSON error. If agent
execution fails after the model is selected, the current helper returns `goal`,
`purpose`, `error`, and `model`; the route currently responds with HTTP 200 for
that result. Requests larger than `MAX_JSON_BYTES` return HTTP 413. The default
JSON limit is 16 KiB.

### `POST /api/analyze_photo`

Send a `multipart/form-data` request with an image in the `file` field. A
successful response is `{"analysis": "..."}`. Missing files return HTTP 400,
unsupported media types return HTTP 415, and images larger than
`MAX_IMAGE_BYTES` return HTTP 413. The default image limit is 4 MiB. A provider
failure returns HTTP 500 with `error` and `details` fields.

Both routes accept `OPTIONS` requests and include CORS headers. `ALLOWED_ORIGINS`
configures the allowed origin (default `*`). The current API has no `run_id`;
introducing one or changing error response shapes should be treated as an
explicitly compatible API change.

Relevant environment settings:

- `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT`
- `OPENAI_API_KEY`, `OPENAI_MODEL`
- `OLLAMA_MODEL`
- `ENABLE_WEB_SEARCH`
- `ALLOWED_ORIGINS`, `MAX_JSON_BYTES`, `MAX_IMAGE_BYTES`

Run the backend contract tests from the `src` directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```


## Local Installation Steps
1️⃣ Install or Update Ollama (on your local dev machine)
For Linux/Mac:
curl -fsSL https://ollama.com/install.sh | sh

For Windows:
Download from https://ollama.com/download
Run installer and restart your terminal.
Confirm it’s working:
ollama --version
should show >= 0.1.46

2️⃣ Pull a Supported Model
For example:
ollama pull llama3
or smaller model:
ollama pull phi3

✅ Tip:
llama3 gives best quality for reasoning;
phi3 is smallest (good for local tests).

3️⃣ Start Ollama Server (auto-starts in background)
ollama server
ollama runs at http://localhost:11434 by default.

4️⃣ Python Package Setup
Make sure you have these versions (compatible with LangChain 0.2.x):
pip install "langchain-community==0.2.12" "langchain==0.2.14"

You do not need any separate ollama Python package — LangChain directly integrates through the local API.

5️⃣ Example Test Script
from langchain_community.chat_models import ChatOllama

llm = ChatOllama(model="llama3", temperature=0.4)

response = llm.invoke("Explain how flaxseeds help reduce inflammation.")
print(response)

✅ Expected: A natural-language answer directly from your local model

## React Frontend
- npx create-react-app health-frontend
<img width="342" height="412" alt="image" src="https://github.com/user-attachments/assets/0b83177c-7f4a-4c30-bfc8-90c3639f22b8" />
