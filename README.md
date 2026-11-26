# KB RAG service

`POST /query` over the 50 passages in `kb.json`. Sentence-level lexical retrieval,
verbatim extractive answers, no LLM and no model download.

## Option A: your computer + Cloudflare Quick Tunnel (free, no account)

Install Python 3.10+ and cloudflared
(https://developers.cloudflare.com/tunnel/downloads/ ; macOS: `brew install cloudflared`).

Terminal 1, inside this folder:

    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    uvicorn app:app --host 127.0.0.1 --port 7860

Terminal 2:

    cloudflared tunnel --url http://localhost:7860

Copy the printed https://....trycloudflare.com URL. Keep both terminals open and
the computer awake while the exam runs.

## Check before submitting (replace URL)

    curl -i -X POST URL/query -H 'Content-Type: application/json' \
      -d '{"question":"Which port does PostgreSQL listen on?","top_k":3}'

Expect HTTP 200, `access-control-allow-origin: *`, sources `[20]`, and port 27017
(that is what your knowledge base says).

Paste the base URL (no `/query`) into "Public Base URL".

Stack declaration:

    { "embedding": "none (IDF-weighted lexical retrieval)", "vector_db": "in-memory", "llm": "none" }

## Option B: Render (hosted)

Push this folder to a GitHub repo, create a Render Web Service from it with the
Docker runtime and the Free instance. Free services sleep after 15 idle minutes
and take about a minute to wake, so open the base URL in a browser and wait for
`{"status":"ok"}` right before running the gauntlet.

## Hugging Face Spaces

The Dockerfile works there (port 7860; add `app_port: 7860` and `sdk: docker` to
the Space README header), but recent user reports say free accounts now need PRO
to host Docker Spaces.

## Tests

    python3 test_app.py                          # 76 question checks
    pip install httpx && python3 loadtest.py     # with the server running
