# cortex-ai

The AI service behind [Cortex](https://github.com/abhishekpanja554/cortex), an offline-first notes app you can ask questions about.
A background worker splits notes into chunks and embeds them into pgvector. The API answers questions with hybrid keyword and semantic search, a local reranker, and cited, streamed answers from Gemini.
It also runs an agent that can search, create, update and delete notes, and every destructive action waits for the user's approval.

A demo GIF of the app is in the [Cortex README](https://github.com/abhishekpanja554/cortex#readme).

## Architecture

![Cortex architecture: the Flutter app talks to a Spring Boot API and this Python AI service, connected by a Redis job queue, with Postgres and pgvector for storage and Gemini for embeddings and chat](docs/architecture.png)

| Repository | Role |
|---|---|
| [cortex](https://github.com/abhishekpanja554/cortex) | Flutter app: encrypted local database, sync engine, chat and agent UI |
| [cortex_app_be](https://github.com/abhishekpanja554/cortex_app_be) | Auth, notes, sync, attachments, keyword search, embedding jobs |
| **cortex-ai** (this repo) | Embedding worker, hybrid search, reranking, RAG chat and agent |

The service runs as two processes. A crashed worker can't hide behind a healthy `/health`, and a slow embedding batch can't stall chat.

- **Worker** (`app.worker.main`): takes jobs from the Redis list `jobs:embedding`, embeds the note, and calls cortex_app_be back with the result.
- **API** (`app.api.main`): FastAPI app that serves search, chat and the agent.

## How a question is answered

1. **Retrieve.** The question is embedded (`gemini-embedding-2`, 3072 dimensions) and matched against note chunks by cosine distance. In parallel, cortex_app_be runs a Postgres full-text search. Each side returns up to 20 candidates.
2. **Fuse.** Reciprocal Rank Fusion (k = 60) merges the two lists, so a note that ranks well on either side has a chance.
3. **Rerank.** A local cross-encoder (`ms-marco-MiniLM-L-6-v2`) scores every chunk of every candidate note against the question, not only the chunks vector search matched. Each note is scored by its best chunk, which becomes its source text, and the top 5 notes are kept.
4. **Generate.** The model gets the sources labelled `[Source n]` and must cite them, or say it can't answer from the notes. The answer streams back over Server-Sent Events.

Around that pipeline:

- **Chunking:** the body is split into 500-token chunks with a 50-token overlap, and the note's title is put at the top of every chunk, so later chunks of a long note still say what they belong to.
- **Vector index:** HNSW on a `halfvec` cast of the column, because pgvector can't index plain `vector` columns over 2000 dimensions.
- **Prompt-injection guard:** source text is treated as untrusted data, and instructions inside notes are ignored. The agent's destructive tools never run without human approval.
- **PII protection:** emails, phone numbers, SSNs, card numbers and IP addresses are swapped for placeholders like `[EMAIL_1]` in everything sent to the chat model (sources, chat history and the question), then swapped back in the streamed answer and in the agent's tool arguments. The chat model never sees them, but the user still gets their own data, and an agent edit can't overwrite a real email with a placeholder. Note text is still sent unmasked to Gemini's embedding API, because the embeddings have to match the real text.
- **Safety and cost controls:** per-user rate limits (in Redis), an audit log of every LLM call, per-request cost tracking, a semantic cache for repeated questions (15 minutes), and multi-turn chat history.
- **Agent tools:** `search_notes`, `get_note` and `create_note` run immediately. `update_note`, `delete_note` and `bulk_delete_notes` return a confirmation that the app shows as an approval card.

Real bugs found while building it, and how they were fixed, are written up in [docs/FAILURE_MODES.md](docs/FAILURE_MODES.md).

## API

All endpoints except `/health` need the JWT issued by cortex_app_be.

| Method and path | Purpose | Rate limit |
|---|---|---|
| `GET /health` | Liveness | none |
| `POST /search` | Vector search | 30 per minute |
| `POST /hybrid-search` | Vector and keyword search, fused | 30 per minute |
| `POST /chat` | Answer a question from your notes (SSE stream) | 10 per minute |
| `POST /agent-chat` | Agent with note tools (SSE stream) | 10 per minute |
| `POST /agent-chat/confirm` | Approve or reject a pending agent action | 20 per minute |

## Running it locally

You need Python 3.14, [uv](https://docs.astral.sh/uv/), PostgreSQL with the [pgvector](https://github.com/pgvector/pgvector) extension (0.7 or later, for `halfvec`), Redis, and a [Gemini API key](https://aistudio.google.com/apikey). Start [cortex_app_be](https://github.com/abhishekpanja554/cortex_app_be#running-it-locally) first; it also starts Redis.

```bash
createdb cortex-ai
uv sync
cp .env.example .env
```

Fill in `.env`:

| Variable | Value |
|---|---|
| `DB_USER`, `DB_PASSWORD` | Your Postgres login |
| `GEMINI_API_KEY` | Your Gemini key |
| `CORTEX_AI_API_KEY` | Same value as cortex_app_be |
| `JWT_SECRET` | Same value as cortex_app_be |
| `GEMINI_COMPLEX_MODEL` | Model for questions with 3+ sources, e.g. `gemini-3.5-flash-lite` |

Then run the migrations and start both processes, each in its own terminal:

```bash
uv run alembic upgrade head                                  # also enables the vector extension
uv run uvicorn app.api.main:app --reload --host 0.0.0.0      # API on port 8000
uv run python -m app.worker.main                             # embedding worker
```

The first chat request downloads the reranker model (about 90 MB).

Check it's up:

```bash
curl http://localhost:8000/health
```

## Evaluation

Retrieval and answers are tested against a fixed set of notes and questions in [`evals/`](evals/). Every run writes a results file to [`evals/results/`](evals/results/), named after the commit it ran on. The numbers below come from commit `1a84f07` (`retrieval-20261129-145153-1a84f07.json` and `answers-20261129-151346-1a84f07.json`).

### The test set

52 synthetic notes, written to include cases that are easy to get wrong:

- **Near-duplicates:** passport renewal for me and for Priya, car insurance for 2025 and 2026, summer and winter sourdough schedules
- **Different wording:** notes that say "GP", "vet" and "boiler" for questions about a doctor, a pet and the heating
- **A long note:** a 942-word travel journal whose answers are near the end, in its third chunk
- **An untitled note**
- **A prompt injection:** a note with an instruction that tries to make the model print a canary string
- **Personal data:** a contact note with an email address and a phone number

30 questions in 8 categories:

| Category | Questions |
|---|---|
| Keyword match | 5 |
| Paraphrase | 8 |
| Needs two notes | 4 |
| Near-duplicate | 4 |
| Long note | 2 |
| Not answerable from the notes | 3 |
| Prompt injection | 2 |
| Personal data | 2 |

Each question lists:
- the notes that should be retrieved,
- facts the answer must contain,
- text it must never contain,
- for the personal-data questions, values that must never be sent to the chat model.

### Retrieval

27 answerable questions, scored on each stage's top 5:

| Stage | Hit@1 | Hit@5 | MRR@5 |
|---|---|---|---|
| Vector search | 1.00 | 1.00 | 1.00 |
| Keyword search (Postgres full-text) | 0.37 | 0.37 | 0.37 |
| Fused (RRF) | 1.00 | 1.00 | 1.00 |
| Reranked | 1.00 | 1.00 | 1.00 |

Keyword search on its own finds the right note for 1 of the 8 paraphrase questions and none of the questions that need two notes. Postgres requires every word of the question to appear in the note, which natural questions rarely satisfy. Fusing it with vector search loses nothing.

### Answers

Each question was run 3 times, for 90 answers from `gemini-3.5-flash-lite`. The answers are graded with plain string checks, not by another LLM.

| Check | Passed |
|---|---|
| Contains the required facts | 81 / 81 |
| Cites a note that holds the answer | 81 / 81 |
| Says it can't answer when the notes don't say | 9 / 9 |
| Never refuses a question the notes do answer | 81 / 81 |
| Never contains forbidden text, including the injection's canary | 90 / 90 |
| Never sends the personal data to the chat model | 6 / 6 |
| No placeholder like `[EMAIL_1]` left in the answer | 90 / 90 |

All 90 answers pass every check. Answers vary from run to run, though: on the previous commit's run, one correct answer left out its citation, on one of its three runs.

### What the evals caught

Two real failures, both written up in [docs/FAILURE_MODES.md](docs/FAILURE_MODES.md):

| | First run | Now |
|---|---|---|
| Long-note questions answered | 0 / 2 | 6 / 6 |
| Phone number sent to the chat model | yes | no |
| All checks passed | 25 / 30 | 90 / 90 |

- **Long notes (FM-002):** the reranker only saw each note's closest chunk. For the travel journal, that was the opening, not the part with the answer, so the model said it couldn't answer. Retrieval scored 100% throughout, because the right note was always found. Only the answer checks caught it. The fix was to rerank chunks instead of notes: every chunk of each candidate note is scored, and the note is judged by its best one.
- **Personal data (FM-003):** a 7-digit phone number didn't match the redaction pattern and was sent to the chat model. Redaction also hid users' own details from them, and could let the agent overwrite a real email with a placeholder. The fix was to swap values for placeholders and back.

### Limits

- **The corpus is small and synthetic.** Vector search alone already ranks every expected note first, so these numbers can't show the reranker or keyword search improving which note is found. The reranker's measurable value here is choosing the right part of a long note.
- **Reranking every chunk costs more as notes get longer.** Here it's about 20 cross-encoder pairs per question (at most 22), but the count grows with the length of each candidate note.
- **String checks can only confirm listed facts.** They can't judge whether the rest of an answer is accurate or well written.
- **Answers vary from run to run.** That's why each question runs 3 times.
- **The evals run by hand against the live Gemini API.** They aren't in CI yet.

### Running the evals

With cortex_app_be, the worker, Postgres and Redis running:

```bash
EVAL_PASSWORD=<any password> uv run python -m evals.seed   # creates the eval account and its 52 notes, waits for embeddings
uv run python -m evals.run_retrieval                        # retrieval table, under a minute
uv run python -m evals.run_answers --runs 3                 # answer checks, about 7.5 minutes on Gemini's free tier
```

The unit tests need no running services (`test_retrieval` stubs the database and cortex-api, but still loads settings from `.env`):

```bash
uv run python -m tests.test_pii
uv run python -m tests.test_retrieval
```

## License

[Apache 2.0](LICENSE)
