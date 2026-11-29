# Failure-mode log

Real failures found in cortex-ai: what broke, why, how it was fixed, and what risk is knowingly left open.

---

## FM-001: Approved agent action locked out after a failed run

**Found:** 2026-10-24, from the Flutter client's approval card.

**Symptom.** The user approves a destructive agent action (delete, update, bulk delete, create). The tool call to cortex-api fails (cortex-api down, timeout, 5xx), and `POST /agent-chat/confirm` returns 500. The card offers a retry, which returns 404 `not_found`. The client shows "This may already have been done", but nothing was done, and the action can never be approved again.

**Cause.** `resolve_pending_action` moved the row from `PENDING` straight to `EXECUTED` and committed that change before the tool ran. If the tool raised an exception, the row still said `EXECUTED`, so every retry failed the `status = 'PENDING'` check. The client couldn't tell "already done" from "not found".

A second path led to the same result: `create_note_tool` caught every `HTTPStatusError`, 5xx included, and returned `{"success": False}` instead of raising. The action was marked done without anything being created.

**Fix.**
- Split the single step into claim → run → finish:
  `PENDING|FAILED → EXECUTING → EXECUTED|FAILED`, and `PENDING|FAILED → REJECTED`.
  `FAILED` can be approved again (or rejected). The claim is a conditional `UPDATE … RETURNING`, so two simultaneous approves can't both run the tool. The claim is committed before the cortex-api call, so no transaction is held open across HTTP.
- Only an exception from the tool marks the row `FAILED`. A soft `{"success": False}` result (such as "note not found") is final and becomes `EXECUTED`.
- `create_note_tool` now re-raises 5xx responses and still returns a soft error for 4xx.
- When the claim or reject matches no row, the endpoint looks up the row (checking the owner, so other users learn nothing) and returns:
  `404` not found or not yours · `409 {"status": "already_executed"}` · `409 {"status": "already_rejected"}` · `409 {"status": "in_progress"}`.

**Known remaining risks (accepted).**
1. **Row stuck in `EXECUTING`.** If the process crashes, or the final DB write fails, after the claim, the row stays `EXECUTING` and can't be approved again. This is deliberate: marking it `FAILED` when the tool may have succeeded would allow a duplicate run. Future fix: a `claimed_at` lease so that `EXECUTING` rows older than N minutes can be claimed again.
2. **Duplicate note after an ambiguous create timeout.** A `ReadTimeout` on `create_note` can mean cortex-api created the note and the response was lost. The row becomes `FAILED`, and a retry creates a second note. Delete and update are safe to retry (a repeat delete returns a soft "not found"). Future fix: an idempotency key (the confirmation id) passed through to cortex-api.

---

## FM-002: The reranker judged long notes by the wrong chunk

**Found:** 2026-11-10, by the retrieval eval (`evals/run_retrieval.py`), on q23: "How much cash should I keep on me in Japan next time?" The answer is only in the last paragraph of the Japan trip journal, which is split into 3 chunks.

**Symptom.** Every stage found the journal in its top 5, but the reranked stage put `emergency-fund` first and the journal second. Reranked Hit@1 was 0.963 (26/27) while vector Hit@1 was 1.000, so reranking made the ranking worse (`evals/results/retrieval-20261111-225846-…json`).

**Cause.** Two problems added up:
1. The worker embedded `f"{title}\n\n{body}"` and then chunked it, so only chunk 0 carried the title. Chunk 2 has the cash fact, but nothing in it says Japan, so chunk 0 was closer to the question.
2. The reranker scored one chunk per note: the closest vector chunk, or chunk 0 for a note found only by keyword. It judged the journal on chunk 0, which doesn't contain the answer, and scored a money note higher.

The same worker line also embedded a missing title or body as the literal text `None`, and an empty title as two leading blank lines.

**Fix.**
- `chunk_note()` chunks the body only and puts the title at the top of every chunk. A note with only a title becomes one chunk. The 500-token window covers the body, so a chunk can run a few tokens over. The stored `chunk_text` is exactly what was embedded.
- `embed_note()` is the only code path that chunks and embeds a note. Both the worker and `scripts/reembed.py` call it, so a backfill can't chunk differently from the worker.
- The reranker scores chunks, not notes. Every fused candidate sends all of its chunks (one batched query), and each note is scored by its best chunk, which becomes the source text. The output is still one source per note. At first only keyword-only notes sent all their chunks and vector hits sent just their vector-matched chunks; a later review caught that a note found by both paths could still be judged without its answer chunk (see risk 2). `tests/test_retrieval.py` stubs both searches and asserts the reranker's input note IDs and chunks, including a note the vector search misses entirely, so the test holds even if embeddings later get better.
- All notes were re-embedded. After both changes, q23 ranks the journal first and reranked Hit@1 is 1.000 (`retrieval-20261111-232313-…json`). The two changes landed together, so the eval can't say how much each one contributed.

**Known remaining risks (accepted).**
1. **No record of which chunking produced a chunk.** The backfill can't tell old chunks from new ones, so it re-embeds everything; when it hit the embedding rate limit partway through, the only way to resume was to name the failed notes by hand. A real system would store a `chunking_version` on each chunk and re-embed only rows older than the current version.
2. ~~**The reranker only sees chunks the vector search returned.**~~ Fixed: every candidate is now hydrated with all of its chunks. The cost is more cross-encoder pairs per query; `run_retrieval` records `scored_chunks` per question and in the aggregates so the cost is visible.

---

## FM-003: Phone numbers reached the chat model, and redaction broke answers and agent edits

**Found:** 2026-11-11, by the answers eval (`evals/run_answers.py`), on q29 and q30, which ask for the plumber's contact details.

**Symptom.** Both answers contained `555-0142`, so the phone number had reached Gemini (`answers-20261111-232629-…json`). The email was redacted, but the answer then gave the user `[REDACTED_EMAIL]` in place of their own plumber's email.

**Cause.**
- The PHONE regex only matched 10-digit numbers in a 3-3-4 format. 7-digit local numbers like `555-0142` and Indian mobile numbers written `98765 43210` passed through.
- Redaction was one-way, so every match cost the user part of their answer. That made it risky to widen the regex.
- The agent used the same one-way redaction on tool results. If the model copied a note's body from `get_note` into `update_note`, the stored arguments contained `[REDACTED_EMAIL]`. The approval card showed that, and approving it would overwrite the real email. The user's query also went to Gemini unmasked.

**Fix.**
- `PiiVault` replaces each match with a numbered placeholder (`[EMAIL_1]`, `[PHONE_1]`). The same value gets the same placeholder everywhere in a request, and `unmask()` restores only placeholders the vault created. `StreamUnmasker` restores placeholders that are split across streamed pieces.
- The PHONE pattern now also matches 7-digit local and Indian mobile numbers. The more specific patterns run before it, so it can't take part of a card number or an IP address. `tests/test_pii.py` checks codes, dates and amounts from the corpus that must not match, and checks that the only values masked across the corpus are the plumber's email and phone and the router's IP.
- `answer_query` runs the history, the sources and the question through one vault per request. The user, the stored history and the semantic cache get the restored answer.
- The agent uses one vault per turn. It masks the query and tool results, and restores real values in tool arguments before they are stored, shown on the approval card, or run, and in the final answer.
- The eval now checks what was sent. `RecordingChatClient` records every prompt, and `pii_not_sent` fails if any `must_not_send` value appears in it. `no_placeholder_left` fails if a placeholder, or a rewritten form like `[Email 1]`, ends up in the answer.
- Text that already looks like a vault placeholder (a template note containing `[PHONE_1]`) is masked as a value of its own. Without that, the vault could also number a real phone `[PHONE_1]`, and `unmask()` would turn the literal into the real number. Through `update_note`, that would rewrite the note permanently on approval. Found in review; `tests/test_pii.py` checks `unmask(mask(x)) == x` over the corpus and adversarial strings, the `get_note` → `update_note` round trip, and that concurrent vaults don't share placeholders.
- `run_answers` records each question's vault (instances, count, placeholder mapping) next to the captured prompts, which shows that one mapping lives for exactly one request.
- After the fix, `pii_not_sent` passed 2/2, the prompts contain `[EMAIL_1]` and `[PHONE_1]`, and both answers give the real email and phone (`answers-20261111-235820-…json`, `answers-20261112-000325-…json`).

**Known remaining risks (accepted).**
1. **Embeddings still see PII.** The worker embeds note text, and `answer_query` embeds the raw question, both through Gemini's embedding API. The accurate claim is "PII never reaches the chat model", not "never reaches Gemini".
2. **Detection is regex-based.** Names, addresses and phone formats not covered by the patterns get through. A false match (for example, a number taken for a phone) hides a value the model might need to reason about.
3. **A placeholder the model rewrites isn't restored.** The prompt tells the model to copy placeholders exactly, and the eval catches a rewritten one, but production doesn't detect it.
4. **The agent change isn't covered by the eval.** The vault round trip behind an edit is unit-tested, but there's no agent eval, so whether the model copies placeholders into `update_note` exactly is untested.
