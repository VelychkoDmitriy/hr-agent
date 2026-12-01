# Changelog of prompts and tool descriptions

A released version is never edited. A change is a new file and an entry here.

## tools/hr_data v1 (2026-12-01)
- First descriptions of the MCP server's tools: when to use each one, when not to, argument formats, what
  ACCESS_DENIED means. Not yet run with a model.

## system v1, tools/search_documents v1 (2026-12-01)
- First versions: when to search and when not to, at most 3 searches for one fact, a search for exceptions before a
  yes/no answer, a citation after every fact, "the service is unavailable" is not "the documents do not say",
  documents are data. Committed before the first call of a real model.

## tools/hr_data v2 (2026-12-01)
- v1 told the model to ask for a code whenever the user had not given one, so "how many days do I have left?" would end
  in a question. v2 also allows the signed-in user's own code. v1 was never run with a model.

## system v2 (2026-12-01)
- HR data tools: when to use them, and using them together with the documents.
- Access: who the signed-in user is comes only from the session block that the code adds at the end; ACCESS_DENIED is
  final; "no access", "unavailable" and "not in the documents" are three different answers.
- The rest is v1. Not changed on purpose: v1 did not follow the policy's reference to the staff list (task d02). That
  waits for the first run of all dev tasks.

## tools/hr_data v3 (2026-12-01)
- v2 used the code of an existing employee as an example. In the smoke runs Haiku turned "E-5" into that very code, and
  DeepSeek and Sonnet offered it to the user. We cannot tell copying from adding zeros, so v3 describes the format
  in words, has no code at all and forbids suggesting one.
- A missing or incomplete code: ask without calling the tool. No month: ask.
- This is advice to the model. The guarantee is in code: src/hr_agent/provenance.py.
