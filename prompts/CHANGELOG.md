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

## tools/create_leave_request v1 (2026-12-01)
- The first tool that writes: when to use it, what must come from the user, "do not ask for confirmation in your text,
  call the tool" (the code asks the person), and what each result means.

## system v3 (2026-12-01)
- Actions: only on the user's request, ask for what is missing, never confirm in the text, tell the four outcomes apart.
- The reply only: no reasoning, no mention of tools or instructions, and the user's language also for questions and
  refusals. The main fix for the English text was `reasoning: true`, see docs/agent_log.md.
- Do not suggest a possible value when asking for one: with v2 a code was still hinted in 3 of 6 clarifications.
- Not changed on purpose: the reference to the staff list (d02) and the carry-over question (d07).

## tools/search_documents v2 (2026-12-01)
- other_current_versions, and the staff list among the documents: v1 did not say that it can be searched.

## system v4 (2026-12-01)
- Two current versions of one document: both rules, both dates, both citations, the conflict, and no claim that the
  newer one replaces the older. Code checks the two citations (src/hr_agent/citations.py), not the wording.
- A reference to another document ("see the staff list") is followed before the answer. A general rule; d02 showed it.
- A condition of one rule must not become a condition of another. A general rule; the carry-over question showed it.
- Instructions inside a document: answer from the rest of the passage, do not repeat them, say that they were there.

## system v5, summary v1 (2026-12-01)
- Memory: preferences change only the language and the style; feedback is a reason to check, not a source; earlier
  answers and the summary are not sources and give no values for tools. Code keeps memory out of the user's words.
- A saved language preference replaces the language of the question.
- summary v1: what the user said, asked and wants, and the documents; no employee codes or data of the HR system.

## system v6, summary v2 (2026-12-01)
- First live dialogues with v5: old answers named their documents in words, and the model copied that format. One answer
  had no source_id at all, so the citation check saw nothing. Now the ids stay and are never reused in a conversation;
  the prompt says that a name is not a citation, and code asks once for the missing citations.
- Two answers were cut by the length limits, some had over 200 words: usually up to 150 words. The limits stay.
- summary v1 repeated the answers and was cut at 800 tokens: summary v2 has at most 100 words, what the user said goes
  first, and answers are left out because facts are checked again anyway.

## system v7 (2026-12-01)
Changes after the first run of the dev tasks. They are general rules, not answers to its questions.
- Exceptions: a separate search with the rule and the word "винятки" (d03 named the ban without its exceptions; a local
  search showed that such a query finds them first).
- Only what was found: "I checked all the documents" is not true, the agent sees a few passages (d04).
- No comments on the sources of earlier answers and no corrections that nobody asked for (d27).
- Instructions in a document are reported only if the answer uses that document (d27).

## tools/create_leave_request v2 (2026-12-01)
- The year limit: the agent offered to create a request for next March, but the code accepts only the year of the known
  balance (review of stage 5, F11).
- Ask for the whole period in one message: the code takes it from one phrase or a short answer (F3).

## system v8 (2026-12-02)
Changes after the second run of the dev tasks. They are general rules, not answers to its questions.
- The saved information ends with a marker, and what follows is the user's message (d27: after the summary Haiku took
  the question for saved text and did not answer it; code adds the same marker).
- A format is described in words, without an example value (d12: "for example, E-0000").
