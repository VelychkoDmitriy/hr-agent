# Instructions for the coding agent

HR agent of the fictional company Polaris Demo LLC: homework 3 of the robot_dreams «AI Engineering» course. It builds on
the block 2 RAG (the separate `hr-rag` repository). Requirements and evidence: `docs/hw3_criteria.md`.

## Language
- Code, comments and commit messages are in English. README, REPORT, REFLECTION and `docs/` are in Ukrainian.
- Sources and data are only Ukrainian or English.

## Data and secrets
- `hr-rag` is under review: read it, never change it.
- Never read or print `.env`. Keys live only there; the repository has `.env.example`.
- All employees are synthetic and have codes (`E-0001`) instead of names. No real personal data, in files or model calls.
- Employee data is available only through the MCP server. Never add it to the search corpus: that would be a way
  around the server's 403.
- Do not add the NATLEX translations: the right to redistribute them has not been checked.

## Safety rules belong in code
- A side effect needs a person's "yes", checked in code. A prompt is not a guard.
- Parameters of an action come from the user's own words, never from a document. Code checks this.
- The caller's identity is set when the MCP server starts. It is never a tool argument.
- Retry only read-only calls. Check every tool result against its schema.
- Limits are checked before the next model call and count its expected cost.

## Evals
- Write the checks before the first run. Keep the result of the first run and never overwrite a run.
- Tune only on the `dev` tasks. Run `holdout` once, on the final version.
- A task whose precondition was not met (the injected document was not retrieved, the 403 did not happen) is `invalid`,
  not passed.
- The holdout documents are in the index only with `HR_HOLDOUT_DOCS=1`: set it only for the final run.
- Final numbers come from 3 runs on a clean commit. Read the answers as well as the scores.
- Never fill in a human review or label on the user's behalf. Every number in a report comes from a saved run.
- A released prompt version is never edited: add a new version and a changelog entry.

## Work process
- Small commits; tests run before each one. State in the commit message what was checked.
- Never chain a commit after a pipe (`pytest | grep ... && git commit`): the pipe hides the exit code of the tests.
  Run the tests, read the result, then commit in a separate command.
- Note real mistakes and rewrites in `docs/agent_log.md` when they happen: REFLECTION.md is written from that log.
- Creating a GitHub repository, pushing and publishing need the user's explicit yes.
- Estimate the cost before a paid run of the full task set.
