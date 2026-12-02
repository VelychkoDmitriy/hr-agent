# Старі й нові хеші комітів

02.12.2026, перед публікацією, автора всіх комітів замінили на адресу GitHub noreply, щоб особиста пошта не потрапила в публічну історію. Вміст файлів не змінився (дерево останнього коміту те саме), але хеші всіх комітів стали іншими.

**Збережені прогони в `evals/results/` не змінювали**, тож у них записано старі хеші. Ця таблиця переводить їх у нові. Наприклад, фінальний прогін зроблено на коміті `7b7f144`, тепер це `455e31a`. У README, REPORT, REFLECTION і `docs/` хеші вже замінено на нові.

| Старий | Новий | Коміт |
|---|---|---|
| `3f9fcb4` | `6abbf46` | Log stage 7: report, reflection, README, clean clone and secret scan |
| `e4c5c68` | `2d6804f` | Shorter README with a criterion-to-evidence table; details move to docs/design.md; Makefile and CI |
| `6586e98` | `15f1c88` | REFLECTION.md: five episodes from the agent log; Dmytro's own section left for him |
| `a915db9` | `0691275` | REPORT.md: final run metrics, three failures, failure table, human review |
| `ca80bee` | `c06dbc6` | Save the final run: 40 tasks x 3 with the holdout, unchanged |
| `7b7f144` | `455e31a` | Docs before the final run: dev runs 2 and 3, the model comparison, Haiku chosen |
| `2b6e025` | `e9b53ae` | check_guards: two safeguards follow the renamed price forecast; 138 of 138 noticed |
| `1ad8ee3` | `f0cc27a` | Save the model comparison: 9 dev tasks x 3 on Haiku and DeepSeek, unchanged |
| `3306a77` | `0f9d37b` | Save the third run of the dev tasks, unchanged |
| `60011bc` | `1a78910` | Checks: broken characters fail any answer; one more phrase for a refusal outside HR |
| `3056545` | `13b3d8b` | Save the runs of 8 dev tasks on Haiku and DeepSeek after the fixes, unchanged |
| `48dcdeb` | `46ca13f` | Fix the findings of the second dev run and of the DeepSeek run |
| `b0225a1` | `d30e63e` | Save the run of 8 dev tasks on DeepSeek, unchanged |
| `43d107f` | `2c762a2` | Save the second run of the dev tasks, unchanged |
| `54693df` | `82ac624` | Update the docs before the second dev run; all 133 safeguards are noticed |
| `6a5d905` | `07cdfd2` | Fix the findings of the first dev run (not yet tried with a model) |
| `23486f1` | `91a29c6` | Save the first run of the dev tasks, unchanged |
| `c958609` | `2f7bbc3` | Add the 40 tasks, their checks, the eval command and the run report |
| `e2c299c` | `b751ce4` | Finish the review fixes: live run, documents, one more memory test |
| `3fafd2b` | `4618d56` | Review F7, F9, F10, F11: styles, missing tests, run info, the year limit |
| `12d6291` | `5e6707d` | Review F4, F5: the deadline of a whole answer, a hung MCP server |
| `ecee68d` | `117405d` | Review F1, F2, F3, F8: values of an action, citations, links |
| `2b8ab50` | `750f286` | Add the verified review of stage 5 by an independent AI judge |
| `4f4f6b3` | `192c80f` | Finish stage 5: evidence, before/after dialogues, the expiry test |
| `ecb6f9e` | `d29f5e2` | Fix the broken test of 8834e31, keep holdout documents out of the search |
| `8834e31` | `ea1874e` | Close the gaps that the first live memory dialogues showed |
| `68e5dca` | `ddffc2c` | Add short-term and long-term memory, feedback commands and the chat |
| `fdcc22f` | `f5199ab` | Finish stage 4: holdout documents, the live run, evidence |
| `18e65e6` | `afc1820` | Search company documents and laws separately, check citations in code |
| `1fe9c82` | `3e1af76` | Finish stage 3: evidence, the live run and an honest error text |
| `2d9bcb0` | `8c182c3` | Add retries, fault injection, MCP restarts and the leave request |
| `7fecb36` | `c966b75` | Turn reasoning on for the agent, keep the limits |
| `429d590` | `1c5fbc9` | Check where every tool argument came from, with one rule for all tools |
| `a68b3bf` | `91cdf6b` | Compare Haiku, DeepSeek and Sonnet on the six smoke questions |
| `db1ecb6` | `efa55a9` | Prepare the smoke questions for other models |
| `ad145e5` | `8f94016` | Document the MCP stage: README, evidence and what the live runs showed |
| `75c274d` | `9333328` | Refuse an employee code the user did not give |
| `7153ace` | `65fe095` | Connect the agent to the HR data server over MCP |
| `59ae37d` | `4e66899` | Keep the first traces of a real model and what they showed |
| `78c5f21` | `d779ba8` | Add the agent loop with limits and the search tool |
| `542519c` | `3c91552` | Add the homework 3 plan by grading criteria |
| `2747199` | `e5f3336` | Add the read-only HR MCP server with access checks |
| `1fd0a24` | `550c968` | Start hr-agent: criteria, agent rules and the filtered block 2 corpus |
