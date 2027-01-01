# World graph verification

Local Windows checks used the RelationalGraph worktree based on d7f2bd3b and the rdfsharp-ts worktree based on 63e906a, both with local changes. These base revisions alone do not reproduce the builds. The engine bundled into the service and browser is 1.0.0-object-2. See the [editor guide](ui/README.md#shared-world-and-scene-editor) and the companion rdfsharp-ts service/README.md.

## Evidence

| Check | Result | Scope |
| --- | --- | --- |
| Python | 64 passed, 11 warnings | Studio, instances, world model, EAI world graph and predicate monitors. A focused repeat with the final engine passed 30 tests. |
| UI logic | 22 passed | Includes isolation of temporary types between linked drafts. |
| Chrome | Passed | Local assets and intercepted API. OWL/XML import, profile and formula editing, malformed YAML and undo, draft refresh, two samples, preview, include, promote and cancel. |
| rdfsharp-ts | 19 passed, 3 skipped | Decision, EntailmentRules, OWLReasoner and RDFEntailment. The structural transitive query ran. D-entailment, full RDFS and RDF property inference remain skipped. |
| Service | Passed locally | Two concurrent Python clients reused a process without sharing scene facts. Endpoint failure raised a transport error. Retrying against the available endpoint succeeded. |
| Packaging | Passed locally | Wheel and npm archive served from temporary test registries, from a directory outside the checkout with an existing Python environment. Both returned initialization data and the preview asset. No publication. |
| Resume | Passed locally | A packaged CPU cabinet run paused after epoch one and resumed with intentionally different draft YAML and examples. The world digest matched and the saved manifests were byte-identical. |
| Restart | Passed locally | An isolated packaged backend restarted during CPU training. The same worker PID completed all six epochs. The live Studio servers were left running. |

The cabinet test fixes its expected action order independently of model output. Additional cases distinguish denial, missing evidence and contradictions, and check agent overrides, ontology axiom removal, typed DomiKnowS roles and the immediate parent of a new type. The original maximum-one rule and the new decision procedure both have qualified-filler regressions.

The 64-test suite ran before the final object-key and chain extensions. These were checked with the focused Python repeat, TypeScript suites, packaged job and browser tests. During a separate eight-case run the Windows fault handler printed an access-violation diagnostic while importing pyarrow. That run completed, and the 30-case repeat was clean. The full regression warnings concern deprecated APIs. The Vite configuration also has a module format warning.

## Measurements

One local two-object cabinet fixture had 109 axioms and two entailment queries. The first request including local service creation took 1.61 seconds. Ten subsequent requests had median wall time 257 ms including the Python client and an isolated worker per request. The service process peaked at approximately 80 MiB working set. Chrome took 38 ms on the first preview and a median of 28 ms across the next ten, including creating a browser worker and excluding the editor's 180 ms debounce. The test registry launches reached initialization and asset checks in 17.3 seconds for pipx and 13.9 seconds for npx. These are individual Windows observations with a prepared Python environment, without a GPU or a cold dependency install.

## Repeating focused checks

From the RelationalGraph root, with the development environment activated and Chrome and Playwright installed, run

~~~sh
python -m pytest -q domiknows/embodiedAgent/agent_studio/test_world.py domiknows/embodiedAgent/agent_studio/test_studio.py domiknows/embodiedAgent/agent_studio/test_instances.py test_regr/EmbodiedAgentInterface/test/test_world_graph.py test_regr/generation/test_predicate_monitor.py test_regr/generation/test_predicate_monitor_compiled.py
npm --prefix domiknows/embodiedAgent/agent_studio/ui test
npm --prefix domiknows/embodiedAgent/agent_studio/ui run build
python -X utf8 domiknows/embodiedAgent/agent_studio/ui/check_world.py
~~~

In rdfsharp-ts run

~~~sh
npx vitest run --config vitest.config.ts tests/reasoner/Decision.test.ts tests/reasoner/EntailmentRules.test.ts tests/reasoner/OWLReasoner.test.ts tests/query/RDFEntailment.test.ts
~~~

## Outstanding release checks

The reasoner has bounded search. Unsupported constructs and exhausted budgets must remain visible. Full DL structural restrictions, data ranges, general cyclic blocking, complete classification, a proof review and the W3C suite remain open. The browser OWL/XML import does not automatically resolve external files. Scene bindings target Boolean observations, and visual formula editing covers a subset of the source grammar.

Remote HTTPS service deployment, SSH and persistent remote worker integration with this engine, cold provisioning across operating systems, hardware execution, and end-to-end EAI, VLABench and joint training parity were not verified. Native controllers retain independent enforcement. The demonstration ranker checkpoint digest check does not cover external adapters. This test matrix does not certify physical safety.
