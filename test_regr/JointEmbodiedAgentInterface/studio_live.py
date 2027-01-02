"""Stateful checkpoint inference for a single isolated Studio worker."""
import json
import math
import re
from pathlib import Path
import time
from copy import copy
from uuid import uuid4

import torch

from domiknows.embodiedAgent.agent_studio.live_temporal import LiveTemporal, sensor_facts
from domiknows.embodiedAgent.temporal import TemporalState
from domiknows.embodiedAgent.agent_studio.live_guard import LiveGuard, check
from domiknows.guard import MET
from domiknows.generation.applications.hmm_dfa_buchi_decoder import ActionPath, HMMDFABuchiDecoder


class LiveSession:
    """Search never calls the simulator. Only a selected admissible edge can execute."""

    def __init__(self, spec, simulator, vocab, bind, logits, *, constraints=True, replanning=True,
                 liveness=True):
        self.constraints = constraints
        self.replanning = replanning
        self.liveness = liveness
        self.sim = simulator
        self.vocab = vocab
        self.logits = logits
        self.context, self.observation = simulator.observe()
        self.policy = bind(self.context)
        self.actions = simulator.actions
        self.horizon = int(spec.get("horizon", 3))
        if not 1 <= self.horizon <= 8 or not 1 <= len(self.actions) <= 24:
            raise ValueError("Choose 1–24 actions and a 1–8 operation lookahead")
        self.labels = {}
        for name, tokens in self.actions.items():
            ids = tuple(vocab.label_for_token(t) for t in tokens)
            if not name.isidentifier() or not ids or vocab.eos_label in ids:
                raise ValueError(f"Invalid operation {name}")
            if any(ids[:len(other)] == other or other[:len(ids)] == ids for other in self.labels.values()):
                raise ValueError("The operation menu must be prefix-free")
            self.labels[name] = ids
        self.events = {name: {"did_" + a: a == name for a in self.actions} for name in self.actions}
        self.hmm = self.belief = None
        self.sensor_likelihoods = {}
        if "hmm" in spec:
            from domiknows.generation import DiscreteHMM
            config = spec["hmm"]
            symbols = config["symbols"]
            if set(symbols) != set(self.actions) or not 1 <= len(config["initial"]) <= 24:
                raise ValueError("Use 1–24 HMM states and one symbol per live action")
            self.hmm = DiscreteHMM(config["transition"], config["emission"], config["initial"],
                                   symbols, dtype=torch.float64, normalize=False)
            for matrix in (self.hmm.initial, self.hmm.transition, self.hmm.emission):
                if not torch.allclose(matrix.sum(-1), torch.ones_like(matrix.sum(-1)), rtol=0, atol=1e-7):
                    raise ValueError("HMM probability rows must sum to one")
            self.belief = self.hmm.initial
            for key, row in config.get("sensor_likelihoods", {}).items():
                if (not key.startswith("obs_") or len(row) != len(self.belief)
                        or any(type(p) not in (int, float) or not 0 < p < 1 for p in row)):
                    raise ValueError("Expected one sensor probability strictly between 0 and 1 per HMM state")
                self.sensor_likelihoods[key] = row
        self.rules = dict(spec["temporal"])
        initial = sensor_facts(self.observation)
        if self.sensor_likelihoods.keys() - initial.keys():
            raise ValueError("Declare each HMM sensor in the initial observation")
        self.condition({}, initial)
        self.journal = [dict(at=0, facts=initial)]
        self.temporal = LiveTemporal(self.rules, self.events, initial)
        self.temporal.observe(initial, 0)
        self.dfa = self.policy.start_state
        self.states, self.monitors = [self.dfa], [self.program.automaton.start_state]
        self.node(self.dfa, self.monitor)
        self.history, self.prefix = [], ()
        self.guard = LiveGuard(spec, self.actions, self.context.get("entities", ()))
        self.duties = ()
        self.monitor_since = 0
        self.rejected = {}
        self.failures = {}
        self.search = {}
        self.last = None
        self.terminal = bool(self.observation['success'] or self.observation.get("ended"))
        self.cache = {}
        self.distributions = {}

    @property
    def monitor(self):
        return self.temporal.monitor

    @property
    def program(self):
        return self.temporal.program

    @property
    def round_complete(self):
        return self.temporal.completed

    def ledger(self):
        return self.guard.report(self.duties, self.program, self.events, self.history,
                                 self.terminal, trace=self.temporal.trace)

    def condition(self, prior, facts):
        """Bayes update for new measurements without advancing the action clock."""
        for key, row in self.sensor_likelihoods.items():
            value = facts.get(key)
            if value is None or value == prior.get(key):
                continue
            likelihood = self.belief.new_tensor(row)
            weighted = self.belief * (likelihood if value else 1 - likelihood)
            self.belief = weighted / weighted.sum()

    def observe(self):
        facts = sensor_facts(self.observation)
        if facts != self.temporal.facts:
            # Only transient failures expire on new evidence. Explicit
            # exclusions and failed Guard witnesses still require a new prefix.
            self.failures.clear()
            self.condition(self.temporal.facts, facts)
            self.journal.append(dict(at=len(self.history), facts=facts))
            self.temporal.observe(facts, len(self.history))
            self.node(self.dfa, self.monitor)
        self.terminal = bool(self.observation.get("success") or self.observation.get("ended"))

    @torch.inference_mode()
    def score(self, prefix, ids):
        key = (prefix, ids)
        if key not in self.cache:
            # Teacher forcing uses shifted labels. No target trajectory is consulted.
            row = torch.tensor([[self.vocab.eos_label, *prefix, *ids[:-1]]])
            # Alternative final object labels have exactly the same causal input.
            causal = (prefix, ids[:-1])
            if causal not in self.distributions:
                values = self.logits(self.context, row)
                if values.ndim == 3:
                    values = values[0]
                logits = values[len(prefix):].double()
                if logits.shape != (len(ids), self.vocab.label_count):
                    raise ValueError("Checkpoint logits do not match the label vocabulary")
                self.distributions[causal] = logits.log_softmax(-1)
            dist = self.distributions[causal]
            selected = dist.gather(1, torch.tensor(ids, device=dist.device)[:, None])
            score = selected.sum().item()
            if math.isnan(score):
                raise ValueError("Nonfinite checkpoint distribution")
            self.cache[key] = score
        return self.cache[key]

    def transition(self, dfa, monitor, name):
        if dfa is None or monitor is None:
            return None, None, "previous violation"
        bad = None
        for token, label in zip(self.actions[name], self.labels[name]):
            dfa = self.policy.step(dfa, label)
            if (dfa is None or dfa in getattr(self.policy, "dead_states", ())
                    or getattr(dfa, "grammar", None) in getattr(getattr(self.policy, "base_dfa", None), "dead_states", ())):
                bad, dfa = token, None
                break
        # EAI allows variable arity. Check deferred operation guards now,
        # without sending EOS or requiring the entire goal to be satisfied.
        semantic = getattr(dfa, "semantic", None)
        if getattr(semantic, "pending", None) is not None:
            closed = self.policy.adapter.finish(semantic)
            if closed is None or not self.policy.program.check_events(closed.events):
                bad, dfa = "operation boundary", None
        monitor = (None if self.temporal.blocked else
                   self.program.step(monitor, {**self.events[name], **self.temporal.facts}))
        return dfa, monitor, bad

    def stop(self, dfa, monitor, visited=None, duties=None, *, forecast=False):
        if self.temporal.blocked or dfa is None or monitor is None or any(
                d.state != MET for d in (self.duties if duties is None else duties)):
            return False
        end = self.policy.step(dfa, self.vocab.eos_label)
        pending = monitor.pending - self.temporal.awaiting if forecast else monitor.pending
        missing = self.temporal.required - (self.temporal.visited if visited is None else visited)
        if forecast:
            missing -= self.temporal.awaiting
        return end is not None and self.policy.is_accepting(end) and not pending and not missing

    def predict(self, belief, name):
        return HMMDFABuchiDecoder.predict_action(self.hmm, belief, name)

    def exclusion(self, name):
        if name in self.rejected:
            return self.rejected[name]
        if self.failures.get(name, 0) >= 2:
            return "Retry limit reached · awaiting new evidence or a different action"
        return ""

    def plan(self):
        self.search = dict(expanded=0, recovered=False, limited=False)
        if self.temporal.blocked or self.terminal:
            return []
        checks = {a: self.guard.checks(a, self.observation, len(self.history)) for a in self.actions}

        def authorize(path, name):
            if self.observation.get("grounding_blocks", {}).get(name):
                return None
            if not path.actions and self.exclusion(name):
                return None
            applicable = checks[name]
            if path.actions and self.actions[path.actions[-1]][0] == "skill:pick":
                # Never reuse the previous grasp reading for a hypothetical pick.
                applicable = [c for c in applicable if c["rule"] != "holding"]
            projected, denied = self.guard.evaluate(
                applicable, path.duties, name, len(self.history) + len(path.actions) + 1)
            return None if denied else projected

        def transition(dfa, monitor, name):
            d, m, _ = self.transition(dfa, monitor, name)
            if self.constraints and (d is None or m is None):
                return None
            return d, m

        def stop(path):
            if not self.constraints:
                return all(d.state == MET for d in path.duties)
            return self.stop(path.dfa, path.monitor, path.visited, path.duties, forecast=True)

        def debt(path):
            if not self.liveness:
                return 0
            count = sum(d.state != MET for d in path.duties)
            if self.constraints:
                missing = self.temporal.required - path.visited
                count += len((missing | path.monitor.pending) - self.temporal.awaiting)
            return count

        plan, self.search = HMMDFABuchiDecoder.decode_actions(
            start=ActionPath(0., (), self.prefix, self.dfa, self.monitor,
                             self.temporal.visited, self.belief, self.duties),
            labels=self.labels, hmm=self.hmm, transition=transition,
            memberships=self.program.memberships, authorize=authorize, stop=stop,
            score=self.score, eos=self.vocab.eos_label, debt=debt, failures=self.failures,
            horizon=self.horizon, recovery_budget=12 if self.constraints and self.replanning else 0)
        return plan

    def node(self, dfa, monitor):
        for states, value in ((self.states, dfa), (self.monitors, monitor)):
            if value is not None and value not in states:
                states.append(value)
        return dict(dfa=self.states.index(dfa) if dfa is not None else None,
                    monitor=self.monitors.index(monitor) if monitor is not None else None,
                    pending=sorted(monitor.pending) if monitor is not None else [],
                    sets=sorted(self.program.memberships(monitor)),
                    owed=sorted(monitor.owed) if monitor is not None else [])

    def frame(self, revision, fixed_plan=None):
        choices = []
        legal = {}
        if not self.terminal:
            for name, ids in self.labels.items():
                d, m, bad = self.transition(self.dfa, self.monitor, name)
                score = self.score(self.prefix, ids)
                mass, predicted = self.predict(self.belief, name)
                reasons = []
                checks = self.guard.checks(name, self.observation, len(self.history))
                projected, denied = self.guard.evaluate(checks, self.duties, name, len(self.history) + 1)
                if denied:
                    reasons.append(denied)
                grounding = self.observation.get("grounding_blocks", {}).get(name)
                if grounding:
                    reasons.append(grounding)
                if exclusion := self.exclusion(name):
                    reasons.append(exclusion)
                violations = []
                if bad is not None:
                    violations.append(f"DFA rejected {bad}")
                if m is None:
                    if self.temporal.blocked:
                        reasons.append(self.temporal.blocked)
                    else:
                        values = {**self.events[name], **self.temporal.facts}
                        failed = self.program.violations(self.monitor, values) if self.monitor else []
                        violations.append("Büchi guard violation" + (" · " + ", ".join(failed) if failed else ""))
                if self.constraints:
                    reasons.extend(violations)
                if not math.isfinite(score):
                    reasons.append("No model support")
                if not mass:
                    reasons.append("No HMM support")
                if not reasons:
                    legal[name] = score + math.log(mass)
                choices.append(dict(name=name, tokens=self.actions[name], probability=math.exp(score),
                                    guard=checks, denied=denied,
                                    duties=[d.rule for d in projected if d.state != MET],
                                    hmm=mass if self.belief is not None else None,
                                    belief=predicted.tolist() if predicted is not None else None,
                                    audit=", ".join(violations), blocked=", ".join(reasons),
                                    target=self.node(d, m), conditional=0))
            if legal:
                norm = torch.logsumexp(torch.tensor(list(legal.values()), dtype=torch.float64), 0).item()
                for c in choices:
                    if not c["blocked"]:
                        c["conditional"] = math.exp(legal[c["name"]] - norm)
        state = self.node(self.dfa, self.monitor)
        if self.belief is not None:
            state["belief"] = self.belief.tolist()
        self.search = dict(expanded=0, recovered=False, limited=False)
        plan = (self.plan() if fixed_plan is None else list(fixed_plan)) if legal else []
        if plan and any(c["name"] == plan[0] and c["denied"] for c in choices):
            plan = []
        return dict(revision=revision, rules=self.rules, state=state, choices=choices,
                    acceptance=self.temporal.acceptance(),
                    planning=dict(self.search, horizon=self.horizon, failures=dict(self.failures),
                                  liveness=self.liveness, replanning=self.replanning,
                                  excluded=sorted(a for a in self.actions if self.exclusion(a))),
                    guard=self.ledger(), sensors=dict(facts=self.temporal.facts, latest=self.temporal.latest,
                        blocked=self.temporal.blocked, samples=len(self.journal)),
                    observation=self.observation, history=list(self.history), last=self.last,
                    plan=plan,
                    terminal=self.terminal, stop=self.stop(self.dfa, self.monitor))

    def edit_rules(self, frame, rules):
        # Replay the confirmed prefix without simulator calls. Retain model
        # caches, grounding blocks and failure exclusions for this observation.
        try:
            keys = set().union(*(row["facts"] for row in self.journal))
            temporal = LiveTemporal(rules, self.events, keys)
            for _ in temporal.replay(self.history, self.journal):
                if temporal.failed:
                    raise ValueError(temporal.blocked)
        except Exception as exc:
            # Native graph constructors can raise operator-specific errors.
            self.last = dict(status="Edit rejected · previous rules still active",
                             error=str(exc)[:500] or type(exc).__name__, draft=rules)
            return
        self.rules, self.temporal = dict(rules), temporal
        self.monitor_since = len(self.history)
        self.monitors = [self.program.automaton.start_state]
        self.node(self.dfa, self.monitor)
        self.last = dict(status="Temporal rules applied · Replanned", previous={
            key: frame[key] for key in ("rules", "choices", "plan", "state", "stop")
        })

    def _identity(self):
        return dict(guard=self.guard.config, sensor_likelihoods=self.sensor_likelihoods,
                    actions={k: list(v) for k, v in self.actions.items()},
                    labels={k: list(v) for k, v in self.labels.items()},
                    entities=list(self.context.get("entities", ())),
                    eos=self.vocab.eos_label, constraints=self.constraints,
                    replanning=self.replanning, horizon=self.horizon,
                    **({} if self.liveness else {"liveness": False}),
                    hmm=None if self.belief is None else dict(
                        symbols=list(self.hmm.symbols), initial=self.hmm.initial.tolist(),
                        transition=self.hmm.transition.tolist(), emission=self.hmm.emission.tolist()))

    def _progress(self):
        return dict(guard=self.ledger(), facts=self.temporal.facts, blocked=self.temporal.blocked,
                    prefix=list(self.prefix), completed_round=self.round_complete,
                    acceptance=self.temporal.acceptance(),
                    pending=sorted(self.monitor.pending), owed=sorted(self.monitor.owed),
                    belief=None if self.belief is None else self.belief.tolist())

    def save_state(self, path, episode_id, revision, *, dispatching=None):
        """Publish one complete checkpoint, or mark an unresolved simulator dispatch."""
        data = dict(version=4, episode=episode_id, revision=revision, dispatching=dispatching,
                    journal=self.journal,
                    monitor_ids=[[sorted(s.pending), sorted(s.owed)] for s in self.monitors],
                    evidence=self.guard.evidence(self.observation, len(self.history)),
                    identity=self._identity(), rules=self.rules, monitor_since=self.monitor_since,
                    history=self.history, rejected=self.rejected, failures=self.failures, progress=self._progress(),
                    terminal=self.terminal)
        path = Path(path)
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
        temp.replace(path)

    def restore_state(self, path, episode_id, revision):
        """Rebuild the product against the same environment without dispatching actions."""
        data = json.loads(Path(path).read_text(encoding="utf8"))
        if (data.get("version") != 4 or data.get("episode") != episode_id
                or data.get("revision") != revision or data.get("identity") != self._identity()):
            raise ValueError("Checkpoint does not match this episode, revision or model")
        if data.get("dispatching") is not None:
            raise ValueError("Unconfirmed simulator dispatch. Reconcile the environment first.")
        history = data["history"]
        if (not isinstance(history, list) or not 0 <= data["monitor_since"] <= len(history)
                or not set(history) <= self.labels.keys() or not set(data["rejected"]) <= self.labels.keys()
                or (self.history and self.history != history)):
            raise ValueError("Invalid or stale confirmed action history")
        candidate = copy(self)
        candidate.rules = data["rules"]
        candidate.journal = data["journal"]
        keys = set().union(*(row["facts"] for row in candidate.journal))
        candidate.temporal = LiveTemporal(candidate.rules, self.events, keys)
        candidate.monitor_since = data["monitor_since"]
        candidate.dfa = self.policy.start_state
        candidate.states, candidate.monitors = [candidate.dfa], [candidate.monitor]
        candidate.prefix = ()
        candidate.duties = ()
        if self.belief is not None:
            candidate.belief = self.hmm.initial
        # Rebuild display IDs in the same order as the menus shown at each step.
        for i in candidate.temporal.replay(history, candidate.journal, condition=candidate.condition):
            if i == candidate.monitor_since:
                candidate.monitors = [candidate.program.automaton.start_state]
                candidate.node(candidate.dfa, candidate.monitor)
            if i == len(history):
                continue
            name = history[i]
            for label in self.labels:
                dfa, monitor, _ = candidate.transition(candidate.dfa, candidate.monitor, label)
                candidate.node(dfa, monitor)
            candidate.dfa, target, _ = candidate.transition(candidate.dfa, candidate.monitor, name)
            mass, candidate.belief = candidate.predict(candidate.belief, name)
            if not mass or candidate.dfa is None or target is None:
                raise ValueError(f"Invalid confirmed step {i+1} ({name})")
            candidate.prefix += self.labels[name]
            candidate.duties = self.guard.advance(candidate.duties, name, i + 1)
        if candidate.monitor_since == len(history):
            candidate.monitors = [candidate.program.automaton.start_state]
            candidate.node(candidate.dfa, candidate.monitor)
        # Menus shown between sensor readings can discover additional display
        # states. Restore their numbering without trusting them for progression.
        candidate.monitors = [TemporalState(frozenset(p), frozenset(o)) for p, o in data["monitor_ids"]]
        if (not candidate.monitors or candidate.monitors[0] != candidate.program.automaton.start_state
                or len(set(candidate.monitors)) != len(candidate.monitors)
                or any((s.pending | s.owed) - candidate.rules.keys() for s in candidate.monitors)):
            raise ValueError("Invalid monitor display state map")
        candidate.history = history
        candidate.node(candidate.dfa, candidate.monitor)
        candidate.terminal = data["terminal"]
        if candidate._progress() != data["progress"]:
            raise ValueError("Checkpoint does not match replayed product state")
        candidate.history, candidate.rejected = history, data["rejected"]
        failures = data.get("failures", {})
        if not isinstance(failures, dict) or any(
                name not in self.labels or type(n) is not int or n not in (1, 2)
                for name, n in failures.items()):
            raise ValueError("Invalid transient failure counts")
        candidate.failures = dict(failures)
        candidate.observe()
        candidate.terminal |= data["terminal"]
        candidate.last = dict(status=f"Restored revision {revision} · Replanned",
                              previously_unknown=data["evidence"]["pending"])
        candidate.cache, candidate.distributions = {}, {}
        self.__dict__.update(vars(candidate))

    def refresh(self, *, defer=False):
        self.context, self.observation = self.sim.observe()
        self.cache.clear()
        self.distributions.clear()
        if not defer:
            self.observe()

    def decide(self, frame, index):
        if index == -1:
            self.refresh()
            self.terminal = bool(self.observation["success"] or self.observation.get("ended"))
            self.last = dict(status="Replanned from a fresh observation")
            return
        if not 0 <= index < len(frame["choices"]):
            raise ValueError("Invalid choice")
        edge = frame["choices"][index]
        self.last = dict(source=frame["state"], edge=edge, status=edge["blocked"])
        if edge["blocked"]:
            return
        name = edge["name"]
        # A stale preview cannot authorize dispatch. Re-read simulator evidence.
        self.refresh()
        checks = self.guard.checks(name, self.observation, len(self.history))
        projected, denied = self.guard.evaluate(checks, self.duties, name, len(self.history) + 1)
        self.last["edge"] = dict(edge, guard=checks)
        self.terminal = bool(self.observation.get("success") or self.observation.get("ended"))
        # A sensor can return to its old value after changing the posterior
        # or the monitor. Identical refreshes do not append journal entries.
        preview = frame.get("sensors", {})
        changed = (preview.get("samples") != len(self.journal)
                   or preview.get("facts") != self.temporal.facts)
        grounding = self.observation.get("grounding_blocks", {}).get(name)
        if (denied or grounding or self.terminal or self.exclusion(name) or frame["history"] != self.history
                or frame["rules"] != self.rules
                or self.temporal.blocked or changed):
            reason = denied or grounding or self.exclusion(name) or self.temporal.blocked or "Observation or action prefix changed"
            self.last.update(status=reason + " · Replanned", previous_plan=frame["plan"],
                             edge=dict(edge, blocked=reason, conditional=0, guard=checks, denied=denied))
            return
        d, m, bad = self.transition(self.dfa, self.monitor, name)
        if self.constraints and (bad or m is None):
            raise RuntimeError("Decision no longer admissible")
        confirmed, receipt = self.sim.execute(name)
        self.refresh(defer=True)
        witnesses = self.observation.get("witnesses", {})
        if confirmed and name in witnesses:
            witness = check("execution_evidence_verified", {"segment": len(self.history)},
                            dict(monitored_execution=True, matching_execution_witness=witnesses[name]),
                            "post-action simulator observation", len(self.history) + 1)
            self.last["witness"] = witness
            if witness["status"] != "passed":
                confirmed = False
                self.last["previous_plan"] = frame["plan"]
                receipt = dict(exclude=True, reason="Guard · execution witness " + witness["status"],
                               simulator=str(receipt)[:250])
        self.last.update(status="Executed" if confirmed else "Simulator rejected action", receipt=str(receipt)[:500])
        if confirmed:
            self.duties = projected
            _, self.belief = self.predict(self.belief, name)
            self.rejected.clear()
            self.failures.clear()
            self.history.append(name)
            self.prefix += self.labels[name]
            self.dfa = d
            self.temporal.action(name, len(self.history))
        elif self.replanning and isinstance(receipt, dict) and receipt.get("exclude"):
            self.rejected[name] = receipt["reason"]
            self.last["status"] += " · " + receipt["reason"] + " · Replanned"
        elif self.replanning:
            self.failures[name] = self.failures.get(name, 0) + 1
            self.last["previous_plan"] = frame["plan"]
            self.last["status"] += " · Replanned"
        self.observe()
        if self.terminal and not self.observation["success"]:
            self.last["status"] += " · Episode ended without goal"
        elif self.terminal and not self.stop(self.dfa, self.monitor):
            self.last["status"] += " · Simulator ended before constraints were met"


def serve(spec, sim, vocab, bind, logits, emit):
    try:
        session = LiveSession(spec, sim, vocab, bind, logits)
        episode_id = uuid4().hex
        checkpoint = Path("automaton-state.json")
        if checkpoint.exists():
            raise RuntimeError("This worker directory already contains a different environment episode")
        session.save_state(checkpoint, episode_id, 0)
        for revision in range(256):
            frame = session.frame(revision)
            frame["checkpoint"] = dict(episode=episode_id, revision=revision,
                                       completed_round=session.round_complete)
            emit("automata", **frame)
            if frame["terminal"]:
                return
            command = Path(f"decision-{revision}")
            deadline = time.monotonic() + 900
            while not command.exists():
                if time.monotonic() >= deadline or Path("cancel").exists():
                    emit("stage", stage="Live session closed")
                    return
                time.sleep(.25)
            choice = json.loads(command.read_text(encoding="ascii"))
            if isinstance(choice, dict):
                session.edit_rules(frame, choice["rules"])
            elif choice == -2:
                return
            elif choice == -3:
                try:
                    session.refresh()
                    session.restore_state(checkpoint, episode_id, revision)
                except (ValueError, KeyError, TypeError, OSError) as exc:
                    session.last = dict(status=f"Restore rejected · {exc}")
            else:
                if choice >= 0 and not frame["choices"][choice]["blocked"]:
                    session.save_state(checkpoint, episode_id, revision, dispatching=frame["choices"][choice]["name"])
                session.decide(frame, choice)
            session.save_state(checkpoint, episode_id, revision + 1)
    finally:
        sim.close()

class VirtualHome:
    """Attach to Unity or start an isolated headless scene on the worker."""

    def __init__(self, spec):
        import os
        import socket
        import subprocess
        import sys

        self.process = None
        self.spec = spec
        if spec.get("virtualhome_root"):
            root = Path(spec["virtualhome_root"]).expanduser().resolve(strict=True)
            sys.path.insert(0, str(root))
        from virtualhome.legacy.comm_unity import UnityCommunication

        try:
            if spec.get("launch_unity"):
                if not spec.get("virtualhome_root"):
                    raise ValueError("Set virtualhome_root to the trusted VirtualHome installation")
                executable = root / "virtualhome/legacy/exec_linux_07_01.x86_64"
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = str(sock.getsockname()[1])
                self.process = subprocess.Popen(
                    [str(executable), "-batchmode", "-nographics", "-http-port=" + port,
                     "-logFile", str(Path("unity.log").resolve())],
                    env=dict(os.environ, HOME=str(Path.cwd())),
                )
                for _ in range(60):
                    if self.process.poll() is not None:
                        raise RuntimeError("Unity exited during startup. Check unity.log")
                    with socket.socket() as sock:
                        if sock.connect_ex(("127.0.0.1", int(port))) == 0:
                            break
                    time.sleep(.5)
                else:
                    raise RuntimeError("Unity startup timed out")
                self.client = UnityCommunication(port=port)
                if not self.client.reset(0):
                    raise RuntimeError("Unity reset failed")
            else:
                self.client = UnityCommunication()
            self.bind_scene(spec)
        except BaseException:
            self.close()
            raise

    def bind_scene(self, spec):
        self.actions = spec["actions"]
        self.objects = spec["objects"]
        self.commands = {}
        self.confirmed = []
        self.recorded = {}
        self.attempt = 0
        graph = self.graph()
        self.types = {name: graph[key]["class_name"] for name, key in self.objects.items()}
        self.initial_lids = {
            node["class_name"]: "OPEN" in node["states"]
            for node in graph.values()
            if node.get("prefab_name") == "PRE_FUR_Toilet_01"
            and ("OPEN" in node["states"]) != ("CLOSED" in node["states"])
        }
        self.lid_trace = {}
        if self.process and len(set(self.types.values())) != len(self.types):
            raise ValueError("Legacy scene traces require distinct object classes in the menu")
        for name, tokens in self.actions.items():
            action, *args = tokens
            if not action.isidentifier() or not args:
                raise ValueError("Expected a VirtualHome operation and object labels")
            parts = ["[" + action.upper() + "]"]
            for arg in args:
                node = graph[self.objects[arg]]
                if arg.rsplit("_", 1)[0].replace("_", "").lower() != node["class_name"].replace("_", "").lower():
                    raise ValueError(f"{arg} does not match Unity object {node['class_name']}")
                parts.append(f"<{node['class_name']}> ({node['id']})")
            self.commands[name] = " ".join(parts)

    def graph(self):
        ok, graph = self.client.environment_graph()
        if not ok:
            raise RuntimeError("Cannot observe the VirtualHome scene")
        return {node["id"]: node for node in graph["nodes"]}

    def observe(self):
        graph = self.graph()
        states = {name: list(graph[key]["states"]) for name, key in self.objects.items()}
        for name, kind in self.types.items():
            for field, yes, no in (("power", "ON", "OFF"), ("open", "OPEN", "CLOSED")):
                obj = self.recorded.get(kind, {})
                if field in obj and (yes in states[name] or no in states[name]):
                    states[name] = [v for v in states[name] if v not in (yes, no)]
                    states[name].append(yes if obj[field] else no)
        goal = self.spec["goal_states"]
        if not goal:
            raise ValueError("Supply the required Unity object states")
        success = all(value in states[key] for key, value in goal.items())
        instruction = self.spec["instruction"] + " Observed states: " + str(states)
        checks, witnesses = {}, {}
        for name, (verb, target, *_) in self.actions.items():
            flags = {"open": ("OPEN", "CLOSED"), "close": ("CLOSED", "OPEN"),
                     "switchon": ("ON", "OFF"), "switchoff": ("OFF", "ON")}.get(verb)
            if flags:
                present = set(flags).intersection(states[target])
                supports = True if len(present) == 1 else None
                witnesses[name] = flags[0] in present if supports else None
                checks[name] = [dict(rule="target_admits_action", source="VirtualHome object states",
                                     grounding=dict(target=target, skill=verb),
                                     facts=dict(acts_on=True, target_supports_action=supports))]
        return dict(instruction=instruction, entities=tuple(states), goal=self.spec["tl_goal"],
                    tl_goal=self.spec["tl_goal"]), dict(states=states, success=success, lid_trace=self.lid_trace,
                                                       guard_checks=checks, witnesses=witnesses)

    def execute(self, name):
        script = [self.commands[name]]
        options = {}
        if self.process is not None:
            # Legacy Unity releases bindings at each render boundary. Replay
            # only inside our private scene, never on an attached operator scene.
            if not self.client.reset(0):
                raise RuntimeError("Cannot restore the initial Unity scene")
            script = self.confirmed + script
            self.attempt += 1
            if "episode" in self.spec:
                options.update(randomize_execution=True, random_seed=self.spec["seed"])
                output = Path(f"episode-{self.spec['episode']}/scene-{self.attempt}").resolve()
                output.parent.mkdir(exist_ok=True)
            else:
                output = Path(f"scene-{self.attempt}").resolve()
            options.update(save_scene_states=True, output_folder=str(output) + "/")
        ok, receipt = self.client.render_script(
            script, processing_time_limit=60, skip_execution=False, find_solution=False,
            gen_vid=False, image_synthesis=[], capture_screenshot=False, **options)
        if ok and self.process is not None:
            trace = json.loads((output / "script/ss_script.json").read_text(encoding="utf-8-sig"))
            objects = {}
            for frame in trace["states"]:
                for obj in frame["objects"]:
                    objects[obj["type"]] = obj
            # Legacy Unity emits a full initial frame followed by sparse changes.
            # The toilet prefab's raw flag can mean lid down. Anchor its polarity
            # to the reset graph, independently of the requested goal or action.
            self.lid_trace = {}
            for initial in trace["states"][0]["objects"]:
                kind = initial["type"]
                if kind in self.initial_lids and "open" in initial and "open" in objects[kind]:
                    start, end = initial["open"], objects[kind]["open"]
                    opened = self.initial_lids[kind] ^ (start != end)
                    self.lid_trace[kind] = dict(initial_open=self.initial_lids[kind],
                                                raw_start=start, raw_end=end, decoded_open=opened)
                    objects[kind] = dict(objects[kind], open=opened)
            self.recorded = objects
            self.confirmed = script
            receipt = f"Unity rendered {len(script)} operations · {len(trace['states'])} state updates"
        elif not ok and self.process is not None and "impossible to execute" in str(receipt).lower():
            # Private scenes replay the same prefix. Try a different first edge
            # (for example, walk) before proposing this operation again.
            receipt = dict(exclude=True, reason="Unity rejected this command at the current step",
                           message=str(receipt))
        return ok, receipt

    def close(self):
        if self.process is not None and self.process.poll() is None:
            import subprocess
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def _press_button(env, entity):
    """Stop at sustained sensor activation, before driving into the button body."""
    import numpy as np

    physics, robot = env.physics, env.robot
    pos = np.asarray(entity.get_xpos(physics)).copy()
    quat = np.asarray(robot.get_end_effector_quat(physics)).copy()
    high = pos + [0, 0, .15]
    lift = np.asarray(robot.get_end_effector_pos(physics)).copy()
    lift[2] = max(high[2], lift[2])
    # Lift off the previous choice before crossing the row of buttons.
    coarse = [lift, high, pos + [0, 0, .055], pos + [0, 0, .042]]
    # The closed fingers touch the cap well above the entity origin.
    targets = [(goal, 15) for goal in coarse]
    targets.extend((pos + [0, 0, z], 4) for z in np.arange(.041, .024, -.0005))
    receipt = dict(stage_success=False, ended=False, control_steps=0, peak_force=0.)
    for goal, ticks in targets:
        valid, q = robot.get_qpos_from_ee_pos(physics=physics, pos=goal, quat=quat)
        if not valid or not np.isfinite(q).all():
            return dict(receipt, reason="Unreachable press pose")
        command = np.r_[q, 0., 0.]
        for _ in range(ticks):
            timestep = env.step(command)
            force = float(physics.bind(entity.touch_sensor).sensordata[0])
            receipt.update(control_steps=receipt["control_steps"] + 1,
                           force=force, peak_force=max(receipt["peak_force"], force),
                           active_steps=int(entity.num_activated_steps),
                           stage_success=bool(entity.is_pressed()), ended=bool(timestep.last()))
            if receipt["ended"] or receipt["stage_success"]:
                return receipt
    return dict(receipt, reason="No sustained button contact")


def _fruit_grounding(instruction, entities, calls):
    """Constrain named picks only when the visible instruction identifies one entity."""
    match = re.fullmatch(r"\s*(?:please\s+)?put\s+(?:the\s+)?(.+?)\s+(?:into|in|on)\s+.+",
                         instruction, re.IGNORECASE)
    if not match:
        return {}

    def normalized(text):
        return " ".join(text.casefold().replace("_", " ").split())

    matches = [entity for entity in entities if normalized(entity) == normalized(match[1])]
    if len(matches) != 1:
        return {}
    return {name: f"Instruction requires picking {matches[0]}"
            for name, (skill, params) in calls.items()
            if skill == "pick" and params["target_entity_name"] != matches[0]}


class VLABench:
    """Ground menu entries in the numbered camera views returned by the live task."""

    def __init__(self, spec):
        from test_regr.VLABenchAgentInterface.simulation.environment import create_environment
        import random
        import numpy as np

        self.spec = spec
        # Task sampling uses module RNGs in addition to the environment RNG.
        seed = spec.get("seed", 42)
        random.seed(seed)
        np.random.seed(seed)
        self.ended = False
        self.env = create_environment(spec["task"], simulator_seed=seed)
        self.entities = None
        self.views = []
        self.actions, self.calls = {}, {}
        self.payload = None
        try:
            self.env.reset()
            self.instruction = spec.get("instruction") or self.env.task.get_instruction()
        except BaseException:
            self.close()
            raise

    def observe(self):
        from test_regr.VLABenchAgentInterface.simulation.agent import _task_success
        from test_regr.VLABenchAgentInterface.simulation.environment import numbered_views_from_observation

        for image in self.views:
            image.close()
        obs = self.env.get_observation(require_pcd=False)
        self.views, names = numbered_views_from_observation(self.env, obs)
        if self.entities is None:
            self.entities = tuple(names)
            if self.spec.get("expand_picks"):
                container = self.spec["actions"]["place"][1]
                candidates = [n for n in names if n not in ("table", container)]
                if not candidates or container not in names:
                    raise ValueError("Missing pick candidates or destination")
                picks = {f"pick_{i}": ["pick", n] for i, n in enumerate(candidates)}
                self.spec["actions"] = {**picks, **self.spec["actions"]}
                did = ",".join(f"did_{name}('op')" for name in picks)
                trigger = f"orL({did})" if len(picks) > 1 else did
                self.spec["temporal"] = dict(self.spec["temporal"],
                                             release=f"responseL({trigger},did_place('op'))")
                # Divide the total pick mass over the observed candidates.
                # Keep the suite template immutable across seeds.
                hmm = self.spec.get("hmm")
                if hmm and "pick" in hmm["symbols"]:
                    self.spec["hmm"] = expand_pick_hmm(hmm, picks)
                    if self.spec.get("require_grasp"):
                        self.spec["temporal"]["grasp"] = f"recursL({trigger})"
            for name, (skill, target) in self.spec["actions"].items():
                param = {"press": "target_entity_name", "pick": "target_entity_name",
                         "place": "target_container_name"}[skill]
                index = target if type(target) is int else self.entities.index(target)
                if not 0 <= index < len(names):
                    raise ValueError("Object pointer outside the observed scene")
                self.actions[name] = ["skill:" + skill, "arg:" + param, f"obj:{index}"]
                self.calls[name] = (skill, {param: names[index]})
        if tuple(names) != self.entities:
            raise RuntimeError("Camera entity numbering changed. Start a new session before executing.")
        instruction = self.instruction
        blocks = (_fruit_grounding(instruction, self.entities, self.calls)
                  if self.spec["task"] == "select_fruit" else {})
        checks, witnesses = self.guard_evidence()
        return dict(instruction=instruction, task=self.spec["task"],
                    entities=self.entities, entity_table=self.entities, images=self.views), dict(
                        instruction=instruction, entities=self.entities, views=len(self.views),
                        guard_checks=checks, witnesses=witnesses,
                        grounding_blocks=blocks, ended=self.ended, success=_task_success(self.env))

    def guard_evidence(self):
        checks, witnesses = {}, {}
        for name, (skill, params) in self.calls.items():
            target = next(iter(params.values()))
            entity = self.env.task.entities[target]
            if skill == "press" and self.spec["task"] == "select_painting":
                supported = hasattr(entity, "touch_sensor") and callable(getattr(entity, "is_pressed", None))
                checks[name] = [dict(rule="target_admits_action", source="VLABench button sensor",
                                     grounding=dict(target=target, skill=skill),
                                     facts=dict(acts_on=True, target_supports_action=supported))]
            if skill == "pick" or (skill == "place" and self.payload is not None):
                obj = target if skill == "pick" else self.payload
                sensor = getattr(self.env.task.entities[obj], "is_grasped", None)
                if callable(sensor):
                    try:
                        reading = sensor(self.env.physics, self.env.robot)
                        held = None if reading is None else bool(reading)
                    except (AttributeError, TypeError, KeyError, ValueError):
                        held = None
                    if skill == "place":
                        checks[name] = [dict(rule="holding", source="VLABench grasp sensor",
                                             grounding=dict(hand="gripper", target=obj),
                                             facts=dict(manipulates_held=True, already_in_effect=False,
                                                        hand_holds=held))]
                    witnesses[name] = held if skill == "pick" or held is None else not held
        return checks, witnesses

    def execute(self, name):
        skill, params = self.calls[name]
        if skill == "press":
            entity = self.env.task.entities[params["target_entity_name"]]
            if self.spec["task"] == "select_painting":
                from test_regr.VLABenchAgentInterface.simulation.agent import _task_success

                if not hasattr(entity, "touch_sensor") or not hasattr(entity, "is_pressed"):
                    return False, dict(exclude=True, reason="Selected entity has no button sensor")
                receipt = _press_button(self.env, entity)
                self.ended = receipt["ended"]
                success = bool(_task_success(self.env))
                receipt.update(skill=skill, parameters=params, task_success=success)
                # This task has one grammar operation. A distractor is a real
                # physical press but cannot discharge the selection obligation.
                if receipt["stage_success"] and not success and not self.ended:
                    receipt.update(exclude=True, reason="Button pressed without satisfying the goal")
                return receipt["stage_success"] and success, receipt
        from VLABench.utils.skill_lib import SkillLib

        if skill == "press":
            result = SkillLib.press(self.env, target_pos=entity.get_xpos(self.env.physics).copy())
        else:
            result = getattr(SkillLib, skill)(self.env, **params)
        if result is None or len(result) != 4:
            raise RuntimeError("SkillLib returned no execution receipt")
        observations, _, applied, done = result
        if skill == "pick" and applied:
            self.payload = params["target_entity_name"]
        from test_regr.VLABenchAgentInterface.simulation.agent import _task_success

        self.ended = bool(done)
        return bool(applied), dict(skill=skill, parameters=params, frames=len(observations),
                                   stage_success=bool(applied), ended=self.ended, task_success=bool(_task_success(self.env)))

    def close(self):
        for image in self.views:
            image.close()
        self.env.close()


def verify_episode(session, record, emit, *, verify_guard=False):
    """Probe one forbidden edge, then follow the checkpoint with a bounded retry budget."""
    revision = 0

    def snapshot(fixed_plan=None):
        nonlocal revision
        frame = session.frame(revision, fixed_plan)
        emit("verification_step", index=record["index"], **frame)
        revision += 1
        return frame

    frame = snapshot()
    if frame["observation"]["success"]:
        raise ValueError("Goal already true before execution")
    if verify_guard:
        record["reloads"] = 0
        denied = next(i for i, c in enumerate(frame["choices"]) if c["denied"])
        session.decide(frame, denied)
        probe = snapshot()
        if (probe["history"] or probe["state"] != frame["state"] or probe["guard"] != frame["guard"]
                or probe["last"].get("receipt") or frame["choices"][denied]["conditional"] != 0):
            raise RuntimeError("Guard inspection changed the product or dispatched an action")
        record["guard_probe"] = frame["choices"][denied]["denied"]
        frame = probe
    blocked = next((i for i, edge in enumerate(frame["choices"]) if edge["audit"]), None)
    if session.constraints and blocked is not None:
        session.decide(frame, blocked)
        probe = snapshot(frame["plan"])
        if (probe["state"] != frame["state"] or probe["history"] != frame["history"]
                or probe["last"].get("receipt") or frame["choices"][blocked]["conditional"] != 0):
            raise RuntimeError("Forbidden edge advanced the session")
        record["violation"] = probe["last"]["status"]
        frame = probe
    record["violating_attempts"] = 0
    for _ in range(6):
        if not frame["plan"] or frame["terminal"]:
            break
        name = frame["plan"][0]
        index = next(i for i, edge in enumerate(frame["choices"]) if edge["name"] == name)
        if frame["choices"][index]["blocked"]:
            raise RuntimeError("Planner returned a blocked choice")
        if frame["choices"][index]["audit"]:
            record["violating_attempts"] += 1
        session.decide(frame, index)
        record["attempts"].append(name)
        failed = session.history == frame["history"]
        remaining = [] if failed else frame["plan"][1:]
        following = snapshot(None if session.replanning else remaining)
        if verify_guard and not failed and not following["terminal"]:
            path = Path(f"guard-state-{record['index']}.json")
            episode_id = str(record["index"])
            session.save_state(path, episode_id, following["revision"])
            session.refresh()
            session.restore_state(path, episode_id, following["revision"])
            restored = snapshot(None if session.replanning else remaining)
            for key in ("history", "state", "rules", "guard", "stop", "acceptance"):
                if restored[key] != following[key]:
                    raise RuntimeError(f"Guard reload changed {key}")
            record["reloads"] += 1
            following = restored
        if following["history"] == frame["history"]:
            record["failures"] += 1
            if (following["state"]["dfa"] != frame["state"]["dfa"] or
                    (following["state"] != frame["state"] and following["sensors"] == frame["sensors"])):
                raise RuntimeError("Rejected action changed the product state")
            if not session.replanning:
                frame = following
                break
            if not following["terminal"]:
                session.decide(following, -1)
                following = snapshot()
                record["replans"] += 1
        frame = following
    record.update(goal=frame["observation"]["success"], stop=frame["stop"])
    if record["goal"] and record["stop"] and frame["history"]:
        record["outcome"] = "success"
    else:
        record["outcome"] = "failed"


def expand_pick_hmm(hmm, picks):
    """Replace the generic pick column with equiprobable scene-specific picks."""
    symbols = hmm["symbols"]
    if not picks or symbols.count("pick") != 1 or any(len(row) != len(symbols) for row in hmm["emission"]):
        raise ValueError("Expected one pick column and a nonempty scene menu")
    i = symbols.index("pick")
    return dict(hmm, symbols=[*symbols[:i], *picks, *symbols[i+1:]],
                emission=[[*row[:i], *([row[i] / len(picks)] * len(picks)), *row[i+1:]]
                          for row in hmm["emission"]])


def verify_suite(suite, runtime, planner, emit):
    tasks, seeds = suite["tasks"], suite["seeds"]
    constraints = suite.get("constraints", True)
    replanning = suite.get("replanning", True)
    liveness = suite.get("liveness", True)
    if any(type(value) is not bool for value in (constraints, replanning, liveness)):
        raise ValueError("constraints, replanning and liveness must be booleans")
    if (not tasks or not seeds or len(tasks) * len(seeds) > 32 or len(set(seeds)) != len(seeds)
            or any(type(seed) is not int or not 0 <= seed < 2**31 for seed in seeds)):
        raise ValueError("Choose 1–32 episodes with distinct nonnegative 31-bit seeds")
    results = []
    for task in tasks:
        domain = task["domain"]
        if domain not in ("eai", "vlabench"):
            raise ValueError("Unknown verification domain")
        for seed in seeds:
            if Path("cancel").exists():
                return
            index = len(results)
            spec = dict(task, seed=seed, episode=index, launch_unity=True,
                        virtualhome_root=suite.get("virtualhome_root"))
            record = dict(index=index, domain=domain, task=task["task"], seed=seed,
                          constraints=constraints, replanning=replanning, liveness=liveness,
                          attempts=[], failures=0, replans=0, outcome="error")
            emit("stage", stage=f"Episode {index + 1} · {task['task']} · seed {seed}")
            try:
                with runtime.domain_scope(domain):
                    sim = VirtualHome(spec) if domain == "eai" else VLABench(spec)
                    try:
                        session = LiveSession(spec, sim, getattr(runtime, domain + "_vocabulary"),
                                              lambda ctx: runtime.dfa_for(domain, ctx),
                                              lambda ctx, row: planner.sequence_logits(domain, ctx, row),
                                              constraints=constraints, replanning=replanning, liveness=liveness)
                        verify_episode(session, record, emit, verify_guard=suite.get("verify_guard", False))
                    finally:
                        sim.close()
            except Exception as exc:
                record.update(outcome="error", error=f"{type(exc).__name__}: {exc}")
            results.append(record)
            emit("episode", **record)
    rates = []
    for key in ("eai", "vlabench", "overall"):
        rows = [r for r in results if key == "overall" or r["domain"] == key]
        if rows:
            rates.append(dict(domain=key, total=len(rows),
                              goals=sum(bool(r.get("goal")) for r in rows),
                              violations=sum(r.get("violating_attempts", 0) for r in rows),
                              replans=sum(r["replans"] for r in rows),
                              successes=sum(r["outcome"] == "success" for r in rows),
                              errors=sum(r["outcome"] == "error" for r in rows)))
    emit("verification_summary", constraints=constraints, replanning=replanning, liveness=liveness, rates=rates)


def run(job, main, argv, emit, validate_joint):
    from test_regr import embodied_runtime as agents

    spec = job["samples"][0]
    if "tasks" in spec:
        if not job["joint"] or not spec.get("launch_unity"):
            raise ValueError("Verification requires a joint checkpoint and private Unity scenes")

        def verify(runtime, planner):
            verify_suite(spec, runtime, planner, emit)
            return 0

        return validate_joint(main, argv[1:], live=verify)
    domain = spec["domain"]
    if domain not in ("eai", "vlabench"):
        raise ValueError("Choose EAI or VLABench")

    def start(vocab, bind, logits):
        sim = VirtualHome(spec) if domain == "eai" else VLABench(spec)
        serve(spec, sim, vocab, bind, logits, emit)

    if job["joint"]:
        def loaded(runtime, planner):
            with runtime.domain_scope(domain):
                start(getattr(runtime, domain + "_vocabulary"),
                      lambda ctx: runtime.dfa_for(domain, ctx),
                      lambda ctx, row: planner.sequence_logits(domain, ctx, row))
            return 0
        return validate_joint(main, argv[1:], live=loaded)

    return agents.command((domain,), argv, lambda rest: standalone(main, domain, rest, start))


def standalone(main, domain, argv, start):
    from test_regr import embodied_runtime as agents

    if domain == "eai":
        args = main.parse_args(argv)
        agents.configure(args, argv)
        if not args.model or not Path(args.model).is_file():
            raise ValueError("Select an existing trained EAI checkpoint")
        examples = main.load_examples(args, args.device)
        program, bundle = main.load_trained_program(args, examples, args.device)
        head = program.autoregressive_head
        head.eval()
        start(bundle.vocabulary, bundle.policy_for,
              lambda ctx, row: head.sequence_logits(ctx["instruction"], row))
    else:
        args = main.build_parser().parse_args(argv)
        agents.configure(args, argv)
        main.apply_knowledge_argument(args)
        if not args.resume_adapter or not Path(args.resume_adapter).is_dir():
            raise ValueError("Select a trained VLABench planner adapter")
        runtime = main.build_constraint_runtime(
            main.build_vlabench_world_graph("vlabench_live_world"),
            max_entities=args.max_entities, max_operations=args.max_operations, name_prefix="vlabench_live",
        )
        planner = main._load_planner(args, runtime.vocabulary)
        planner.eval()
        start(runtime.vocabulary, lambda ctx: runtime.dfa_for(domain, ctx), planner.sequence_logits)
