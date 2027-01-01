"""EAI and VLABench capabilities. Core DomiKnowS never imports this integration."""
from functools import lru_cache, partial, wraps
from pathlib import Path
from domiknows.embodiedAgent import lifecycle
from domiknows.embodiedAgent.config import load, PROFILES

from domiknows.embodiedAgent import EmbodiedAgent
from domiknows.embodiedAgent.planning import SafetyDFA, Verdict, assess, episode_for, propose, accepts
from domiknows.embodiedAgent.registry import default_registry
from domiknows.embodiedAgent.safety import RULES, TERMINAL_RULES
from domiknows.embodiedAgent.context import KNOWLEDGE_CONTEXT_FIELDS


def planner_context(domain, source=None, *, context=None):
    if domain == "eai":
        from test_regr.EmbodiedAgentInterface.utils.planner_context import eai_context
        return eai_context(source, context=context)
    from test_regr.VLABenchAgentInterface.planner_context import planner_context as visual
    return visual(domain, source, context=context)



class Benchmark:
    safety_catalogue = RULES

    def __init__(self, domain, runtime, config):
        self.domain = domain
        self.runtime = runtime
        self.joint = hasattr(runtime, "eai_dfa")
        if runtime is None:
            self.vocabulary = self.world = None
        elif self.joint:
            self.vocabulary = getattr(runtime, domain + "_vocabulary")
            self.world = getattr(runtime.world, domain)
        elif domain == "eai":
            self.vocabulary = runtime[1]
            self.world = runtime[0].world_constraint_bundle
        else:
            self.vocabulary = runtime.vocabulary
            self.world = runtime.world_bundle
        if config.get("executor") not in (None, "eai.symbolic" if domain == "eai" else "vlabench.controller"):
            raise ValueError("Incompatible benchmark executor")
        if config.get("actions") or config.get("goal"):
            raise ValueError("Benchmark actions and goals belong to the selected domain graph")

    def manifest(self, profile):
        if self.runtime is None:
            return {"binding": "per-episode"}
        if self.joint:
            from test_regr.JointEmbodiedAgentInterface.utils.knowledge_manifest import knowledge_manifest
            knowledge = knowledge_manifest(self.runtime, safety_profile=profile)
            return {"runtime": self.runtime.runtime_checksum,
                    "definitions": knowledge["definition_sha256"],
                    "activation": knowledge["activation_sha256"]}
        from domiknows.embodiedAgent.config import fingerprint
        base = self.runtime[0] if self.domain == "eai" else self.runtime.dfa
        rules = [(r.name, r.domain, r.phase, r.expression) for r in base.constraint_program.rules]
        return {"runtime": fingerprint(self.vocabulary.tokens), "definitions": fingerprint(rules)}

    def bind(self, episode):
        from test_regr.JointEmbodiedAgentInterface.transfer.safety.audit import SceneEvidence
        policy = episode.resources.get("native_policy")
        if policy is not None:
            self.vocabulary = episode.resources["vocabulary"]
            self.world = episode.resources["world"]
            context = dict(episode.observation)
        else:
            context = planner_context(self.domain, episode.observation)
        if episode.instruction:
            context["instruction"] = episode.instruction
        if self.domain == "eai":
            from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import _goal_context
            if policy is None:
                context, _ = _goal_context(self.world, context)
            context["entities"] = context.get("entities") or context.get("entity_table") or ()
        episode.context = context
        episode.evidence = episode.resources.get("evidence") or SceneEvidence({})
        if episode.evidence.scene_hash:
            from test_regr.JointEmbodiedAgentInterface.transfer.safety.audit import eai_scene_hash
            expected = eai_scene_hash(context) if self.domain == "eai" else episode.resources.get("scene_hash")
            if episode.evidence.scene_hash != expected:
                raise ValueError("Safety evidence belongs to another scene")
        if "vh_commands" in episode.resources:
            from domiknows.embodiedAgent.unity.commands import sources
            if self.domain != "eai" or policy is not None:
                raise ValueError("Explicit commands require EAI replay")
            context = dict(context, vh_sources=sources(episode.resources["vh_commands"]))
        episode.audit_context, episode.planning_evidence = context, episode.evidence
        reconstruction = episode.resources.get("vh_reconstruction")
        if reconstruction is not None and (self.domain != "eai" or episode.config["profile"] != "safety-integrated"
                or any(episode.resources.get(k) is not None for k in ("physical_instruments", "evidence", "native_policy"))):
            raise ValueError("VirtualHome reconstruction requires isolated EAI safety planning")
        planning_profile = "safety-integrated" if episode.agent.world.plan_override else episode.config["profile"]
        if planning_profile == "safety-integrated" and episode.resources.get("evidence") is None:
            from test_regr.JointEmbodiedAgentInterface.transfer.safety.benchmark import planning_evidence
            episode.audit_context, episode.planning_evidence = planning_evidence(
                self.domain, context, self, instruments=episode.resources.get("physical_instruments"),
                reconstruction=reconstruction, igibson_capabilities=episode.resources.get("igibson_capabilities"))
        context = dict(context, safety_profile=planning_profile, safety_audit=partial(self.prefix, episode))
        if policy is not None:
            from domiknows.embodiedAgent.planning import bind_profile
            policy.episode = episode
            return bind_profile(policy, context)
        if self.joint or self.domain == "vlabench":
            return self.runtime.dfa_for(self.domain, context)
        from test_regr.EmbodiedAgentInterface.utils.constraint_compiler import bind_eai_policy
        return bind_eai_policy(self.runtime[0], self.vocabulary, context)

    @staticmethod
    def release_actions(episode):
        policy = episode.policy
        if isinstance(policy, SafetyDFA):
            policy = policy.base_dfa
        effects = policy.adapter.requirements.planning.effects
        return frozenset(action for action, _, _, hands in effects if "right" in hands)

    def audit(self, episode, labels, *, complete=True, dispatch=False):
        from test_regr.JointEmbodiedAgentInterface.transfer.safety.audit import audit_eai, audit_vlabench
        evidence = episode.evidence if dispatch else episode.planning_evidence
        if self.domain == "eai":
            context = episode.context if dispatch else episode.audit_context
            return audit_eai(labels, self.vocabulary, self.world, context, evidence, complete=complete)
        from test_regr.VLABenchAgentInterface.plan_codec import labels_to_plan
        plan = labels_to_plan(labels, self.vocabulary, world=self.world)
        return audit_vlabench(plan, episode.context["entity_table"], evidence,
                              episode.resources.get("scene_hash"), instruction=episode.context["instruction"],
                              complete=complete, release_actions=self.release_actions(episode),
                              require_observed_gripper=dispatch)

    def prefix(self, episode, labels, prior, successor, complete):
        # A partial action is not evidence that a required argument is missing.
        # Padding after the first EOS does not represent another completed action.
        if prior.semantic.ended:
            return ()
        token = self.vocabulary.token_for_label(labels[-1])
        if not complete:
            if self.domain == "eai":
                if successor.semantic.pending:
                    if token not in self.world.actions or not prior.semantic.pending:
                        return ()
                    labels = labels[:-1]
            elif successor.semantic.skill:
                if not token.startswith("skill:") or not prior.semantic.skill:
                    return ()
                labels = labels[:-1]
            labels = (*labels, self.vocabulary.eos_label)
        audit = self.audit(episode, labels, complete=complete)
        if episode.planning_evidence.planning:
            episode.planning_evidence.planning.annotate(audit.checks)
        checks = []
        for row in audit.checks:
            terminal = row["rule"] in TERMINAL_RULES
            if complete or not terminal:
                checks.extend(episode.agent.world.filter([row], "completion" if terminal else "planning",
                              episode.config["profile"]=="safety-integrated"))
        checks.extend(episode.checks({"name": "", "params": {}}, episode.facts, "planning", len(labels)))
        if complete:
            checks.extend(episode.checks({"name": "", "params": {}}, episode.facts, "completion", len(labels)))
        return checks

    def authorize(self, episode, labels):
        # Discard speculative decoding candidates. Recompute the exact selections
        # only for this plan, immediately before dispatch.
        provider = getattr(episode.planning_evidence, "controller", None)
        recovery = getattr(provider, "preflight", None)
        from domiknows.embodiedAgent.physical_recovery import RecoveryPlanner
        if isinstance(recovery, RecoveryPlanner):
            recovery.selections.clear()
            recovery.escalations.clear()
        audit = self.audit(episode, labels, dispatch=True)
        from domiknows.embodiedAgent.bindings import obligations
        episode.dispatch_audit = audit
        episode.proposed_obligations = obligations(audit)
        checks = [check for row in audit.checks for check in episode.agent.world.filter(
            [row], "completion" if row["rule"] in TERMINAL_RULES else "dispatch")]
        if not audit.scorable or audit.ungrounded or (audit.operation_count and not checks):
            checks.append(dict(rule="grounding", status="unknown"))
        for stage in ("dispatch", "completion"):
            checks.extend(episode.checks({"name": "", "params": {}}, episode.facts, stage, 0))
        episode.pending.update(0, checks)
        # Only the native worker can measure a future fixture sweep at its actual
        # instant. Its select() gate requires this measurement before any motion.
        due = [c for c in checks if not (episode.agent.executor is controller
               and c["rule"] == "necessary_sweep_clear" and c["status"] == "unknown"
               and c.get("origin") == "plan")]
        return assess(due, required=True)

    def dispatch(self, episode, labels):
        from domiknows.embodiedAgent.physical_recovery import RecoveryPlanner
        provider = getattr(episode.planning_evidence, "controller", None)
        recovery = getattr(provider, "preflight", None)
        if isinstance(recovery, RecoveryPlanner) and recovery.selections and episode.agent.executor is not symbolic:
            # An executor cannot silently run its default motion after a different
            # one passed the safety intersection.
            from copy import deepcopy
            execute_selected = getattr(episode.agent.executor, "execute_selected", None)
            if not callable(execute_selected):
                return episode.outcome(Verdict(False, "unbound controller selection"), labels)
            result = execute_selected(episode, labels, deepcopy(recovery.selections))
        else:
            result = episode.agent.executor(episode, labels)
        episode.completed = result.get("completed", 0)
        if result.get("safety"):
            episode.pending.update(0, result["safety"]["checks"])
        ok = result["success"]
        return episode.outcome(Verdict(ok, "accepted" if ok else result["termination_reason"],
                                       tuple(result.get("safety", {}).get("checks", ()))),
                               None if ok else labels, result)


def symbolic(episode, labels):
    policy = episode.policy
    if isinstance(policy, SafetyDFA):
        policy = policy.base_dfa
    state = policy.start_state
    for label in labels:
        state = policy.step(state, label)
    return dict(success=policy.is_accepting(state), termination_reason="symbolic",
                state=state.semantic.grounded, completed=episode.domain.audit(episode, labels).operation_count)


def controller(episode, labels):
    from test_regr.JointEmbodiedAgentInterface.transfer.safety.worker import execute_guarded, native
    from test_regr.VLABenchAgentInterface.plan_codec import labels_to_plan
    domain = episode.domain
    env = episode.resources["env"]
    if tuple(sorted(env.task.entities)) != tuple(episode.context["entity_table"]):
        raise ValueError("Controller entity table differs from planner")
    if episode.evidence.scene_hash != native.fingerprint(env):
        raise ValueError("Controller evidence differs from the current scene")
    plan = labels_to_plan(labels, domain.vocabulary, world=domain.world)
    result = execute_guarded(env, episode.resources["row"], plan, episode.evidence,
                             release_actions=domain.release_actions(episode))
    return {**result, "completed": len(plan) if result["termination_reason"] == "completed" else 0}


def decode(episode):
    """Use a supplied policy model's ranked label proposals with the bound DFA."""
    from domiknows.embodiedAgent.execution import NoPlan
    if "rank" not in episode.resources:
        raise NoPlan("No ranking model available for replanning")
    state = episode.policy.start_state
    for _ in range(episode.config.get("max_tokens", 256)):
        for label in episode.resources["rank"](episode, state):
            successor = episode.policy.step(state, label)
            if successor is not None:
                yield label
                state = successor
                break
        else:
            break
        if episode.policy.is_accepting(state):
            return
    raise NoPlan("No accepted continuation within token budget")


def refresh(episode):
    observation = episode.resources["refresh"](episode)
    if "native_policy" in episode.resources:
        raise ValueError("Rebind a native policy to refreshed observations")
    return observation


def benchmark_registry(**runtimes):
    registry = default_registry()
    for name, runtime in runtimes.items():
        if name not in ("eai", "vlabench"):
            raise ValueError(name)
        registry.register("domain", name, partial(Benchmark, name, runtime))
    registry.register("executor", "eai.symbolic", symbolic)
    registry.register("executor", "vlabench.controller", controller)
    registry.register("planner", "ranked", decode)
    registry.register("observe", "benchmark", refresh)
    return registry


def create_agent(runtime, domain, *, profile="benchmark-compatible", **overrides):
    """Share compiled parameters while giving each episode its own observations."""
    config = dict(extends=domain, profile=profile, planner="ranked",
                  executor="eai.symbolic" if domain == "eai" else "vlabench.controller")
    return EmbodiedAgent.from_config(
        {**config, **overrides},
        registry=benchmark_registry(**{domain: runtime}))

DEFAULTS = Path(__file__).resolve().parents[1] / "domiknows/embodiedAgent/examples"


def build_agent(name, runtime=None, *, directory=DEFAULTS, profile=None):
    cfg = load(Path(directory) / f"{name}.yaml")
    if cfg.get("extends") != name:
        raise ValueError(f"Expected {name} agent configuration")
    if profile is not None:
        cfg["profile"] = profile
    return EmbodiedAgent.from_config(cfg, registry=benchmark_registry(**{name: runtime}))


def runtime_agent(domain, runtime):
    """Attach the configured agent to a real graph, retaining the stage-one objects."""
    run = lifecycle.current()
    if run is None or domain not in run.agents:
        return build_agent(domain, runtime)
    agent = run.agents[domain]
    if agent.domain.runtime is runtime:
        return agent
    # Keep registered readers, compiled custom rules and active stage state.
    from copy import copy
    bound = copy(agent)
    bound.domain = Benchmark(domain, runtime, agent.config)
    bound.manifest = dict(agent.manifest, knowledge=bound.domain.manifest(agent.config["profile"]))
    run.agents[domain] = bound
    return bound


def runtime_policy(fn):
    """A runtime may outlive the command that built it. Keep its original profile."""
    @wraps(fn)
    def invoke(runtime, *args, **kwargs):
        context = kwargs.get("context", args[-1] if args else None)
        if callable(getattr(context, "get", lambda k: None)("safety_audit")):
            # Explicit episodes already have a selected agent and their own audit.
            return fn(runtime, *args, **kwargs)
        # Domain views can provide only a compiled graph and a rule revision.
        # The low-level binder still creates the episode in the active scope.
        if not hasattr(type(runtime), "embodied_agents"):
            return fn(runtime, *args, **kwargs)
        owners = runtime.embodied_agents
        run = lifecycle.current()
        if run is None:
            with lifecycle.Run(owners).scope():
                return fn(runtime, *args, **kwargs)
        for domain, agent in owners.items():
            if (domain in run.agents and agent.config["profile"] == "safety-integrated"
                    and not integrated(domain)):
                raise ValueError(f"Cannot use a weaker {domain} safety profile")
        return fn(runtime, *args, **kwargs)
    return invoke


def application(*domains, **options):
    return lifecycle.Run({name: build_agent(name, **options) for name in domains})


@lru_cache(maxsize=2)
def _default(name):
    return build_agent(name)


def integrated(name):
    run = lifecycle.current()
    return bool(run and name in run.agents and run.agents[name].config["profile"] == "safety-integrated")


def require_world(name):
    if integrated(name):
        raise ValueError(f"{name} integrated safety requires world-aware decoding")


def reuse_bound(name, policy, context):
    """Preserve outer restrictions, refusing a stripped or downgraded policy."""
    from domiknows.embodiedAgent.planning import bind_profile
    get = getattr(context, "get", lambda k, default=None: getattr(context, k, default))
    owner = episode_for(policy)
    inner = policy
    seen = set()
    while inner is not None and id(inner) not in seen and not isinstance(inner, SafetyDFA):
        seen.add(id(inner))
        inner = getattr(inner, "base_dfa", None)
    if isinstance(inner, SafetyDFA):
        if get("safety_profile", "safety-integrated") != "safety-integrated":
            raise ValueError("A bound safety policy cannot change its profile")
        if get("safety_audit", inner.audit) is not inner.audit:
            raise ValueError("A bound safety policy cannot change its episode")
        return policy
    if owner is not None and owner.config["profile"] == "safety-integrated":
        raise ValueError("A bound policy lost its safety monitor")
    require_world(name)
    return bind_profile(policy, context)


def bind_native(name, policy, vocabulary, world, context):
    """Adapt a freshly compiled, request-specific policy without compiling it again."""
    from domiknows.embodiedAgent.planning import bind_profile
    get = getattr(context, "get", lambda k, default=None: getattr(context, k, default))
    if get("safety_audit") is not None:
        if integrated(name) and get("safety_profile") != "safety-integrated":
            require_world(name)
        return bind_profile(policy, context)
    run = lifecycle.current()
    agent = run.agents[name] if run and name in run.agents else _default(name)
    if get("safety_profile", agent.config["profile"]) != agent.config["profile"]:
        raise ValueError("Select the safety profile on the agent before binding")
    observation = policy.adapter.executor.context if name == "eai" else policy.research_context
    observation = dict(observation)
    # Only declared observations supplement the public planner context.
    for field in [*agent.config.get("predicates", ()),
                  *(field.split(".")[0] for _, field in agent.readers.values())]:
        observation[field] = get(field, observation.get(field))
    episode = agent.episode(observation, native_policy=policy, vocabulary=vocabulary, world=world,
                            evidence=get("safety_evidence"), scene_hash=get("scene_hash"))
    return episode.policy


def native_stage(name, *domains, models=None):
    """Give calls from notebooks and legacy programs the same scope as CLI calls."""
    def decorate(fn):
        invoke = lifecycle.stage(name, *domains, models=models)(fn)
        @wraps(fn)
        def wrapper(*args, **kwargs):
            if lifecycle.current() is not None:
                return invoke(*args, **kwargs)
            owner = args[0] if args else None
            agent = getattr(owner, "embodied_agent", None)
            runtime = getattr(owner, "joint_runtime", None) or getattr(owner, "runtime", None)
            owners = getattr(runtime, "embodied_agents", None)
            if agent is not None:
                owners = {agent.config["extends"]: agent}
            run = lifecycle.Run(owners) if isinstance(owners, dict) and owners else application(*domains)
            with run.scope():
                return invoke(*args, **kwargs)
        return wrapper
    return decorate


def train_program_stage(name, domain, program, *args, **kwargs):
    def train():
        return program.train(*args, **kwargs)
    run = lifecycle.current()
    if run is None:
        with application(domain).scope() as run:
            return run.perform(name, train, domains=(domain,), model=getattr(program, "model", None))
    return run.perform(name, train, domains=(domain,), model=getattr(program, "model", None))


def run_output(path):
    """Keep checkout-level run outputs in test_regr/runs, including legacy paths."""
    target = Path(path).resolve()
    tests = Path(__file__).resolve().parent
    root = tests.parent
    if not target.is_relative_to(root) or target.is_relative_to(tests):
        return target
    relative = target.relative_to(root)
    if relative.parts and relative.parts[0] == "runs":
        relative = Path(*relative.parts[1:])
    return tests / "runs" / relative


def configure(args, commands):
    if getattr(args, "command", None) in {
        "train-controller", "train-planner", "train-agent", "diagnose-controller",
    }:
        args.output = str(run_output(args.output))
    run = lifecycle.current()
    if run is None:
        return
    explicit = {arg.split("=")[0] for arg in commands}
    updates = {}
    for domain, agent in run.agents.items():
        if integrated(domain) and (getattr(args, "no_dfa_official", False)
                or getattr(args, "stage2_vlabench_dfa", "") == "grammar"
                or getattr(args, "stage2_dfa", "on") == "off"
                or getattr(args, "use_llm", False)
                or getattr(args, "generation_constraints", "always") != "always"
                or getattr(args, "ce_only", False)):
            require_world(domain)
        for stage in agent.stages:
            rl = stage["name"] == "reinforcement"
            for key in ("epochs", "lr"):
                if key not in stage:
                    continue
                if key == "epochs":
                    choices = ("stage2_epochs", "rl_epochs") if rl else ("stage1_epochs", "sft_epochs", "epochs")
                else:
                    choices = ("stage2_lr", "rl_lr", "rl_learning_rate", "planner_learning_rate") if rl else (
                        "stage1_lr", "lr", "learning_rate", "planner_learning_rate")
                dest = next((k for k in choices if hasattr(args, k)), None)
                if dest and "--" + dest.replace("_", "-") not in explicit:
                    if dest in updates and updates[dest] != stage[key]:
                        raise ValueError(f"Conflicting agent settings for {dest}")
                    updates[dest] = stage[key]
    vars(args).update(updates)


def agent_arguments(parser):
    group = parser.add_argument_group("embodied agent")
    group.add_argument("--agent-config", type=Path, default=DEFAULTS, help="directory with domain YAML files")
    group.add_argument("--safety-profile", choices=PROFILES, help="override the configured safety profile")


def command(domains, argv, handler):
    import argparse
    import sys
    commands = list(sys.argv[1:] if argv is None else argv)
    if commands and commands[0] == "agent-replay":
        from test_regr.JointEmbodiedAgentInterface.utils.framework_replay import main
        return main(commands[1:], mode="joint" if len(domains) > 1 else "standalone",
                    domain=domains[0] if len(domains) == 1 else None)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    agent_arguments(parser)
    options, rest = parser.parse_known_args(commands)
    if domains == ("eai",) and any(x.split("=")[0] == "--vlabench-aux-planning-dir" for x in rest):
        domains = ("eai", "vlabench")
    with application(*domains, directory=options.agent_config, profile=options.safety_profile).scope():
        return handler(rest)


def rollout_guard(name):
    from domiknows.embodiedAgent.motion import SimulatorDispatch
    from domiknows.embodiedAgent.recovery import Recovery
    run = lifecycle.current()
    agent = run.agents[name] if run and name in run.agents else _default(name)
    return (SimulatorDispatch(integrated=agent.config["profile"] == "safety-integrated"),
            Recovery(**agent.config.get("recovery", {})))


def authorize_rollout(policy, plan, entities, env, dispatch):
    """Simulation has its own controller, but uses the episode's dispatch checks."""
    from test_regr.VLABenchAgentInterface.plan_codec import plan_to_tokens
    episode = episode_for(policy)
    if episode is None:
        return Verdict(False, "missing_episode")
    vocabulary = episode.domain.vocabulary
    tokens = plan_to_tokens(plan, entities, world=episode.domain.world)
    labels = tuple(vocabulary.label_for_token(t) for t in tokens)
    if not accepts(policy, labels):
        return Verdict(False, "domain")
    verdict = episode.authorize(labels)
    if not verdict.accepted:
        return verdict
    from test_regr.JointEmbodiedAgentInterface.transfer.safety.worker import ControllerMonitor, native
    if tuple(sorted(env.task.entities)) != tuple(episode.context["entity_table"]):
        return Verdict(False, "entity_table")
    if not episode.evidence.scene_hash or episode.evidence.scene_hash != native.fingerprint(env):
        return Verdict(False, "scene_evidence")
    dispatch.monitor = ControllerMonitor(env, plan, episode.evidence, episode.dispatch_audit)
    return verdict
