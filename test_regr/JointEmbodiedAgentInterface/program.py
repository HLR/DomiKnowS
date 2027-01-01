"""Alternating supervised and reinforcement programs over the joint graph."""

from __future__ import annotations

from test_regr import embodied_runtime as agents
import math
import random
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch

from domiknows.generation.latent.losses import GenerationLossWeights, compute_generation_training_loss
from domiknows.generation.dfa.productive import DFACompletionBounds, SemanticSearchLimitExceeded
from domiknows.generation.learners.common.losses import (
    allowed_label_sets, allowed_log_mass, allowed_mass_loss, masked_cross_entropy,
)
from domiknows.program import SolverPOIProgram
from domiknows.program.lossprogram import PrimalDualProgram, _project_cmodel_lambdas, reverse_sign_grad
from domiknows.program.model.pytorch import SolverModel
from domiknows.program.gradient_manager import GradientConflictManager
from domiknows.program.metric import MacroAverageTracker
from domiknows.reinforcement.reinforcement_program import ReinforcementProgram

from test_regr.VLABenchAgentInterface.simulation.controller import controller_loss
from test_regr.VLABenchAgentInterface.generation_runtime import ObservationPlanGrammar
from test_regr.VLABenchAgentInterface.semantics import entity_mapping
from test_regr.VLABenchAgentInterface.simulation.program import (
    EOSMaskedCrossEntropyLoss,
    VLABenchHierarchicalReinforcementProgram,
    attach_planner_sensors,
)

from .models import JointQwenVLPlanner, FreeDecoding
from .world_graph import JointDomainRuntime
from .utils.stage2_training import SharedUpdateEvidence, validate_shared_optimizer
from .utils import observed_eai


@dataclass(frozen=True)
class DomainUpdate:
    domain: str
    planner_loss: float
    controller_loss: float = 0.0
    reward: float | None = None


@dataclass(frozen=True)
class DFALossConfig:
    """Stage 1 DFA loss: cross entropy under the DFA mask, plus the primal-dual constraint loss of the generation graph.

    ``masked_ce_domains`` lists the domains trained on the distribution a DFA-masked decoder samples from: the softmax
    is restricted to the labels the DFA allows at each teacher-forced step (a step whose target the DFA disallows keeps
    the full softmax and is counted). Other domains keep plain cross entropy. The allowed-mass term (``mass_weight``)
    is off by default. With masked CE it teaches the unmasked distribution to
    suppress forbidden labels; at weight 1 their sum equals full CE for allowed
    targets. With full CE it reweights an existing signal. ``pmd_weight`` is the primal-dual program's ``beta``; the
    multipliers take an ascent step every ``dual_every`` rounds after ``dual_warmup`` rounds, as in
    ``PrimalDualProgram.train``.
    """

    masked_ce_domains: tuple[str, ...] = ("vlabench",)
    mass_weight: float = 0.0
    pmd_weight: float = 1.0
    dual_lr: float = 0.05
    dual_warmup: int = 10
    dual_every: int = 10
    mass_steps: int | None = 12  # score at most this many random steps per item (the DFA walk is the cost)
    compile_lc: bool = True  # evaluate the constraint loss with the compiled (batched) formula protocol
    domains: tuple[str, ...] = ("eai", "vlabench")  # domains trained on the DFA loss
    # Domains whose allowed set also requires a reachable completion. The search for one costs seconds per EAI item
    # (up to 26 s), so EAI scores the labels valid at each step only (hundreds of times cheaper, same loss on most items).
    lookahead_domains: tuple[str, ...] = ("vlabench",)
    pmd_domains: tuple[str, ...] = ("vlabench",)  # of those, the domains that get the primal-dual constraint loss


def _attach_order_edges(bundle) -> Any:
    """Give the generation graph its ``is_before`` edges (once), so its ordered EOS constraints have groundings."""
    from domiknows.sensor.pytorch.relation_sensors import CompositionCandidateSensor

    if not getattr(bundle.is_before_rel, "_order_edges_attached", False):
        bundle.is_before_rel._order_edges_attached = True
        bundle.is_before_rel[bundle.first_token.reversed, bundle.second_token.reversed] = CompositionCandidateSensor(
            relations=(bundle.first_token.reversed, bundle.second_token.reversed),
            forward=lambda *_args, arg1, arg2: arg1.getAttribute("position") < arg2.getAttribute("position"),
        )
    return bundle.is_before_rel


def _emit_progress(message: str) -> None:
    """Write progress that remains visible when stdout/stderr are redirected."""

    print(f"[joint-training] {message}", file=sys.stderr, flush=True)


class _TrainingProgress:
    def __init__(
        self,
        label: str,
        total: int,
        *,
        initial: int = 0,
        interval_seconds: float = 30.0,
    ):
        self.label = label
        self.total = max(0, int(total))
        self.initial = min(max(0, int(initial)), self.total)
        self.interval_seconds = max(0.0, float(interval_seconds))
        self.started = self.last_report = time.monotonic()
        _emit_progress(f"{self.label}: {self.initial}/{self.total} started")

    def update(self, completed: int, **metrics: float) -> None:
        now = time.monotonic()
        completed = int(completed)
        if completed < self.total and completed != 1 and now - self.last_report < self.interval_seconds:
            return
        elapsed = max(now - self.started, 1e-9)
        rate = max(0, completed - self.initial) / elapsed
        remaining = max(0, self.total - completed)
        eta = remaining / rate if rate > 0 else float("inf")
        values = " ".join(f"{key}={value:.4f}" for key, value in metrics.items())
        suffix = f" {values}" if values else ""
        _emit_progress(
            f"{self.label}: {completed}/{self.total} "
            f"elapsed={elapsed / 60.0:.1f}m eta={eta / 60.0:.1f}m{suffix}"
        )
        self.last_report = now


def _context(item: Mapping[str, Any], domain: str) -> Mapping[str, Any]:
    from .utils.planner_context import planner_context
    return planner_context(domain, item)


def _labels(item: Mapping[str, Any], domain: str) -> torch.Tensor:
    key = "target_action_labels" if domain == "eai" else "target_plan_labels"
    if key not in item:
        raise KeyError(f"{domain} supervised item is missing {key!r}")
    return torch.as_tensor(item[key], dtype=torch.long)


def _cycle(values: Sequence[Any]):
    while True:
        order = list(values)
        random.shuffle(order)
        yield from order


def _runtime_adapter(runtime: JointDomainRuntime, domain: str):
    if domain == "eai":
        return SimpleNamespace(
            vocabulary=runtime.eai_vocabulary,
            generation_graph=runtime.root,
            generation_bundle=runtime.eai_generation,
            dfa=runtime.eai_dfa,
            dfa_for=lambda d, ctx=None: runtime.dfa_for(d, ctx),
            world_bundle=runtime.world.eai,
            max_operations=runtime.max_eai_steps,
            max_tokens=runtime.max_eai_steps,
        )
    return SimpleNamespace(
        vocabulary=runtime.vlabench_vocabulary,
        generation_graph=runtime.root,
        generation_bundle=runtime.vlabench_generation,
        dfa=runtime.vlabench_dfa,
        dfa_for=lambda d, ctx=None: runtime.dfa_for(d, ctx),
        world_bundle=runtime.world.vlabench,
        max_operations=runtime.max_vlabench_operations,
        max_tokens=runtime.max_vlabench_operations * 5 + 1,
    )


class _ActiveDomainEOSLoss(torch.nn.Module):
    def __init__(self, runtime: JointDomainRuntime):
        super().__init__()
        self.runtime = runtime

    def forward(self, input, target, *args, **kwargs):
        domain = self.runtime.active_domain or "eai"
        vocabulary = (
            self.runtime.eai_vocabulary if domain == "eai"
            else self.runtime.vlabench_vocabulary
        )
        return EOSMaskedCrossEntropyLoss(vocabulary.eos_label)(input, target, *args, **kwargs)


class JointSolverPOIProgram(SolverPOIProgram):
    """One SolverPOI lifecycle with both sensor branches attached once."""

    def __init__(
        self,
        runtime: JointDomainRuntime,
        planner: JointQwenVLPlanner,
        *,
        planner_optimizer: torch.optim.Optimizer,
        controller: torch.nn.Module | None = None,
        controller_optimizer: torch.optim.Optimizer | None = None,
        device: str | torch.device = "cpu",
        eai_loss_weight: float = 3.0,
        dfa_loss: DFALossConfig | None = None,
    ):
        eai_view = planner.for_domain("eai")
        vlabench_view = planner.for_domain("vlabench")
        poi = []
        for domain, view in (("eai", eai_view), ("vlabench", vlabench_view)):
            poi.extend(attach_planner_sensors(_runtime_adapter(runtime, domain), view, device=device))
        # Preserve order while removing repeated relation/property objects.
        poi = list(dict.fromkeys(poi))
        super().__init__(
            runtime.root,
            poi=poi,
            inferTypes=["local/argmax"],
            loss=MacroAverageTracker(_ActiveDomainEOSLoss(runtime)),
            device=device,
            metric={},
        )
        self.runtime = runtime
        self.planner_head = planner
        self.eai_planner = eai_view
        self.vlabench_planner = vlabench_view
        self.planner_optimizer = planner_optimizer
        self.controller = controller
        self.controller_optimizer = controller_optimizer
        self.gradient_manager = GradientConflictManager(self.planner_head, self.planner_optimizer)
        self.round_robin_cursor = 0
        self.eai_loss_weight = float(eai_loss_weight)
        self.dfa_loss = dfa_loss
        self.pmd_programs: dict[str, PrimalDualProgram] = {}
        self.dual_optimizers: dict[str, torch.optim.Optimizer] = {}
        self.dfa_loss_rounds = 0
        self.research_projectors = {}
        config=getattr(runtime.vlabench_world,"research_config",None) if hasattr(runtime,"vlabench_world") else None
        if config is None:
            config=getattr(_runtime_adapter(runtime,"vlabench").world_bundle,"research_config",None)
        if getattr(config,"enabled",False):
            planner._research_world=_runtime_adapter(runtime,"vlabench").world_bundle
            from test_regr.VLABenchAgentInterface.research.losses import ProjectedPrimalDual
            self.research_projectors["vlabench"]=ProjectedPrimalDual(device,
                dual_lr=dfa_loss.dual_lr if dfa_loss else .05,
                dual_warmup=dfa_loss.dual_warmup if dfa_loss else 10,
                dual_every=dfa_loss.dual_every if dfa_loss else 10)
            restored=getattr(planner,"_research_restored_training_state",None)
            if restored:
                self.research_projectors["vlabench"].load_state_dict(restored["projector"])
                self.research_projectors["vlabench"].optimizer.load_state_dict(restored["dual_optimizer"])
            planner._research_training_state_provider=lambda:{"projector":self.research_projectors["vlabench"].state_dict(),
                "dual_optimizer":self.research_projectors["vlabench"].optimizer.state_dict()}
        if dfa_loss is not None:
            planner.capture_logits = True
            for domain, graph, view in (
                ("eai", runtime.eai_generation_graph, eai_view),
                ("vlabench", runtime.vlabench_generation_graph, vlabench_view),
            ):
                if domain not in dfa_loss.domains or domain not in dfa_loss.pmd_domains:
                    continue  # no DataNode graph is built for a domain without the constraint loss
                adapter = _runtime_adapter(runtime, domain)
                program = PrimalDualProgram(
                    graph, SolverModel,
                    poi=[*attach_planner_sensors(adapter, view, device=device),
                         _attach_order_edges(adapter.generation_bundle)],
                    inferTypes=["local/argmax"], loss=MacroAverageTracker(_ActiveDomainEOSLoss(runtime)),
                    beta=dfa_loss.pmd_weight, device=device, metric={}, tnorm="P", counting_tnorm="P",
                    compile_lc=dfa_loss.compile_lc,
                )
                self.pmd_programs[domain] = program
                params = list(program.cmodel.parameters())
                if params:
                    self.dual_optimizers[domain] = torch.optim.Adam(params, lr=dfa_loss.dual_lr)

    def _domain_loss(self, domain: str, item: Mapping[str, Any]) -> tuple[torch.Tensor, dict[str, float]]:
        """Planner loss of one item; with ``dfa_loss`` the CE is combined with the DFA terms in one forward."""
        context = _context(item, domain)
        if domain=="vlabench" and getattr(self,"research_projectors",{}):
            from test_regr.VLABenchAgentInterface.research.runtime import admission
            decision=admission(context,_runtime_adapter(self.runtime,domain).world_bundle)
            if decision.accepted:
                from test_regr.VLABenchAgentInterface.research.runtime import blocked_admission,Admission
                try:
                    policy=self.runtime.dfa_for(domain,context)
                    if not policy.allowed_tokens(policy.start_state,remaining_steps=_runtime_adapter(self.runtime,domain).max_tokens):
                        decision=blocked_admission(context,_runtime_adapter(self.runtime,domain).world_bundle)
                except SemanticSearchLimitExceeded:decision=Admission("budget_exhausted")
            if not decision.accepted:
                parameter=next(p for p in self.planner_head.parameters() if p.requires_grad)
                return parameter.reshape(-1)[:1].sum()*0,{"blocked_samples":1.,"admission":decision.status}
        labels = _labels(item, domain).cpu()
        if self.dfa_loss is None or domain not in self.dfa_loss.domains:
            return self.planner_head.supervised_loss(domain, context=context, target_labels=labels), {}
        keep = ((labels == int(self.planner_head.vocabulary(domain).eos_label)).cumsum(dim=-1) <= 1)
        program = self.pmd_programs.get(domain)
        if program is not None:
            data = {"planner_context": context, "token_positions": torch.arange(labels.numel()),
                    "target_plan_labels": labels.to(self.planner_head.device)}
            # One planner forward: the program builds the DataNode graph for the primal-dual constraint loss and
            # the planner leaves its logits behind; the cross entropy is the same as ``supervised_loss``.
            _model_loss, _metric, _node, builder = program.model(data)
            pmd, *_ = program.cmodel(builder)
            logits = self.planner_head.last_logits
        else:
            logits = self.planner_head.sequence_logits(
                domain, context, self.planner_head.shift_right(domain, labels, device="cpu")).squeeze(0)
            pmd = logits.new_zeros(())
        dfa = self.runtime.dfa_for(domain, {**dict(item), **dict(context)})
        kept = int(keep.sum())
        path = labels[:kept]
        targets = path.to(logits.device)
        kept_logits = logits[:kept]
        cap = self.dfa_loss.mass_steps
        # The masked cross entropy needs every step's set; a mass term alone is scored on a random subset.
        masked = domain in self.dfa_loss.masked_ce_domains
        steps = None if masked or not cap or kept <= cap else sorted(random.sample(range(kept), cap))
        try:
            sets = allowed_label_sets(dfa, path, self.planner_head.vocabulary(domain).label_count, score_steps=steps,
                                      lookahead=domain in self.dfa_loss.lookahead_domains,
                                      max_steps=_runtime_adapter(self.runtime, domain).max_tokens)
        except SemanticSearchLimitExceeded:
            if domain not in getattr(self,"research_projectors",{}):raise
            return kept_logits.sum()*0,{"blocked_samples":1.,"admission":"budget_exhausted"}
        if domain in getattr(self,"research_projectors",{}):
            if any(step not in sets for step in (steps if steps is not None else range(len(targets)))):
                return kept_logits.sum()*0,{"blocked_samples":1.,"admission":"needs_observation"}
            if self.dfa_loss.pmd_weight>0 and domain in self.dfa_loss.pmd_domains:
                pmd=pmd+self.research_projectors[domain](kept_logits,sets)
        misses = 0
        if masked:
            ce, misses = masked_cross_entropy(kept_logits, targets, sets)
        else:
            ce = torch.nn.functional.cross_entropy(kept_logits, targets)
        from domiknows.embodiedAgent.guidance import margin_loss
        ce = ce + margin_loss(kept_logits, targets, sets)
        log_mass = allowed_log_mass(torch.log_softmax(kept_logits.float(), dim=-1), sets)
        mass = -log_mass.mean() if log_mass.numel() else ce.new_zeros(())
        breakdown = compute_generation_training_loss(
            supervised_loss=ce, pmd_loss=pmd, allowed_mass_loss_value=mass,
            weights=GenerationLossWeights(supervised=1.0, pmd=self.dfa_loss.pmd_weight,
                                          allowed_mass=(0. if domain=="vlabench" and getattr(self,"research_projectors",{})
                                              and __import__("test_regr.VLABenchAgentInterface.research.config",fromlist=["default_loss_mode"]).default_loss_mode()=="masked-ce"
                                              else self.dfa_loss.mass_weight)),
        )
        self._dual_grads(domain, pmd)
        terms = {k: v for k, v in breakdown.as_float_dict().items() if k != "total_loss"}
        terms["masked_ce_misses"] = misses / max(1, len(sets))  # share of scored steps whose target the DFA disallows
        return breakdown.total, terms

    @torch.no_grad()
    def dfa_mass_report(self, eai_items: Sequence[Mapping[str, Any]], vlabench_items: Sequence[Mapping[str, Any]],
                        *, limit: int = 20, steps: int = 12) -> dict[str, float | None]:
        """How much probability the unmasked planner puts on DFA-valid labels (the quantity the DFA loss raises).

        Per domain: the geometric mean over ``limit`` items of the probability on labels valid at the teacher-forced
        step, scored at up to ``steps`` evenly spaced steps per item with one-step validity. 1.0 means the planner
        needs no mask there. It is measured the same way whether or not the DFA loss was used in training.
        """
        was_training = self.planner_head.training
        self.planner_head.eval()
        report: dict[str, float | None] = {}
        try:
            for domain, items in (("eai", eai_items), ("vlabench", vlabench_items)):
                values = []
                for item in list(items)[:limit]:
                    context = _context(item, domain)
                    labels = _labels(item, domain).to(self.planner_head.device)
                    with self.runtime.domain_scope(domain):
                        logits = self.planner_head.sequence_logits(
                            domain, context, self.planner_head.shift_right(domain, labels)).squeeze(0)
                        dfa = self.runtime.dfa_for(domain, {**dict(item), **dict(context)})
                    eos = int(self.planner_head.vocabulary(domain).eos_label)
                    keep = (labels == eos).cumsum(dim=-1) <= 1
                    kept = int(keep.sum())
                    picks = sorted({round(i * (kept - 1) / max(1, steps - 1)) for i in range(min(steps, kept))})
                    loss = allowed_mass_loss(torch.softmax(logits[keep].float(), dim=-1), dfa, path=labels[keep],
                                             score_steps=picks, lookahead=False)
                    values.append(math.exp(-float(loss)))
                report[domain] = sum(values) / len(values) if values else None
        finally:
            self.planner_head.train(was_training)
        return report

    def _dual_grads(self, domain: str, pmd: torch.Tensor) -> None:
        optimizer = self.dual_optimizers.get(domain)
        if optimizer is None or not pmd.requires_grad:
            return
        params = [p for group in optimizer.param_groups for p in group["params"]]
        grads = torch.autograd.grad(pmd, params, retain_graph=True, allow_unused=True)
        for param, grad in zip(params, grads):
            if grad is not None:
                param.grad = grad if param.grad is None else param.grad + grad

    @torch.no_grad()
    def validation_losses(self, eai, vlabench):
        from domiknows.embodiedAgent.selection import validation_ce
        head = self.planner_head
        training = head.training
        results = {}
        try:
            head.eval()
            for domain, items in (("eai", eai), ("vlabench", vlabench)):
                values = []
                with self.runtime.domain_scope(domain):
                    for item in items:
                        labels = _labels(item, domain).cpu()
                        logits = head.sequence_logits(domain, _context(item, domain),
                                                      head.shift_right(domain, labels, device="cpu"))
                        values.append(float(validation_ce(logits, labels, head.vocabulary(domain).eos_label)))
                if values:
                    results[domain] = sum(values) / len(values)
        finally:
            head.train(training)
        return results

    def _dual_step(self) -> None:
        """Gradient ascent on the multipliers (sign-reversed gradients), on the ``PrimalDualProgram`` schedule."""
        for projector in getattr(self,"research_projectors",{}).values():
            projector.step_dual()
        self.dfa_loss_rounds += 1
        cfg = self.dfa_loss
        if cfg is None or self.dfa_loss_rounds <= cfg.dual_warmup or self.dfa_loss_rounds % cfg.dual_every:
            return
        for domain, optimizer in self.dual_optimizers.items():
            params = [p for group in optimizer.param_groups for p in group["params"]]
            reverse_sign_grad(params)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            _project_cmodel_lambdas(self.pmd_programs[domain].cmodel)

    def _planner_step(self, domain: str, item: Mapping[str, Any]) -> float:
        # Validation routes through the same shared object and may leave it in
        # eval mode.  Prefix-level activation checkpointing is enabled only
        # during training, so restore the lifecycle explicitly before every
        # optimizer-bearing planner turn.
        self.planner_head.train()
        with self.runtime.domain_scope(domain, parameter_policy="freeze_inactive"):
            loss, _terms = self._domain_loss(domain, item)
            if _terms.get("blocked_samples"):
                return 0.0
            self.planner_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.planner_head.parameters(), 1.0)
            self.planner_optimizer.step()
            self._dual_step()
            return float(loss.detach())

    @agents.native_stage("supervised", "eai", "vlabench")
    def train_eai_warmup(
        self,
        eai_examples: Sequence[Mapping[str, Any]],
        *,
        steps: int = 350,
    ) -> dict[str, float]:
        """Run pure EAI supervised training steps before alternating multi-domain rounds."""
        steps = int(steps)
        if steps <= 0:
            return {"loss": 0.0, "steps": 0}
        if not eai_examples:
            raise ValueError("eai_examples cannot be empty for warmup")
        stream = _cycle(eai_examples)
        total = 0.0
        progress = _TrainingProgress("EAI warm-up", steps)
        for index in range(steps):
            item = next(stream)
            loss = self._planner_step("eai", item)
            total += loss
            progress.update(index + 1, eai_warmup_loss=total / (index + 1))
        return {"loss": total / steps, "steps": steps}

    def _controller_step(self, batch: Mapping[str, torch.Tensor] | None) -> float:
        from domiknows.generation.model_batching import BatchTransfer

        if batch is None or self.controller is None or self.controller_optimizer is None:
            return 0.0
        with self.runtime.domain_scope("vlabench"):
            self.controller.train()
            transfer = BatchTransfer(next(self.controller.parameters()).device)
            controller_inputs = transfer.move(batch["images"], batch["state"], batch["task_index"])
            plan_context = batch.get("plan_context")
            if plan_context is not None:
                controller_inputs += transfer.move(plan_context)
            prediction = self.controller(*controller_inputs)
            target, = transfer.move(batch["actions"])
            loss = controller_loss(
                prediction,
                target,
                state=controller_inputs[1],
                pose_step_scale=getattr(self.controller, "pose_step_scale", None),
                waypoint=getattr(self.controller, "closure_delta", None),
            )[0]
            self.controller_optimizer.zero_grad(set_to_none=True)
            if not bool(torch.isfinite(loss)):
                raise ValueError("controller behavior-cloning loss is non-finite")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                self.controller.parameters(),
                1.0,
                error_if_nonfinite=True,
            )
            self.controller_optimizer.step()
            finite = [torch.isfinite(parameter).all() for parameter in self.controller.parameters()
                      if parameter.requires_grad]
            if finite and not torch.stack(finite).all():
                raise RuntimeError("controller behavior-cloning update produced non-finite parameters")
            return float(loss.detach())

    @agents.native_stage("controller", "eai", "vlabench")
    def train_controller_warmup(
        self,
        controller_loader: Iterable[Mapping[str, torch.Tensor]],
        *,
        steps: int,
    ) -> dict[str, float]:
        """Run controller-only BC before online reinforcement learning."""

        steps = int(steps)
        if steps < 0:
            raise ValueError("controller warm-up steps cannot be negative")
        if steps == 0:
            return {"loss": 0.0, "steps": 0}
        stream = iter(controller_loader)
        total = 0.0
        progress = _TrainingProgress("Controller BC warm-up", steps)
        for index in range(steps):
            try:
                batch = next(stream)
            except StopIteration:
                stream = iter(controller_loader)
                batch = next(stream)
            total += self._controller_step(batch)
            progress.update(index + 1, controller_bc_loss=total / (index + 1))
        return {"loss": total / steps, "steps": steps}

    @agents.native_stage("supervised", "eai", "vlabench")
    def train_round(
        self,
        eai_item: Mapping[str, Any],
        vlabench_item: Mapping[str, Any],
        *,
        controller_batch: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[DomainUpdate, DomainUpdate]:
        """Apply one conflict-projected, equal-domain planner update.

        The old implementation stepped the shared Qwen/LoRA once for EAI and
        then again for VLABench.  That made update order a hidden domain
        weight: the second step could immediately undo the first.  PCGrad
        projects only genuinely conflicting shared gradients and performs one
        optimizer step for the pair. Domain-only decoder parameters retain
        their own gradients.
        """

        self.planner_head.train()
        self.gradient_manager.begin_step()

        with self.runtime.domain_scope("eai", parameter_policy="freeze_inactive"):
            eai_tensor, eai_terms = self._domain_loss("eai", eai_item)
            scaled_eai = eai_tensor * self.eai_loss_weight if self.eai_loss_weight != 1.0 else eai_tensor
            self.gradient_manager.capture("eai", scaled_eai)

        with self.runtime.domain_scope("vlabench", parameter_policy="freeze_inactive"):
            vlabench_tensor, vlabench_terms = self._domain_loss("vlabench", vlabench_item)
            self.gradient_manager.capture("vlabench", vlabench_tensor)

        self.gradient_manager.step(self.planner_optimizer, method="pcgrad", clip_grad_norm=1.0)
        self._dual_step()
        self.last_dfa_terms = {"eai": eai_terms, "vlabench": vlabench_terms}
        eai_loss = float(eai_tensor.detach())
        vlabench_loss = float(vlabench_tensor.detach())
        bc_loss = self._controller_step(controller_batch)
        self.round_robin_cursor += 1
        return (
            DomainUpdate("eai", eai_loss),
            DomainUpdate("vlabench", vlabench_loss, controller_loss=bc_loss),
        )

    @agents.native_stage("supervised", "eai", "vlabench")
    def train_alternating_epoch(
        self,
        eai_examples: Sequence[Mapping[str, Any]],
        vlabench_examples: Sequence[Mapping[str, Any]],
        *,
        controller_loader: Iterable[Mapping[str, torch.Tensor]] | None = None,
        rounds: int | None = None,
    ) -> dict[str, float]:
        if not eai_examples or not vlabench_examples:
            raise ValueError("joint Stage 1 requires non-empty EAI and VLABench loaders")
        # Cover both datasets once; cycle and reshuffle the smaller domain so
        # equal-domain updates do not silently truncate the larger dataset.
        rounds = int(rounds) if rounds is not None else max(len(eai_examples), len(vlabench_examples))
        eai_stream, vlabench_stream = _cycle(eai_examples), _cycle(vlabench_examples)
        controller_stream = iter(controller_loader) if controller_loader is not None else None
        totals = {"eai_loss": 0.0, "vlabench_loss": 0.0, "controller_bc_loss": 0.0}
        if self.dfa_loss is not None:
            totals |= {f"{d}_{t}": 0.0 for d in self.dfa_loss.domains for t in ("allowed_mass_loss", "constraint_loss")}
        progress = _TrainingProgress("Stage 1 rounds", rounds)
        for round_index in range(rounds):
            batch = None
            if controller_stream is not None:
                try:
                    batch = next(controller_stream)
                except StopIteration:
                    controller_stream = iter(controller_loader)
                    batch = next(controller_stream)
            eai, vlabench = self.train_round(next(eai_stream), next(vlabench_stream), controller_batch=batch)
            totals["eai_loss"] += eai.planner_loss
            totals["vlabench_loss"] += vlabench.planner_loss
            totals["controller_bc_loss"] += vlabench.controller_loss
            dfa_terms = {}
            if self.dfa_loss is not None:
                for domain, terms in self.last_dfa_terms.items():
                    for term in ("allowed_mass_loss", "constraint_loss") if terms else ():
                        totals[f"{domain}_{term}"] += terms[term]
            completed = round_index + 1
            if self.dfa_loss is not None:
                dfa_terms = {"vla_mass": totals["vlabench_allowed_mass_loss"] / completed,
                             "vla_pmd": totals["vlabench_constraint_loss"] / completed}
            progress.update(
                completed,
                eai_loss=totals["eai_loss"] / completed,
                vlabench_loss=totals["vlabench_loss"] / completed,
                controller_bc_loss=totals["controller_bc_loss"] / completed,
                **dfa_terms,
            )
        return {key: value / max(1, rounds) for key, value in totals.items()} | {"rounds": rounds}


class JointReinforcementProgram(VLABenchHierarchicalReinforcementProgram):
    """Alternating EAI REINFORCE and VLABench planner/PPO optimization.

    EAI and VLABench rewards are intentionally stored and reported separately.
    No reward scalar crosses the domain boundary. New runs train already-learnable
    shared parameters (normally LoRA) and freeze the inactive domain head.
    Explicit freeze_shared remains available for historical ablations.
    """

    def __init__(
        self,
        runtime: JointDomainRuntime,
        planner: JointQwenVLPlanner,
        controller: torch.nn.Module,
        *,
        planner_optimizer: torch.optim.Optimizer,
        controller_optimizer: torch.optim.Optimizer,
        env_factory,
        eai_supervised_examples: Sequence[Mapping[str, Any]] = (),
        vlabench_supervised_examples: Sequence[Any] = (),
        controller_anchor_loader=None,
        eai_num_samples: int = 8,
        eai_supervised_weight: float = 0.5,
        eai_reward_protocol: str = observed_eai.LEGACY,
        planner_kl_weight: float = 0.0,
        planner_reward_policy: str = "dense",
        planner_reference_state=None,
        reference_replay_per_update: int = 0,
        reference_replay_cursors=None,
        dfa_enabled: bool = True,
        vlabench_grammar_only: bool = False,
        parameter_policy: str | None = "freeze_inactive",
        device: str | torch.device = "cpu",
        **kwargs,
    ):
        self.joint_runtime = runtime
        self.joint_planner = planner
        self.eai_dfa_enabled = bool(dfa_enabled)
        self.planner_dfa_enabled = bool(dfa_enabled or vlabench_grammar_only)
        planner.free_decoding = not self.eai_dfa_enabled
        self._vlabench_grammar = None
        if vlabench_grammar_only:
            grammar = runtime.vlabench_dfa
            completion_bound = DFACompletionBounds.from_dfa(grammar)

            @lru_cache(maxsize=16)
            def grammar_for_observation(entity_ids):
                return ObservationPlanGrammar(grammar, runtime.vlabench_vocabulary, entity_ids,
                                              completion_bound=completion_bound)

            self._vlabench_grammar = grammar_for_observation
        planner.free_decoding_min_steps = 0
        self.eai_planner = planner.for_domain("eai")
        self.vlabench_planner = planner.for_domain("vlabench")
        self.eai_supervised_examples = tuple(eai_supervised_examples)
        self.eai_num_samples = int(eai_num_samples)
        self.eai_supervised_weight = float(eai_supervised_weight)
        if eai_reward_protocol not in (observed_eai.OBSERVED, observed_eai.LEGACY):
            raise ValueError("unknown EAI reward protocol")
        self.eai_reward_protocol = eai_reward_protocol
        self.parameter_policy = parameter_policy
        self.reference_replay_per_update = int(reference_replay_per_update)
        if self.reference_replay_per_update < 0 or (self.reference_replay_per_update and not planner_kl_weight):
            raise ValueError("reference replay requires a positive KL weight and nonnegative count")
        self.reference_replay_cursors = dict(reference_replay_cursors or {"eai": 0, "vlabench": 0})
        if (set(self.reference_replay_cursors) != {"eai", "vlabench"}
                or any(type(v) is not int or v < 0 for v in self.reference_replay_cursors.values())):
            raise ValueError("invalid reference replay cursors")
        if self.parameter_policy is None:
            import warnings
            warnings.warn(
                f"Stage 2 JointReinforcementProgram initialized with parameter_policy={self.parameter_policy!r}. "
                "This unscoped policy does not isolate inactive domain heads.",
                UserWarning,
                stacklevel=2,
            )
        self.round_robin_cursor = 0
        kwargs.setdefault("progress_callback", _emit_progress)
        super().__init__(
            _runtime_adapter(runtime, "vlabench"),
            self.vlabench_planner,
            controller,
            planner_optimizer=planner_optimizer,
            controller_optimizer=controller_optimizer,
            env_factory=env_factory,
            supervised_examples=vlabench_supervised_examples,
            controller_anchor_loader=controller_anchor_loader,
            device=device,
            **kwargs,
        )
        # Public identity used by checkpointing and acceptance tests.
        self.planner_head = planner
        # The inherited model owns only the VLABench graph. Coordinate against
        # both domains last, so a child graph cannot misclassify shared LoRA as
        # private and override the requested freeze/unfreeze policy.
        poi = []
        for domain, view in (("eai", self.eai_planner), ("vlabench", self.vlabench_planner)):
            poi.extend(attach_planner_sensors(_runtime_adapter(runtime, domain), view, device=device))
        self.parameter_coordinator = SolverModel(runtime.root, poi=list(dict.fromkeys(poi)), device=device)
        validate_shared_optimizer(planner, planner_optimizer, self.parameter_policy)
        from .utils.policy_reference import FrozenPolicyReference
        self.planner_kl_weight = float(planner_kl_weight)
        self.planner_reward_policy = planner_reward_policy
        if not math.isfinite(self.planner_kl_weight) or self.planner_kl_weight < 0:
            raise ValueError("planner KL weight must be finite and nonnegative")
        if planner_reward_policy not in ("dense", "success-gated"):
            raise ValueError("unknown planner reward policy")
        self.policy_reference = (FrozenPolicyReference(planner, planner_optimizer, state=planner_reference_state)
                                 if self.planner_kl_weight else None)
        self._reference_kls = {domain: [] for domain in ("eai", "vlabench")}
        planner._stage2_regularization_state = {
            "version": 1, "kl_weight": self.planner_kl_weight,
            "reward_policy": self.planner_reward_policy,
            "reference": self.policy_reference.state_dict() if self.policy_reference else None,
            "replay_per_update": self.reference_replay_per_update,
            "replay_cursors": self.reference_replay_cursors,
        }

    def _reference_retention_update(self, domain):
        from .utils.policy_reference import balanced_reference_example
        examples = self.eai_supervised_examples if domain == "eai" else self.supervised_examples
        if not self.reference_replay_per_update:
            return 0.0
        total = 0.0
        for _ in range(self.reference_replay_per_update):
            cursor = self.reference_replay_cursors[domain]
            example = balanced_reference_example(examples, cursor)
            goal = None
            if domain == "eai" and self.eai_reward_protocol == observed_eai.OBSERVED:
                context, goal = observed_eai.input_and_goal(example, self.joint_runtime.world.eai)
            else:
                context = _context(example, domain)
            if domain == "vlabench" and not context.get("images"):
                get = example.get if isinstance(example, Mapping) else lambda key, default=(): getattr(example, key, default)
                context["images"] = get("segmented_image_paths", ()) or get("image_paths", ())
            view = self.joint_planner.for_domain(domain)
            prepared = view.prepare_replay_context(context)
            dfa = self._policy_dfa(domain, context)
            limit = self.joint_runtime.max_eai_steps if domain == "eai" else self.runtime.max_tokens
            # These prefixes come from the frozen policy, never target labels.
            with self.policy_reference.activate(self.joint_planner):
                if goal is not None:
                    labels, result = observed_eai.sample(view, context, dfa, goal, self.joint_runtime,
                                                         deterministic=True)
                    if result.get("generation_error"):
                        self.reference_replay_cursors[domain] = cursor + 1
                        continue
                else:
                    labels, _ = view.sample_labels_from_context(context, dfa, max_steps=limit, deterministic=True)
            term = self._regularized_replay_loss(domain, prepared, labels, dfa,
                torch.zeros((), device=self.joint_planner.device), max_steps=limit) / self.reference_replay_per_update
            self._planner_replay_backward(term)
            total += float(term.detach())
            self.reference_replay_cursors[domain] = cursor + 1
        _emit_progress(f"{domain} frozen-policy retention replay observations={self.reference_replay_per_update} "
                       f"cursor={self.reference_replay_cursors[domain]} loss={total:.6g}")
        return total

    def _planner_retention_update(self):
        return self._reference_retention_update("vlabench")

    def _planner_replay_backward(self, loss):
        from .utils.policy_reference import deterministic_policy
        if self.policy_reference is None:
            return super()._planner_replay_backward(loss)
        with deterministic_policy(self.joint_planner):
            loss.backward()

    def _regularized_replay_loss(self, domain, context, labels, dfa, advantage, **stopping):
        from .utils.policy_reference import regularized_policy_replay
        policy_loss, kl = regularized_policy_replay(
            self.joint_planner, self.policy_reference, domain, context, labels, dfa, advantage, **stopping,
        )
        self._reference_kls[domain].append(float(kl.detach()))
        return policy_loss + self.planner_kl_weight * kl

    def _regularization_metrics(self, domain):
        values = self._reference_kls[domain]
        return {"kl_weight": self.planner_kl_weight, "reward_policy": self.planner_reward_policy,
                "reference_fingerprint": self.policy_reference.fingerprint if self.policy_reference else None,
                "reference_kl_sum": sum(values), "reference_kl_trajectories": len(values)}

    def _planner_returns_for_update(self, episode):
        returns = super()._planner_returns_for_update(episode)
        if self.planner_reward_policy == "success-gated" and not (episode.success and episode.valid):
            # Motion progress is useful to the controller, but does not certify
            # the sampled high-level plan. Keep rejection penalties, not positive
            # imitation credit for failed episodes. Never modify controller data.
            return [min(0.0, float(value)) for value in returns]
        return returns

    def _planner_replay_required(self, advantage):
        return self.policy_reference is not None or super()._planner_replay_required(advantage)

    def _planner_replay_loss(self, evidence, advantage):
        if self.policy_reference is None:
            return super()._planner_replay_loss(evidence, advantage)
        stopping = ({"stop_policy": evidence.stop_policy} if evidence.stop_policy is not None
                    else {"max_steps": evidence.max_steps})
        return self._regularized_replay_loss("vlabench", evidence.prepared_context,
                                             evidence.labels, evidence.dfa, advantage, **stopping)

    def _policy_dfa(self, domain, context):
        if domain == "vlabench" and self._vlabench_grammar is not None:
            entities = context.get("entity_table") or context.get("entities") or ()
            agents.require_world(domain)
            return self._vlabench_grammar(frozenset(entity_mapping(entities)))
        enabled = self.eai_dfa_enabled if domain == "eai" else self.planner_dfa_enabled
        if not enabled:
            agents.require_world(domain)
            vocabulary = self.joint_planner.vocabulary(domain)
            return FreeDecoding(vocabulary.label_count, vocabulary.eos_label)
        return self.joint_runtime.dfa_for(domain, context)

    def _dfa_for_entities(self, entities, *, instruction="", task=None, task_context=None):
        if not self.planner_dfa_enabled:
            return self._policy_dfa("vlabench", {})
        return super()._dfa_for_entities(entities, instruction=instruction, task=task, task_context=task_context)

    def _sampling_dfa_for_entities(self, entities, **kwargs):
        if self._vlabench_grammar is not None:
            return self._policy_dfa("vlabench", {"entity_table": entities})
        return super()._sampling_dfa_for_entities(entities, **kwargs)

    def collect_episode(self, descriptor, *, diagnostic=None):
        if getattr(self.joint_runtime, "rule_revision", None) is not None:
            descriptor = self.joint_runtime.bind_rule_context("vlabench", descriptor)
        with self.joint_runtime.domain_scope("vlabench", parameter_policy=self.parameter_policy):
            # The parent implementation invokes methods through planner_head;
            # temporarily expose its non-owning VLABench view.
            planner = self.planner_head
            self.planner_head = self.vlabench_planner
            try:
                if diagnostic is not None:
                    return super().collect_episode(descriptor, diagnostic=diagnostic)
                return super().collect_episode(descriptor)
            finally:
                self.planner_head = planner

    def _planner_anchor(self):
        with self.joint_runtime.domain_scope("vlabench", parameter_policy=self.parameter_policy):
            planner = self.planner_head
            self.planner_head = self.vlabench_planner
            try:
                return super()._planner_anchor()
            finally:
                self.planner_head = planner

    def _eai_anchor(self) -> torch.Tensor:
        if not self.eai_supervised_examples or not self.eai_supervised_weight:
            return torch.zeros((), device=self.joint_planner.device)
        item = random.choice(self.eai_supervised_examples)
        context = (observed_eai.input_and_goal(item, self.joint_runtime.world.eai)[0]
                   if self.eai_reward_protocol == observed_eai.OBSERVED else _context(item, "eai"))
        return self.joint_planner.supervised_loss(
            "eai",
            context=context,
            target_labels=_labels(item, "eai").to(self.joint_planner.device),
        )

    @agents.native_stage("reinforcement", "eai", "vlabench")
    def train_eai_update(self, item: Mapping[str, Any]) -> dict[str, float]:
        self.joint_planner.train()
        self._reference_kls["eai"] = []
        observed = self.eai_reward_protocol == observed_eai.OBSERVED
        if observed:
            context, observed_goal = observed_eai.input_and_goal(item, self.joint_runtime.world.eai)
            if getattr(self.joint_runtime, "rule_revision", None) is not None:
                context = self.joint_runtime.bind_rule_context("eai", context)
        else:
            reward_fn = item.get("reward_function")
            if not callable(reward_fn):
                raise ValueError("legacy EAI reinforcement items require reward_function")
            context = _context(item, "eai")
        with self.joint_runtime.domain_scope("eai", parameter_policy=self.parameter_policy):
            shared_update = SharedUpdateEvidence(self.joint_planner, self.planner_optimizer)
            # The causal sampler consumes the observation mapping; retaining an
            # unused differentiable prompt encoding wastes a full prefill graph.
            encoded_context = context
            prepared_context = self.eai_planner.prepare_replay_context(context)
            samples = []
            errors = []
            policy_dfa = self._policy_dfa("eai", context if observed else item)
            with torch.no_grad():
                for sample_index in range(self.eai_num_samples):
                    sample_start = time.monotonic()
                    _emit_progress(f"EAI sample {sample_index + 1}/{self.eai_num_samples}: generating")
                    if observed:
                        labels, goal = agents.propose(policy_dfa, observed_eai.sample,
                            self.eai_planner, context, policy_dfa, observed_goal,
                            self.joint_runtime, deterministic=False,
                        )
                        reward = float(goal["is_success"])
                    else:
                        labels, _ = agents.propose(policy_dfa, self.eai_planner.sample_labels_from_context,
                            encoded_context, policy_dfa, max_steps=self.joint_runtime.max_eai_steps,
                        )
                        reward = reward_fn(labels, data_item=item, policy=policy_dfa)
                        from test_regr.EmbodiedAgentInterface.reward import evaluate_goal_satisfaction
                        goal = evaluate_goal_satisfaction(
                            labels, item, self.joint_runtime.eai_vocabulary,
                            world_bundle=self.joint_runtime.world.eai, policy=policy_dfa,
                        )
                    if agents.episode_for(policy_dfa) is not None:
                        agents.accepts(policy_dfa, labels)
                    errors.append(goal.get("generation_error"))
                    samples.append((
                        labels,
                        float(torch.as_tensor(reward).float().mean()),
                        float(goal["recall"]),
                        float(goal["is_success"]),
                        policy_dfa,
                    ))
                    _emit_progress(f"EAI sample {sample_index + 1}/{self.eai_num_samples}: labels={len(labels)} "
                                   f"reward={samples[-1][1]:.4f} elapsed={time.monotonic() - sample_start:.1f}s")
            rewards = torch.tensor([s[1] for s in samples], device=self.joint_planner.device, dtype=torch.float32)
            advantages = rewards - rewards.mean()
            self.planner_optimizer.zero_grad(set_to_none=True)
            total_loss = 0.0
            count = max(1, len(samples))
            for i, (labels, _, _, _, policy_dfa) in enumerate(samples):
                if errors[i] is not None:
                    continue
                adv = advantages[i].detach()
                if adv.abs() > 1e-6 or self.policy_reference is not None:
                    _emit_progress(f"EAI replay {i + 1}/{count}: policy gradient")
                    if self.policy_reference is not None:
                        sample_loss = self._regularized_replay_loss(
                            "eai", prepared_context, labels, policy_dfa, adv,
                            max_steps=self.joint_runtime.max_eai_steps) / count
                    else:
                        logprob = self.eai_planner.replay_labels_logprob(
                            prepared_context, labels, policy_dfa,
                            max_steps=self.joint_runtime.max_eai_steps)
                        sample_loss = -(logprob * adv) / count
                    self._planner_replay_backward(sample_loss)
                    total_loss += float(sample_loss.detach())

            total_loss += self._reference_retention_update("eai")

            if self.parameter_policy == "pcgrad_protected_eai":
                rl_grads = []
                for p in self.joint_planner.parameters():
                    if p.grad is not None:
                        rl_grads.append(p.grad.clone())
                        p.grad.zero_()
                    else:
                        rl_grads.append(None)
            
            anchor_loss = self.eai_supervised_weight * self._eai_anchor()
            if anchor_loss.requires_grad:
                anchor_loss.backward()
                total_loss += float(anchor_loss.detach())
                
            if self.parameter_policy == "pcgrad_protected_eai":
                with torch.no_grad():
                    for p, rl_g in zip(self.joint_planner.parameters(), rl_grads):
                        if rl_g is not None and p.grad is not None:
                            anchor_g = p.grad
                            dot = torch.sum(rl_g * anchor_g)
                            if dot < 0:
                                rl_g = rl_g - (dot / (torch.sum(anchor_g * anchor_g) + 1e-8)) * anchor_g
                            p.grad.add_(rl_g)
                        elif rl_g is not None:
                            p.grad = rl_g.clone()
            torch.nn.utils.clip_grad_norm_(self.joint_planner.parameters(), 1.0)
            self.planner_optimizer.step()
            shared_evidence = shared_update.report()
            _emit_progress(f"EAI shared planner update {shared_evidence}")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {
            "loss": float(total_loss),
            "reward": float(rewards.mean()),
            "goal_recall": sum(s[2] for s in samples) / len(samples),
            "success": sum(s[3] for s in samples) / len(samples),
            "samples": len(samples),
            "generation_errors": sum(error is not None for error in errors),
            "unresolved_goal": bool(observed and observed_goal.unresolved),
            "reward_protocol": self.eai_reward_protocol,
            "planner_update": shared_evidence,
            "planner_regularization": self._regularization_metrics("eai"),
        }

    @agents.native_stage("reinforcement", "eai", "vlabench")
    def train_vlabench_update(
        self,
        descriptors: Sequence[Mapping[str, Any]],
        *,
        rollouts_per_update: int = 8,
    ) -> dict[str, float]:
        self.joint_planner.train()
        self.controller.train()
        self._reference_kls["vlabench"] = []
        with self.joint_runtime.domain_scope("vlabench", parameter_policy=self.parameter_policy):
            shared_update = SharedUpdateEvidence(self.joint_planner, self.planner_optimizer)
            planner = self.planner_head
            self.planner_head = self.vlabench_planner
            try:
                metrics = super().train_joint_epoch(
                    descriptors,
                    rollouts_per_update=rollouts_per_update,
                )
                metrics["planner_update"] = shared_update.report()
                metrics["planner_regularization"] = self._regularization_metrics("vlabench")
                _emit_progress(f"VLABench shared planner update {metrics['planner_update']}")
                return metrics
            finally:
                self.planner_head = planner

    @agents.native_stage("reinforcement", "eai", "vlabench")
    def train_alternating_epoch(
        self,
        eai_examples: Sequence[Mapping[str, Any]],
        vlabench_descriptors: Sequence[Mapping[str, Any]],
        *,
        rounds: int = 10,
        vlabench_rollouts_per_update: int = 8,
        start_round: int = 0,
        current_epoch: int = 0,
        total_epochs: int = 1,
        initial_metrics: Mapping[str, Any] | None = None,
        round_callback: Callable[[int, Mapping[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        if not eai_examples or not vlabench_descriptors:
            raise ValueError("joint Stage 2 requires both domain sources")
        rounds = int(rounds)
        start_round = int(start_round)
        if rounds <= 0:
            raise ValueError("joint Stage 2 requires a positive round count")
        if start_round < 0 or start_round > rounds:
            raise ValueError("Stage 2 resume round is outside the current epoch")
        if start_round and initial_metrics is None:
            raise ValueError("Stage 2 resume requires accumulated round metrics")
        if initial_metrics is not None and int(initial_metrics.get("rounds", 0)) != start_round:
            raise ValueError("Stage 2 resume metrics do not match the next round")
        self.joint_planner.train()
        self.controller.train()
        eai_totals = {"loss": 0.0, "reward": 0.0, "goal_recall": 0.0, "success": 0.0}
        vla_totals = {
            "planner_loss": 0.0,
            "controller_loss": 0.0,
            "return": 0.0,
            "positive_return_rate": 0.0,
            "success_rate": 0.0,
            "valid_rate": 0.0,
            "steps": 0.0,
            "ik_truncation_rate": 0.0,
            "execution_complete_rate": 0.0,
        }
        vla_task_totals: dict[str, dict[str, float]] = {}
        vla_episode_count = 0
        vla_ik_failures = 0
        vla_ik_recoveries = 0
        controller_evidence = {
            "updates_attempted": 0,
            "updates_rolled_back": 0,
            "updates_with_parameter_change": 0,
            "ppo_epochs_completed": 0,
            "parameter_delta_l2": 0.0,
            "approximate_kl": 0.0,
        }
        planner_evidence = {domain: {"updates": 0, "updates_with_shared_change": 0,
            "shared_trainable_parameters": 0, "shared_optimizer_parameters": 0,
            "shared_gradient_norm_sum": 0.0, "sampled_shared_delta_l2_sum": 0.0,
            "nonfinite_updates": 0, "reference_kl_sum": 0.0,
            "reference_kl_trajectories": 0} for domain in ("eai", "vlabench")}
        if initial_metrics is not None:
            for domain, values in planner_evidence.items():
                values.update(initial_metrics.get("planner_evidence", {}).get(domain, {}))
            for key in eai_totals:
                eai_totals[key] = float(initial_metrics.get("eai", {}).get(key, 0.0)) * start_round
            for key in vla_totals:
                vla_totals[key] = float(initial_metrics.get("vlabench", {}).get(key, 0.0)) * start_round
            vla_episode_count = int(initial_metrics.get("vlabench", {}).get("episodes", 0))
            vla_ik_failures = int(initial_metrics.get("vlabench", {}).get("ik_failures", 0))
            vla_ik_recoveries = int(initial_metrics.get("vlabench", {}).get("ik_recoveries", 0))
            saved_evidence = initial_metrics.get("vlabench", {}).get("controller_evidence", {})
            for key in controller_evidence:
                controller_evidence[key] = type(controller_evidence[key])(
                    saved_evidence.get(key, controller_evidence[key])
                )
            for task_name, task_metrics in initial_metrics.get("vlabench", {}).get("per_task", {}).items():
                episodes = int(task_metrics.get("episodes", 0))
                vla_task_totals[task_name] = {
                    "episodes": float(episodes),
                    "successes": float(task_metrics.get("successes", 0)),
                    "positive_returns": (
                        float(task_metrics.get(
                            "positive_return_rate",
                            float(float(task_metrics.get("return", 0.0)) > 1e-6),
                        ))
                        * episodes
                    ),
                    "valid": float(task_metrics.get("valid_rate", 0.0)) * episodes,
                    "return": float(task_metrics.get("return", 0.0)) * episodes,
                    "steps": float(task_metrics.get("steps", 0.0)) * episodes,
                    "ik_failures": float(task_metrics.get("ik_failures", 0)),
                    "ik_recoveries": float(task_metrics.get("ik_recoveries", 0)),
                    "ik_truncations": float(task_metrics.get("ik_truncation_rate", 0.0)) * episodes,
                    "execution_complete": float(task_metrics.get("execution_complete_rate", 0.0)) * episodes,
                }

        def completed_metrics(completed: int) -> dict[str, Any]:
            count = max(1, int(completed))
            per_task = {
                task_name: {
                    "episodes": int(totals["episodes"]),
                    "successes": int(totals["successes"]),
                    "success_rate": totals["successes"] / max(1.0, totals["episodes"]),
                    "positive_return_rate": (
                        totals["positive_returns"] / max(1.0, totals["episodes"])
                    ),
                    "valid_rate": totals["valid"] / max(1.0, totals["episodes"]),
                    "return": totals["return"] / max(1.0, totals["episodes"]),
                    "steps": totals["steps"] / max(1.0, totals["episodes"]),
                    "ik_failures": int(totals["ik_failures"]),
                    "ik_recoveries": int(totals["ik_recoveries"]),
                    "ik_recovery_rate": totals["ik_recoveries"] / max(1.0, totals["ik_failures"]),
                    "ik_truncation_rate": totals["ik_truncations"] / max(1.0, totals["episodes"]),
                    "execution_complete_rate": totals["execution_complete"] / max(1.0, totals["episodes"]),
                }
                for task_name, totals in sorted(vla_task_totals.items())
            }
            return {
                "eai": {key: value / count for key, value in eai_totals.items()},
                "vlabench": {
                    **{key: value / count for key, value in vla_totals.items()},
                    "episodes": vla_episode_count,
                    "ik_failures": vla_ik_failures,
                    "ik_recoveries": vla_ik_recoveries,
                    "controller_evidence": {
                        **controller_evidence,
                        "mean_approximate_kl": (
                            controller_evidence["approximate_kl"]
                            / max(1, controller_evidence["updates_attempted"])
                        ),
                    },
                    "successful_task_count": sum(
                        int(metrics["successes"] > 0) for metrics in per_task.values()
                    ),
                    "per_task": per_task,
                },
                "rounds": int(completed),
                "round_robin_cursor": self.round_robin_cursor,
                "planner_evidence": {domain: dict(values) for domain, values in planner_evidence.items()},
                "planner_regularization": {
                    **{key: value for key, value in self.joint_planner._stage2_regularization_state.items()
                       if key not in ("reference", "replay_cursors")},
                    "reference_fingerprint": self.policy_reference.fingerprint if self.policy_reference else None,
                },
            }

        progress = _TrainingProgress("Stage 2 rounds", rounds, initial=start_round)
        total_rl_steps = max(1, total_epochs * rounds)
        for round_index in range(start_round, rounds):
            if hasattr(self, "set_curriculum_progress"):
                self.set_curriculum_progress((current_epoch * rounds + round_index) / total_rl_steps)
            _emit_progress(f"Stage 2 round {round_index + 1}/{rounds}: EAI policy update")
            eai = self.train_eai_update(random.choice(eai_examples))
            if getattr(self, "learning_progress", False):
                import math
                scores = []
                for idx, d in enumerate(vlabench_descriptors):
                    task_name = str(d.get("task", "unknown"))
                    totals = vla_task_totals.get(task_name)
                    if not totals or totals["episodes"] < 1:
                        score = 1000.0
                    else:
                        succ = totals["successes"]
                        pos = totals["positive_returns"]
                        n = max(1.0, totals["episodes"])
                        def wilson(k, n, z=1.96):
                            if n <= 0: return 0.0
                            p = k / n
                            denominator = 1.0 + z * z / n
                            center = (p + z * z / (2 * n)) / denominator
                            half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
                            return max(0.0, center - half)
                        score = wilson(pos, n) - wilson(succ, n) + math.sqrt(2 * math.log(vla_episode_count + 1) / n)
                    scores.append(score)
                max_score = max(scores)
                best_indices = [i for i, s in enumerate(scores) if s >= max_score - 1e-4]
                chosen_index = random.choice(best_indices)
                self.round_robin_cursor = chosen_index
                descriptor = vlabench_descriptors[chosen_index]
            else:
                descriptor = vlabench_descriptors[
                    self.round_robin_cursor % len(vlabench_descriptors)
                ]
            _emit_progress(
                f"Stage 2 round {round_index + 1}/{rounds}: "
                f"VLABench task={descriptor.get('task', 'unknown')} "
                f"rollouts={vlabench_rollouts_per_update}"
            )
            vla = self.train_vlabench_update(
                [descriptor],
                rollouts_per_update=vlabench_rollouts_per_update,
            )
            for domain, update in (("eai", eai), ("vlabench", vla)):
                evidence = update.get("planner_update")
                if evidence is not None:
                    totals = planner_evidence[domain]
                    totals["updates"] += 1
                    totals["updates_with_shared_change"] += int(evidence["shared_parameters_changed"])
                    for name in ("shared_trainable_parameters", "shared_optimizer_parameters"):
                        totals[name] = max(totals[name], evidence[name])
                    totals["shared_gradient_norm_sum"] += evidence["shared_gradient_norm"]
                    totals["sampled_shared_delta_l2_sum"] += evidence["sampled_shared_delta_l2"]
                    totals["nonfinite_updates"] += int(not evidence["finite"])
                    regularization = update.get("planner_regularization", {})
                    for name in ("reference_kl_sum", "reference_kl_trajectories"):
                        totals[name] += regularization.get(name, 0)
            for key in eai_totals:
                eai_totals[key] += float(eai[key])
            for key in vla_totals:
                vla_totals[key] += float(vla.get(key, 0.0))
            vla_episode_count += int(vla["episodes"])
            vla_ik_failures += int(vla.get("ik_failures", 0))
            vla_ik_recoveries += int(vla.get("ik_recoveries", 0))
            update = vla.get("controller_update", {})
            controller_evidence["updates_attempted"] += int(
                bool(update.get("actor_update_attempted", False))
            )
            controller_evidence["updates_rolled_back"] += int(
                bool(update.get("rolled_back", False))
            )
            controller_evidence["updates_with_parameter_change"] += int(
                bool(update.get("parameters_changed", False))
            )
            controller_evidence["ppo_epochs_completed"] += int(
                update.get("ppo_epochs_completed", 0)
            )
            controller_evidence["parameter_delta_l2"] += float(
                update.get("parameter_delta_l2", 0.0)
            )
            controller_evidence["approximate_kl"] += float(
                update.get("approximate_kl", 0.0)
            )
            for task_name, task_metrics in vla.get("per_task", {}).items():
                episodes = int(task_metrics["episodes"])
                totals = vla_task_totals.setdefault(
                    task_name,
                    {
                        "episodes": 0.0,
                        "successes": 0.0,
                        "positive_returns": 0.0,
                        "valid": 0.0,
                        "return": 0.0,
                        "steps": 0.0,
                        "ik_failures": 0.0,
                        "ik_recoveries": 0.0,
                        "ik_truncations": 0.0,
                        "execution_complete": 0.0,
                    },
                )
                totals["episodes"] += episodes
                totals["successes"] += int(task_metrics["successes"])
                totals["positive_returns"] += (
                    float(task_metrics.get(
                        "positive_return_rate",
                        float(float(task_metrics.get("return", 0.0)) > 1e-6),
                    ))
                    * episodes
                )
                totals["valid"] += float(task_metrics["valid_rate"]) * episodes
                totals["return"] += float(task_metrics["return"]) * episodes
                totals["steps"] += float(task_metrics["steps"]) * episodes
                totals["ik_failures"] += float(task_metrics.get("ik_failures", 0))
                totals["ik_recoveries"] += float(task_metrics.get("ik_recoveries", 0))
                totals["ik_truncations"] += float(task_metrics.get("ik_truncation_rate", 0.0)) * episodes
                totals["execution_complete"] += float(task_metrics.get("execution_complete_rate", 0.0)) * episodes
            self.round_robin_cursor += 1
            completed = round_index + 1
            progress.update(
                completed,
                eai_reward=eai_totals["reward"] / completed,
                vlabench_return=vla_totals["return"] / completed,
            )
            if round_callback is not None:
                round_callback(completed, completed_metrics(completed))
        return completed_metrics(rounds)


assert issubclass(JointReinforcementProgram, ReinforcementProgram)
