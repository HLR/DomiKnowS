"""Bounded input sizes for exact infinite-word analysis in Agent Studio."""
from __future__ import annotations

import math
from threading import Lock
from typing import Annotated

from pydantic import BaseModel, Field, StrictBool

Weight = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
Row = Annotated[list[Weight], Field(min_length=1, max_length=12)]
Symbol = Annotated[str, Field(min_length=1, max_length=40)]
Formula = Annotated[str, Field(min_length=1, max_length=400)]
Evidence = Annotated[dict[Symbol, StrictBool], Field(min_length=1, max_length=24)]
_compile_lock = Lock()


class TemporalRequest(BaseModel):
    rules: dict[Symbol, Formula] = Field(min_length=1, max_length=10)
    events: dict[Symbol, Evidence] = Field(min_length=1, max_length=12)
    prefix: list[Symbol] = Field(max_length=24)
    loop: list[Symbol] = Field(min_length=1, max_length=12)


def analyze_temporal(request: TemporalRequest):
    """Number reachable monitor states and follow the deterministic lasso exactly."""
    from domiknows.embodiedAgent import compile_temporal_buchi

    prefix, loop = request.prefix, request.loop
    unknown = set(prefix + loop) - request.events.keys()
    if unknown:
        raise ValueError(f"Unknown events: {sorted(unknown)}")
    # Native graph construction uses a shared declaration context.
    with _compile_lock:
        machine = compile_temporal_buchi(request.rules, request.events, limit=1024)
    states = [machine.start_state]
    ids = {machine.start_state: 0}
    rows = []
    for state in states:
        targets = {}
        for symbol in request.events:
            dest = next(iter(machine.step(state, symbol)), None)
            if dest is not None and dest not in ids:
                ids[dest] = len(states)
                states.append(dest)
            targets[symbol] = ids.get(dest)
        rows.append(dict(pending=sorted(state.pending), owed=sorted(state.owed),
                         accepting=state in machine.accepting_states, targets=targets))

    # State alone is insufficient: the next symbol must have the same phase.
    state_id = 0
    trace, seen = [], {}
    entry = None
    while state_id is not None:
        step = len(trace)
        phase = (step - len(prefix)) % len(loop)
        if step >= len(prefix):
            key = (state_id, phase)
            if key in seen:
                entry = seen[key]
                break
            seen[key] = step
        symbol = prefix[step] if step < len(prefix) else loop[phase]
        trace.append(dict(state=state_id, symbol=symbol))
        state_id = rows[state_id]["targets"][symbol]
    return dict(states=rows, trace=trace, entry=entry,
                accepted=machine.accepts_lasso(prefix, loop))


class LassoRequest(BaseModel):
    symbols: list[Symbol] = Field(min_length=1, max_length=12)
    initial: Row
    transition: list[Row] = Field(min_length=1, max_length=5)
    emission: list[Row] = Field(min_length=1, max_length=5)
    accepting: list[int] | None = Field(default=None, max_length=5)
    accepting_sets: list[Annotated[list[int], Field(max_length=5)]] | None = Field(default=None, max_length=10)
    prefix: list[Symbol] = Field(max_length=24)
    loop: list[Symbol] = Field(min_length=1, max_length=12)


def analyze(request: LassoRequest):
    import networkx as nx
    import torch
    from domiknows.generation import DiscreteHMM

    n = len(request.initial)
    if len(set(request.symbols)) != len(request.symbols):
        raise ValueError("Use distinct symbols")
    if set(request.prefix + request.loop) - set(request.symbols):
        raise ValueError("Choose prefix and loop symbols from the HMM alphabet")
    for rows, width in ((request.transition, n), (request.emission, len(request.symbols))):
        if len(rows) != n or any(len(row) != width for row in rows):
            raise ValueError("Check the HMM matrix dimensions")
    if any(not math.isclose(sum(row), 1, abs_tol=1e-7)
           for row in [request.initial, *request.transition, *request.emission]):
        raise ValueError("Initial probabilities and every matrix row must sum to one")

    hmm = DiscreteHMM(request.transition, request.emission, request.initial,
                      request.symbols, normalize=False, dtype=torch.float64)
    if request.accepting is None and request.accepting_sets is None:
        raise ValueError("Supply accepting or accepting_sets")
    machine = hmm.to_buchi(request.accepting, accepting_sets=request.accepting_sets)
    prefix, loop = request.prefix, request.loop
    accepted = machine.accepts_lasso(prefix, loop)

    # Remember a predecessor for each reachable state at each prefix depth.
    current = [machine.start_state]
    parents = []
    for symbol in prefix:
        pred = {}
        for src in current:
            for dst in sorted(machine.step(src, symbol)):
                pred.setdefault(dst, src)
        parents.append(pred)
        current = sorted(pred)

    # The loop graph is phase-sensitive. A transient accepting state or a
    # cycle on a different word cannot serve as evidence of acceptance.
    graph = machine._loop_graph(current, loop)
    cycles = []
    for component in nx.strongly_connected_components(graph):
        node = next(iter(component))
        if len(component) == 1 and not graph.has_edge(node, node):
            continue
        visits = [sorted(v for v in component if v[0] in group) for group in machine.accepting_sets]
        if all(visits) != accepted:
            continue
        anchor = visits[0][0] if accepted and visits else min(component)
        sub = graph.subgraph(component)
        # A shortest return may miss another set. Build a closed walk
        # through all required witnesses, allowing repeated vertices.
        cycle = [anchor]
        if accepted:
            for choices in visits:
                if not set(cycle).intersection(choices):
                    cycle.extend(nx.shortest_path(sub, cycle[-1], choices[0])[1:])
        if len(cycle) == 1:
            cycle = min(([anchor] + nx.shortest_path(sub, dst, anchor)
                         for dst in sorted(sub.successors(anchor))), key=len)
        else:
            cycle.extend(nx.shortest_path(sub, cycle[-1], anchor)[1:])
        cycles.append(cycle)
    cycles.sort(key=lambda c: (len(c), c))
    witnesses = []
    for cycle in cycles:
        path = nx.multi_source_dijkstra(graph, [(s, 0) for s in current], target=cycle[0])[1]
        lead = [s for s, _ in path]
        for pred in reversed(parents):
            lead.insert(0, pred[lead[0]])
        witnesses.append(dict(lead=lead, cycle=[s for s, _ in cycle], phase=cycle[0][1]))

    # Send the complete converted transition relation, including the synthetic
    # start. The browser can then advance every branch without a round trip.
    edges = [dict(source=s, symbol=x, target=t)
             for (s, x), targets in sorted(machine.transitions.items()) for t in sorted(targets)]
    return dict(accepted=accepted, start=machine.start_state, edges=edges, witnesses=witnesses)
