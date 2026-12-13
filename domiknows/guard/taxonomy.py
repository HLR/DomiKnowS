"""Kinds, their subsumption, and the axioms inherited along it.

A constraint program checks a valuation; it never derives one. So knowledge about what a
sort of thing can do cannot be carried as a constraint, and a taxonomy declared by chaining
concepts cannot be read back out of a graph, whose `is_a` names the base concept rather than
the immediate parent. This holds that knowledge instead: a parent map, the axioms each kind
states, and inheritance along the map. It is domain independent; a domain supplies the kinds,
the axioms and the memberships.

An axiom no kind in the chain states is unknown, never false. That is the whole point of
keeping it here rather than defaulting in a caller: a guard must be able to tell a kind that
denies a capability from a kind that was never asked.
"""

from __future__ import annotations

from collections.abc import Mapping


class Taxonomy:
    """A rooted kind hierarchy and the axioms declared over it."""

    def __init__(self, parents: Mapping[str, str], axioms: Mapping[str, Mapping[str, object]]):
        if not isinstance(parents, Mapping) or not isinstance(axioms, Mapping):
            raise ValueError("a taxonomy needs a parent map and an axiom map")
        roots = set(axioms) - set(parents)
        if len(roots) != 1:
            raise ValueError("a taxonomy needs exactly one root kind")
        if set(parents) | roots != set(axioms):
            raise ValueError("every kind must state its axioms, even if it states none")
        for kind, parent in parents.items():
            if not isinstance(kind, str) or not kind.strip() or parent not in axioms:
                raise ValueError(f"unknown parent for kind {kind!r}")
        self.root = roots.pop()
        self.parents = dict(parents)
        self.axioms = {kind: dict(values) for kind, values in axioms.items()}
        for kind in self.parents:
            if self.root not in tuple(self.ancestors(kind)):
                raise ValueError(f"kind {kind!r} does not reach the root")

    def __contains__(self, kind):
        return kind in self.axioms

    @property
    def kinds(self):
        return frozenset(self.axioms)

    def ancestors(self, kind):
        """The kind and the kinds it inherits from, nearest first; cycles raise."""
        seen = []
        while kind is not None:
            if kind in seen:
                raise ValueError(f"kind {kind!r} inherits from itself")
            seen.append(kind)
            yield kind
            kind = self.parents.get(kind)

    def axiom(self, kind, name):
        """The value the kind states for a property, or the nearest one it inherits."""
        if kind not in self.axioms:
            return None
        for ancestor in self.ancestors(kind):
            if name in self.axioms[ancestor]:
                return self.axioms[ancestor][name]
        return None

    def states(self, name):
        """The kinds that state a property themselves, rather than inheriting it."""
        return frozenset(kind for kind, values in self.axioms.items() if name in values)

    def disagreements(self, name):
        """Sibling kinds whose own statements of a property differ from their parent's.

        A taxonomy is where a contradiction becomes visible: one assertion per kind means a
        kind that denies what it inherits says so in one place, and can be reviewed there.
        """
        rows = []
        for kind in sorted(self.states(name)):
            parent = self.parents.get(kind)
            inherited = None if parent is None else self.axiom(parent, name)
            if inherited is not None and inherited != self.axioms[kind][name]:
                rows.append((kind, inherited, self.axioms[kind][name]))
        return tuple(rows)
