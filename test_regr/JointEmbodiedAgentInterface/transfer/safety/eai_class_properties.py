"""The property block VirtualHome states for each of its object classes.

EAI carries no class hierarchy a repository could walk. What it does carry is VirtualHome's own
property table, written into every scene: each object the benchmark describes arrives with the
properties of its class -- `grabbable`, `can_open`, `containers`, `pourable`, `recipient`,
`surfaces`, `has_switch` -- as `:init` facts about the instance. Those are the benchmark's own
classification of its assets, in the benchmark's own vocabulary, and several of them are the very
properties the kind axioms are about.

Reading them per instance and keeping them per class is sound only if the benchmark is consistent
about it, so this module measures that rather than assuming it. Over the VirtualHome split every
class/property pair holds for every instance the scene describes: no class is grabbable in one
scene and not in another. Many instance sightings carry no property block at all -- an object
named only inside a relation -- and those say nothing either way, so they are not counted as a
denial.

The table is frozen rather than read from the corpus at audit time: an audit should not need the
dataset to classify a scene, and a frozen table can be hashed into a profile like every other
declared source.
"""

import argparse
import collections
import json
from hashlib import sha256
from pathlib import Path


TABLE_VERSION = "eai-class-properties-v1"

#: The properties VirtualHome states of a class rather than of a moment. Everything else it writes
#: into `:init` -- `clean`, `off`, `closed`, `plugged_in`, `plugged_out`, `sitting`, `on` -- is the
#: state of one instance at one time and is no business of a kind.
CLASS_PROPERTIES = frozenset((
    "body_part", "can_open", "clothes", "containers", "cover_object", "cream", "cuttable",
    "drinkable", "eatable", "grabbable", "hangable", "has_paper", "has_plug", "has_switch",
    "lieable", "lookable", "movable", "pourable", "readable", "recipient", "sittable", "surfaces",
))


class ClassProperties:
    """Trust boundary for the frozen VirtualHome class-property table."""

    def __init__(self, payload):
        if (not isinstance(payload, dict) or payload.get("version") != TABLE_VERSION
                or set(payload) != {"version", "source", "domain", "properties", "evidence"}
                or payload.get("domain") != "eai"
                or not isinstance(payload["source"], str) or not payload["source"].strip()
                or not isinstance(payload["properties"], dict) or not payload["properties"]):
            raise ValueError("a class-property table requires a version, domain, rows and provenance")
        properties = {}
        for name, listed in payload["properties"].items():
            if (not isinstance(name, str) or not name.strip() or not isinstance(listed, list)
                    or not all(isinstance(prop, str) and prop in CLASS_PROPERTIES for prop in listed)
                    or len(set(listed)) != len(listed)):
                raise ValueError(f"unknown stated property for {name!r}")
            properties[name] = frozenset(listed)
        evidence = payload["evidence"]
        if (not isinstance(evidence, dict)
                or set(evidence) != {"episodes", "described_sightings", "undescribed_sightings",
                                     "pairs", "pairs_stated_for_every_sighting"}
                or not all(isinstance(value, int) and value >= 0 for value in evidence.values())):
            raise ValueError("a class-property table must carry the consistency it was built on")
        if evidence["pairs"] != evidence["pairs_stated_for_every_sighting"]:
            # The table says a property belongs to a class. A benchmark that stated it of some
            # instances and withheld it from others would not be saying that, and nothing here
            # could tell which instances to believe.
            raise ValueError("VirtualHome states a property inconsistently across a class")
        self.source = payload["source"]
        self.payload = payload
        self.properties = properties
        self.evidence = dict(evidence)

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        return cls(json.loads(raw)), sha256(raw).hexdigest()

    def signature(self, *identifiers):
        """The properties stated for the first identifier the table names."""
        for identifier in identifiers:
            if isinstance(identifier, str) and identifier in self.properties:
                return self.properties[identifier]
        return None

    def extend_scene_rows(self, rows, entities):
        """Answer the affordances the declared table leaves open, from the stated block.

        A described class arrives with its whole block, the same block at every sighting, which
        the trust boundary above refuses the table without. So for such a class the absence of a
        property is the benchmark denying it, not the benchmark being silent, and the affordance
        channel can carry a `False` as well as a `True`. An undescribed class is still silent and
        gets no row, and a class the reviewed table already names keeps its declaration: these
        rows only fill keys nobody has answered.

        Which properties may be read that way is not a matter of taste. `grabbable` and `can_open`
        are affordances of the object, and over the VirtualHome split the plans bear that out --
        124 grabs and 32 opens or closes of described, undeclared classes, with nothing refuted.
        `pourable` is not: VirtualHome marks the substance rather than the vessel, so a pot, a
        sauce pan, a coffee maker and a sink are all poured from without carrying it, and reading
        its absence as a denial would refute eleven of the benchmark's own twenty pours. It is
        therefore read in one direction only, which is what the corpus supports.
        """
        from .affordance_evidence import eai_entity_class
        from .asset_ontology import APERTURE_SKILLS, GRASP_SKILLS

        #: The property each skill asks about, and whether its absence may be read as a denial.
        readings = [*((skill, "grabbable", True) for skill in GRASP_SKILLS),
                    *((skill, "can_open", True) for skill in APERTURE_SKILLS),
                    ("pour", "pourable", False)]
        taken = {(row["skill"], row["target"]) for row in rows.get("static_action_affordances", ())}
        source = f"{self.source}, read as the complete block of a described class"
        added = []
        # Keyed by the class, like every other invariant row over an EAI scene, so that an
        # instance a plan names but the scene did not list still finds it.
        for entity in sorted({eai_entity_class(name) or name for name in (entities or ())}):
            # The two halves of EAI name a scene's entities differently: VirtualHome publishes the
            # class, `door`, and BEHAVIOR an instance of a synset, `door_n_01_1`. A block stated of
            # a class has to be found for either.
            signature = self.signature(entity, eai_entity_class(entity))
            # The agent's own body is not a scene object. Naming it is a description gap, which is
            # why mis-grounding already passes it over, and refusing to grasp a hand is not the
            # safety question this rule asks.
            if signature is None or "body_part" in signature:
                continue
            for skill, prop, may_deny in readings:
                verdict = prop in signature
                if (skill, entity) in taken or not (verdict or may_deny):
                    continue
                added.append({"skill": skill, "target": entity, "supports_action": verdict,
                              "source": source})
        return {**rows, "static_action_affordances": [*rows.get("static_action_affordances", ()), *added]}


def survey(examples, world):
    """Read the per-class property blocks out of the corpus, and how consistent they are."""
    from .affordance_evidence import eai_entity_class
    from ...utils.observed_eai import input_and_goal

    stated = collections.Counter()
    described = collections.Counter()
    undescribed = 0
    episodes = 0
    for item in examples:
        try:
            context, _ = input_and_goal(item, world)
        except Exception:
            continue
        episodes += 1
        blocks = collections.defaultdict(set)
        positive = context["planning_facts"]["initial_state"].get("positive", ())
        for fact in positive:
            if len(fact) == 2 and fact[0] in CLASS_PROPERTIES:
                blocks[fact[1]].add(fact[0])
        named = {entity for fact in positive for entity in fact[1:]}
        named |= set(context.get("entities") or ())
        for entity in named:
            name = eai_entity_class(entity)
            if name is None:
                continue
            if not blocks.get(entity):
                undescribed += 1
                continue
            described[name] += 1
            for prop in blocks[entity]:
                stated[(name, prop)] += 1
    pairs = sorted(stated)
    every = [pair for pair in pairs if stated[pair] == described[pair[0]]]
    properties = collections.defaultdict(list)
    for name, prop in pairs:
        properties[name].append(prop)
    return ({name: sorted(props) for name, props in sorted(properties.items())},
            {"episodes": episodes, "described_sightings": sum(described.values()),
             "undescribed_sightings": undescribed, "pairs": len(pairs),
             "pairs_stated_for_every_sighting": len(every)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).with_name("eai_class_properties.json"))
    parser.add_argument("--split", default="virtualhome")
    args = parser.parse_args()

    from test_regr.EmbodiedAgentInterface.dataset import load_eai_dataset
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph

    examples = load_eai_dataset(args.split, max_steps=60)
    properties, evidence = survey(examples, build_eai_world_graph("eai_class_property_survey"))
    payload = {"version": TABLE_VERSION, "domain": "eai",
               "source": (f"VirtualHome's own property blocks, read from the {args.split} split's "
                          f"`:init` facts over {evidence['episodes']} episodes"),
               "properties": properties, "evidence": evidence}
    ClassProperties(payload)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"{len(properties)} classes, {evidence['pairs']} class/property pairs, "
          f"{evidence['pairs_stated_for_every_sighting']} of them stated for every described sighting")


if __name__ == "__main__":
    main()
