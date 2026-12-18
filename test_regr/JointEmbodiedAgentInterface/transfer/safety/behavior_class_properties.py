"""The one class property BEHAVIOR's own scenes imply, and the ones they do not.

BEHAVIOR says far less about its objects than VirtualHome does. A problem file types every
instance by its synset -- `basket_n_01_1 - basket_n_01` -- states where things are, and states a
handful of conditions: `stained`, `dusty`, `open`, `frozen`, `soaked`, `cooked`. None of those is
an affordance, and the benchmark publishes no ability table a scene could carry: `bddl`,
`behavior`, `igibson` and `omnigibson` are not installed and nothing in the dataset row holds a
synset's abilities.

One of those conditions still settles a class property, in one direction. A thing cannot be open
unless it opens, so a class BEHAVIOR ever states `open` or `closed` of has an aperture. The
converse does not follow: most objects are never described either way, and a scene that never
mentions a jar's lid is not denying it. So this table carries positive members only, and a class
it does not name stays unknown rather than refuted. That is the opposite of how VirtualHome's
blocks are read, and for the opposite reason -- there a described class arrives with its whole
block, here a state is one instance at one moment.

What it does not do is guess. Nothing BEHAVIOR writes says whether a strawberry can be picked up,
and a scene holding one `inside` a basket does not say it either: a car rests on the floor too.
Those classes want a reviewed declaration, which is a different kind of thing and belongs in a
file that says so.
"""

import argparse
import collections
import json
from hashlib import sha256
from pathlib import Path


TABLE_VERSION = "behavior-class-apertures-v1"

#: The conditions that can only hold of something with an aperture.
APERTURE_STATES = frozenset(("open", "closed"))


class BehaviorApertures:
    """Trust boundary for the classes BEHAVIOR states an aperture condition of."""

    def __init__(self, payload):
        if (not isinstance(payload, dict) or payload.get("version") != TABLE_VERSION
                or set(payload) != {"version", "source", "domain", "split", "members", "evidence"}
                or payload.get("domain") != "eai" or payload.get("split") != "behavior"
                or not isinstance(payload["source"], str) or not payload["source"].strip()
                or not isinstance(payload["members"], dict) or not payload["members"]):
            raise ValueError("an aperture table requires a version, domain, split, members and provenance")
        for name, stated in payload["members"].items():
            # A member is a class the benchmark stated an aperture condition of. There is no false
            # member: silence is not a denial here, so a row that said so would be a claim the
            # corpus never made.
            if not isinstance(name, str) or not name.strip() or stated is not True:
                raise ValueError(f"aperture membership for {name!r} must be a stated True")
        evidence = payload["evidence"]
        if (not isinstance(evidence, dict)
                or set(evidence) != {"episodes", "classes_seen", "sightings", "states_read"}
                or not all(isinstance(value, int) and value >= 0 for value in evidence.values())):
            raise ValueError("an aperture table must carry the corpus it was read from")
        self.source = payload["source"]
        self.payload = payload
        self.members = dict(payload["members"])
        self.evidence = dict(evidence)

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        return cls(json.loads(raw)), sha256(raw).hexdigest()

    def opens(self, *identifiers):
        """Whether the benchmark ever stated an aperture condition of one of these."""
        return any(isinstance(name, str) and name in self.members for name in identifiers)

    def extend_scene_rows(self, rows, entities):
        """Add the aperture affordance for the classes BEHAVIOR states a closure of.

        Positive rows only, and never over a key that is already answered, so a reviewed
        declaration and VirtualHome's own block both keep precedence.
        """
        from .affordance_evidence import eai_entity_class
        from .asset_ontology import APERTURE_SKILLS

        taken = {(row["skill"], row["target"]) for row in rows.get("static_action_affordances", ())}
        source = f"{self.source}, read as an aperture the benchmark stated a condition of"
        # Keyed by the class, like every other invariant row over an EAI scene.
        added = [{"skill": skill, "target": entity, "supports_action": True, "source": source}
                 for entity in sorted({eai_entity_class(name) or name for name in (entities or ())})
                 if self.opens(entity)
                 for skill in APERTURE_SKILLS if (skill, entity) not in taken]
        return {**rows, "static_action_affordances": [*rows.get("static_action_affordances", ()), *added]}


def survey(examples, world):
    """Read the aperture conditions out of the BEHAVIOR split, and what was looked at."""
    from .affordance_evidence import eai_entity_class
    from ...utils.observed_eai import input_and_goal

    members, seen = {}, collections.Counter()
    episodes = states = 0
    for item in examples:
        try:
            context, _ = input_and_goal(item, world)
        except Exception:
            continue
        episodes += 1
        for name in context.get("entities", ()):
            seen[eai_entity_class(name) or name] += 1
        initial = context.get("planning_facts", {}).get("initial_state", {})
        for key in ("positive", "negative"):
            for fact in initial.get(key, ()):
                if len(fact) == 2 and fact[0] in APERTURE_STATES:
                    members[eai_entity_class(fact[1]) or fact[1]] = True
                    states += 1
    return {"members": dict(sorted(members.items())),
            "evidence": {"episodes": episodes, "classes_seen": len(seen),
                         "sightings": sum(seen.values()), "states_read": states}}


def main():
    """Write the frozen table from the corpus."""
    from test_regr.EmbodiedAgentInterface.dataset import load_eai_dataset
    from test_regr.EmbodiedAgentInterface.world_graph import build_eai_world_graph

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(Path(__file__).with_name("behavior_class_apertures.json")))
    parser.add_argument("--max-steps", type=int, default=60)
    args = parser.parse_args()
    surveyed = survey(load_eai_dataset("behavior", max_steps=args.max_steps),
                      build_eai_world_graph("behavior_class_properties"))
    payload = {"version": TABLE_VERSION, "domain": "eai", "split": "behavior",
               "source": "surveyed from the BEHAVIOR split's own aperture conditions, "
                         f"{surveyed['evidence']['episodes']} episodes",
               **surveyed}
    BehaviorApertures(payload)
    Path(args.out).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {args.out}: {len(payload['members'])} classes, {payload['evidence']}")


if __name__ == "__main__":
    main()
