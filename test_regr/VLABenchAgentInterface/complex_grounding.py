"""Complex task observations from exposed language and scene names only.

No reference plans, conditions, or prepared simulator goal state are inputs. This module binds scene entities
to roles and reads the instruction; the recipes, step orders, destinations and goals are logical constraints
in knowledge/complex_lcs.py, generated from knowledge/tables.py.
"""
from copy import deepcopy
import re

try:
    from .knowledge.tables import (
        COMPLEX_EFFECTS, COMPLEX_ROLE_FRAGMENTS, COMPLEX_SKILL_TEMPLATES, COMPLEX_TASKS, FOODS, RECIPES,
    )
except ImportError:
    from knowledge.tables import COMPLEX_EFFECTS, COMPLEX_ROLE_FRAGMENTS, COMPLEX_SKILL_TEMPLATES, COMPLEX_TASKS, FOODS, RECIPES

REVERSE_PHRASES = ("latest to earliest", "newest to oldest", "descending", "reverse chronological")


def normalized(text):
    return " ".join(str(text).lower().replace("_", " ").split())


# Longest phrases first so "sweet potato" is a single ingredient.
_FOOD_NAMES = {normalized(food): food for food in FOODS}
_FOOD_NAMES.update({name + ("es" if name.endswith("ato") else "s"): food
                    for name, food in tuple(_FOOD_NAMES.items())})
_FOOD_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(
    re.escape(name) for name in sorted(_FOOD_NAMES, key=len, reverse=True)) + r")(?!\w)")


def cooking_request(instruction):
    """Combine explicitly named foods with the unique recipe's implicit ingredients."""
    text = normalized(instruction.replace("-", " "))
    recipes = [recipe for recipe in RECIPES
               if re.search(r"(?<!\w)" + re.escape(normalized(recipe)) + r"(?!\w)", text)]
    if len(recipes) > 1:
        return recipes, []
    explicit = [_FOOD_NAMES[match.group()] for match in _FOOD_PATTERN.finditer(text)]
    ingredients = RECIPES[recipes[0]] if recipes else ()
    return recipes, list(dict.fromkeys([*explicit, *ingredients]))


def complex_observations(task, instruction, entities):
    """Scene roles, the named recipe(s), book years, direction and reagents: observations, no rule."""
    names = tuple(entities)
    text = normalized(instruction)

    def unique(fragment):
        matches = [name for name in names if fragment in name.lower()]
        return [matches[0]] if len(matches) == 1 else []
    roles = {role: unique(fragment) for role, fragment in COMPLEX_ROLE_FRAGMENTS.items()}
    paintings = [name for name in names if name.endswith("_painting") and normalized(name[:-9]) in text]
    roles["painting"] = paintings if len(paintings) == 1 else []
    years = {name: int(match.group(1)) for name in names if (match := re.match(r"century(\d+)_.*_book$", name))}
    roles["book"] = sorted(years)
    # Product names may also be visible distractors: a reagent is a formula the instruction names as a solution.
    formulae = [name for name in names if re.fullmatch(r"[A-Z][A-Za-z0-9()]*", name)]
    by_lower = {name.lower(): name for name in formulae}
    reagents = {name for name in formulae if re.search(r"(?<!\w)" + re.escape(name.lower()) + r"\s+solution\b", text)}
    if formulae:
        choice = "(?:" + "|".join(re.escape(name.lower()) for name in sorted(formulae, key=len, reverse=True)) + ")"
        grouped = (rf"(?<!\w)({choice})\s+(?:solution\s+)?(?:and|with)\s+({choice})\s+solutions?\b"
                   rf"|solutions?\s+(?:of|using)\s+({choice})\s+(?:and|with)\s+({choice})(?!\w)")
        for match in re.finditer(grouped, text):
            reagents.update(by_lower[value] for value in match.groups() if value)
    roles["reagent"] = sorted(reagents, key=lambda name: text.find(name.lower()))
    recipes = []
    if task == "cook_dishes":
        recipes, roles["ingredient"] = cooking_request(instruction)
    return {"task": task, "entities": list(names), "roles": roles, "recipes": recipes,
            "years": years, "books_keyed": bool(years) and len(set(years.values())) == len(years),
            "asks_reverse": any(phrase in text for phrase in REVERSE_PHRASES), "formulae": formulae}


def bound_subjects(task, block):
    """Subjects the task template is bound to, or None when the episode does not bind it."""
    roles, names = block["roles"], set(block["entities"])
    if task == "cook_dishes":
        ingredients = roles.get("ingredient", ())
        if ingredients and roles["plate"] and set(ingredients) <= names:
            return list(ingredients)
    elif task == "book_rearrange":
        if roles["book"] and roles["shelf"] and block["books_keyed"]:
            return roles["book"]
    elif task == "take_chemistry_experiment":
        if roles["reagent"] and roles["flask"] and roles["table"]:
            return roles["reagent"]
    elif task == "hammer_nail_and_hang_picture":
        if all(roles[role] for role in ("hammer", "nail", "counter", "painting")):
            return [*roles["hammer"], *roles["painting"]]
    return None


REASONS = {
    "cook_dishes": "unambiguous ingredients, all required foods and one plate must be available",
    "book_rearrange": "unique chronological keys for visible books and a shelf required",
    "take_chemistry_experiment": "explicitly named reagents, flask, and table required; no amounts inferred",
    "hammer_nail_and_hang_picture": "unique hammer, nail, counter, and instruction-selected painting required",
    "texas_holdem": "winning card combination must be inferred from observed cards; no hidden winning-hand target imported",
}


def observed_holdem_facts(components, existing=None):
    """Bind the face-up Holdem deal from the numbered holders in a saved scene.

    The upstream tie breaker depends on deal order. A card name is never
    parsed as a face and the hidden-card exploration variant is excluded.
    """
    if existing and ("poker_selection" in existing or "initial_state" in existing
                     or "completed_skill_prefix" in existing):
        return existing
    mats = [c for c in components if c.get("class") == "PlaceMat"]
    holders = {c.get("name"): c for c in components if c.get("class") == "CardHolder"}
    cards = [c for c in components if c.get("class") == "Poker"]
    if len(mats) != 1 or len(cards) != 7 or len(holders) != len(cards):
        return existing
    destination = mats[0]["name"]
    ordered = []
    for index in range(len(cards)):
        holder = holders.get(f"card_holder{index}")
        if not holder or len(holder.get("position", ())) < 2:
            return existing
        x, y = holder["position"][:2]
        # Match the card to its physical support, independently of JSON order.
        matches = [c for c in cards if len(c.get("position", ())) >= 2
                   and (c["position"][0] - x)**2 + (c["position"][1] - y)**2 < .02**2]
        if len(matches) != 1:
            return existing
        card = matches[0]
        if (card.get("face_down") or card.get("face_observed") is False
                or card.get("face_up") is False or not card.get("value") or not card.get("suite")):
            return existing
        ordered.append(dict(entity=card["name"], rank=card["value"], suit=card["suite"], face_observed=True))
    if len({c["entity"] for c in ordered}) != len(ordered):
        return existing
    facts = deepcopy(existing or {})
    facts["poker_selection"] = dict(cards=ordered, destination=destination, order_known=True)
    # Every card starts in its holder, outside the mat. A place effect
    # establishes its new location and clears this negative observation.
    facts["initial_state"] = {"negative": [["at", c["entity"], destination] for c in ordered]}
    return facts


def complex_planning_facts(task, instruction, entities, existing=None):
    """Return facts and coverage. Explicit declarations remain authoritative."""
    if task not in COMPLEX_TASKS:
        return existing
    facts = deepcopy(existing or {})
    if task == "texas_holdem" and "poker_selection" in facts:
        facts["complex_grounding_report"] = {"profile": "observed_poker_v1", "status": "supplied",
            "reasons": ["card faces and ordering are evaluated by poker logical constraints; no winning targets imported"]}
        return facts
    if any(key in facts for key in ("goals", "milestones", "completed_skill_prefix")):
        return facts
    block = complex_observations(task, instruction, entities)
    subjects = bound_subjects(task, block)
    kind, skills = COMPLEX_SKILL_TEMPLATES.get(task, (None, ()))
    if kind == "cycle":
        facts["skill_cycle"] = list(skills)
        # Chemistry formulae may be picked again for a further transfer.
        facts["reusable_entities"] = sorted(set(facts.get("reusable_entities", ())) | set(block["formulae"]))
    if subjects is not None:
        facts["complex_request"] = block
        if kind == "per_subject":
            facts["required_skill_sequence"] = list(skills) * len(subjects)
        elif kind == "fixed":
            facts["required_skill_sequence"] = list(skills)
        for action, effect in COMPLEX_EFFECTS.get(task, {}).items():
            facts.setdefault("effects", {}).setdefault(action, deepcopy(effect))
    facts["complex_grounding_report"] = {"profile": "input_complex_v1",
                                         "status": "checked" if subjects is not None else "unavailable",
                                         "reasons": [] if subjects is not None else [REASONS[task]]}
    return facts
