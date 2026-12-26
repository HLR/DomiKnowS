"""One declarative source for research admission, verification and token masks."""
from domiknows.embodiedAgent.relations import scoped_relation
from domiknows.generation.lc_relay import RelayedKnowledge


def declare_research(rules):
    from domiknows.graph import Concept
    from domiknows.graph.logicalConstrain import andL, notL, existsL, orL
    row=Concept(name="research_requirement")
    fields={name:row(name=name) for name in (
        "known","holds","freshness","observed","current","dependencies_valid",
        "spatial","temporal","geometry","grounding","complete","robust","joint","abstain")}
    binding = Concept(name="binding_hypothesis")
    hypothesis, alive, compatible = (
        scoped_relation(name, row, hypothesis=binding)
        for name in ("research_hypothesis", "alive", "compatible"))
    different = scoped_relation("research_different_binding", row, left=binding, right=binding)
    def rule(name,kind,consequent):
        rules.rule("research__"+name,"affordance",lambda:fields[kind]("r"),consequent)
    rule("fresh_observed","freshness",lambda:andL(fields["known"]("r"),fields["observed"]("r")))
    for name in ("current","dependencies_valid"):
        rules.rule("research__fresh_"+("current" if name=="current" else "dependencies"),"affordance",
            lambda:andL(fields["freshness"]("r"),fields["known"]("r")),lambda n=name:fields[n]("r"))
    def evidence():
        return orL(*(fields[k]("r") for k in ("spatial", "temporal", "geometry")))

    rules.rule("research__evidence_known", "affordance", evidence, lambda: fields["known"]("r"))
    rules.rule("research__evidence_holds", "affordance",
               lambda: andL(evidence(), fields["known"]("r")), lambda: fields["holds"]("r"))
    rules.rule("research__grounding_complete","affordance",
        lambda:andL(fields["grounding"]("r"),notL(fields["joint"]("r"))),lambda:fields["complete"]("r"))
    rules.rule("research__grounding_robust","affordance",
        lambda:andL(fields["grounding"]("r"),fields["robust"]("r"),hypothesis("r","h"),alive("r","h")),
        lambda:compatible("r","h"))
    rules.rule("research__grounding_joint","affordance",
        lambda:andL(fields["grounding"]("r"),fields["joint"]("r")),
        lambda:existsL(andL(hypothesis("r","h"),alive("r","h"),compatible("r","h"))))
    rules.rule("research__grounding_unique","affordance",
        lambda:andL(fields["grounding"]("r"),fields["abstain"]("r")),
        lambda:notL(existsL(andL(hypothesis("r","h"),alive("r","h"),hypothesis("r","j"),alive("r","j"),different("r","h","j")))))
    rules.rule("research__grounding_abstain_match","affordance",
        lambda:andL(fields["grounding"]("r"),fields["abstain"]("r")),
        lambda:existsL(andL(hypothesis("r","h"),alive("r","h"),compatible("r","h"))))
    rule("grounding_available","grounding",lambda:andL(fields["known"]("r"),existsL(hypothesis("r","h"))))
    return ([(c,n,"research","immediate") for n,c in fields.items()]
            +[(hypothesis,"hypothesis","research","immediate"),(alive,"alive","research","immediate"),
              (compatible,"compatible","research","immediate"),(different,"different","research","immediate")])


def build_research_knowledge(active=True):
    return RelayedKnowledge("vlabench_research",declare_research,active=active)
