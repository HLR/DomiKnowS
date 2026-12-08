"""Trusted sidecar profile for a synthetic, single-step G22 subarea survey."""

from domiknows.generation.applications.revision_monitor import SingleActionRevisionProfile
from domiknows.generation.rule_revision import (
    ActionSchema, GroundedAction, Literal, PredicateSchema, Rule, RuleDomain, RuleRevisionEngine,
)

SURVEY_B = "urn:KAoS#sar/SurveySubareaB"
PROFILE = "sar-survey-revision"
DOMAIN = RuleDomain(
    "kaos-sar-survey",
    (ActionSchema("survey", ("drone", "subarea")),),
    (PredicateSchema("survey_sensor_ready", ("drone",), writable=False),),
    (Rule("survey:ready", "survey", (Literal("survey_sensor_ready", (0,)),), revisable=True),),
)


def ground_survey(step):
    if step["actionClass"] != SURVEY_B:
        raise ValueError("the SAR revision profile only handles SurveySubareaB")
    return GroundedAction("survey", (step["actor"], SURVEY_B))


PROFILES = {PROFILE: SingleActionRevisionProfile(RuleRevisionEngine(DOMAIN).active, ground_survey)}
