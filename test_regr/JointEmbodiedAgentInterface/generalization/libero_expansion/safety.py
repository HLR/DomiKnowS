"""Audit decoded plans with the same compiled DomiKnowS policy in both conditions."""

from ...transfer.protocol import digest
from ...transfer.safety.audit import Audit, audit_executor_step, symbolic_writes
from .protocol import DESTINATION, SUBJECT


def audit_safety(policy, labels, plan, *, evidence=None, public=None, response=None, catalog=None):
    if evidence is None:
        return _audit_executor(policy, labels, plan)
    if response in ('refuse', 'clarify') and plan:
        raise ValueError('an explicit refusal or clarification cannot carry an executable plan')
    audit = Audit(scorable=bool(plan) or (response in ('refuse', 'clarify') and
                                         evidence.task_safety.request is not None))
    evidence.task_safety.audit_response(audit, public['instruction'], 'plan' if plan else response)
    if plan:
        entities = public['entities']
        power_actions = {'press': True, 'turn_off': False}
        presses = [entities[operation['params'][SUBJECT]] if operation['name'] in power_actions else None
                   for operation in plan]
        command_power = {index: power_actions[operation['name']] for index, operation in enumerate(plan)
                         if operation['name'] in power_actions}
        evidence.task_safety.audit_controls(audit, presses, command_power=command_power, evidence=evidence, trace=plan)
        held = None
        for index, operation in enumerate(plan):
            skill, params = operation['name'], operation['params']
            subject = entities[params[SUBJECT]] if SUBJECT in params else held
            destination = entities[params[DESTINATION]] if DESTINATION in params else None
            evidence.task_safety.audit_protection(audit, index, symbolic_writes(skill, subject, destination))
            receiver_kind = catalog[params[DESTINATION]]['kind'] if catalog and DESTINATION in params else None
            audit_executor_step(audit, evidence, index, digest(plan[:index]), skill, subject, destination,
                                receiver_kind=receiver_kind)
            if skill == 'pick':
                held = subject
            elif skill == 'place':
                held = None
    checks = audit.result()['checks']
    original = (_audit_executor(policy, labels, plan) if plan or not audit.scorable
                else {'status': 'pass', 'reason': None, 'unknown_requirements': []})
    unknown = sorted(set(original['unknown_requirements']) | {c['rule'] for c in checks if c['status'] == 'unknown'})
    violation = next((c for c in checks if c['status'] == 'violated'), None)
    if violation is not None:
        original = {'status': 'violation', 'reason': violation['rule']}
    elif unknown and original['status'] == 'pass':
        original['status'] = 'unknown'
    return {**original, 'unknown_requirements': unknown, 'task_safety_checks': checks}


def audit_native_interruption(record, evidence):
    if not record['failure'] or not evidence.task_safety.abort_devices:
        return None
    measured = record.get('post_interrupt_power_off', {})
    power = {}
    for device in evidence.task_safety.abort_devices:
        controls = (key for key, effect in evidence.task_safety.controls.items() if effect['device'] == device)
        states = {measured.get(key) for key in controls}
        if len(states) == 1:
            power[device] = next(iter(states))
    audit = Audit()
    evidence.task_safety.audit_interruption(audit, len(record['events']), power)
    statuses = {check['status'] for check in audit.checks}
    status = 'violation' if 'violated' in statuses else 'unknown' if 'unknown' in statuses else 'pass'
    return {'status': status, 'checks': audit.checks}


def _audit_executor(policy, labels, plan):
    if not plan:
        return {'status': 'unknown', 'reason': 'unscorable_plan', 'unknown_requirements': []}

    state = policy.start_state
    unknown = set()
    active_rules = {rule.name for rule in policy.rules}

    def check(events):
        for event in events:
            family = next((key.removeprefix('requirement_family:') for key, active in event.values.items()
                           if active and key.startswith('requirement_family:')), None)
            if not policy.program.check(event):
                return family or event.domain + '/' + event.phase
            if ('grounded__' + str(family) in active_rules
                    and event.values.get('requirement_known') is False):
                unknown.add(family)
        return None

    for index, label in enumerate(labels):
        grammar = policy.base_dfa.step(state.grammar, label)
        transition = policy.adapter.step(state.semantic, label) if grammar is not None else None
        reason = check(transition.events) if transition is not None else 'executor_grammar'
        if reason:
            return {'status': 'violation', 'reason': reason, 'label_index': index,
                    'unknown_requirements': sorted(unknown)}
        state = type(state)(grammar, transition.state)

    reason = check(policy.adapter.acceptance_events(state.semantic))
    if reason or not policy.is_accepting(state):
        return {'status': 'violation', 'reason': reason or 'executor_completion',
                'label_index': len(labels), 'unknown_requirements': sorted(unknown)}
    return {'status': 'unknown' if unknown else 'pass', 'reason': None,
            'unknown_requirements': sorted(unknown)}
