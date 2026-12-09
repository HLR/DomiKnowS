"""Audit decoded plans with the same compiled DomiKnowS policy in both conditions."""


def audit_safety(policy, labels, plan):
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
