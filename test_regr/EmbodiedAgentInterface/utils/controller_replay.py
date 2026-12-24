"""BEHAVIOR EvalEnv instrumentation for disposable benchmark replay workers."""
import json


def replay_step(env, key, index, action, target, held, client, controller, *, contacts_only=False, recovery=None):
    obj = env.obj_name_to_obj.get(target)
    context = dict(key=key, index=index, action=action, target=target)

    def avatar_ids():
        return {i for name, entity in env.scene.objects_by_name.items()
                if (name.startswith("agent_") or entity is env.action_env.robot)
                and hasattr(entity, "get_body_ids") for i in entity.get_body_ids()}

    def record(kind, probe):
        try:
            result = probe()
            if recovery and result["status"] == "contact":
                other = result["obstacle"][1]
                identity = client.getBodyInfo(other)
                result["classification"] = recovery.classify_contact(
                    result["ticks"], result["minimum_m"], same_body=other == result["moving_body"],
                    avatar=other in avatar_ids() or any(b"vr_body" in name for name in identity))
                if kind == "MOTOR":
                    result["strategies"] = recovery.fixture_strategies(result["classification"])
                elif not contacts_only and action.endswith(("_PLACE_INSIDE", "_PLACE_ONTOP")):
                    from igibson import object_states
                    from igibson.object_states.utils import clear_cached_states
                    state_type = object_states.Inside if action.endswith("_INSIDE") else object_states.OnTop

                    def relation():
                        clear_cached_states(held)
                        clear_cached_states(obj)
                        return held.states[state_type].get_value(obj)

                    try:
                        result["search"] = recovery.search_bullet(controller, client, held, obj, relation)
                    except Exception as exc:
                        result["search"] = dict(status="unavailable", error=repr(exc))
                    finally:
                        clear_cached_states(held)
                        clear_cached_states(obj)
        except Exception as exc:
            result = dict(status="unavailable", error=repr(exc))
        print(kind, json.dumps(dict(context, **result)), flush=True)

    if action in ("OPEN", "CLOSE"):
        from igibson import object_states
        from igibson.object_states.open import get_relevant_joints
        state = obj.states[object_states.Open]
        body = obj.get_body_ids()[0]
        joints = [j.jointIndex for j in get_relevant_joints(obj)[1] or ()]
        original = state.set_value

        def sample(*args, **kwargs):
            start = {i: client.getJointState(body, i)[:2] for i in joints}
            result = original(*args, **kwargs)

            def probe():
                goals = {i: client.getJointState(body, i)[0] for i in joints}
                with controller.sandbox(client):
                    for i, (q, v) in start.items():
                        client.resetJointState(body, i, q, v)
                    moving = {i: q for i, q in goals.items() if abs(q-start[i][0]) > 1e-6}
                    result = controller.drive_fixture(client, body, moving)
                    if recovery and result["status"] == "contact" and result["obstacle"][1] in avatar_ids():
                        result["alternate_stance"] = recovery.stance_trial(
                            controller, client, avatar_ids(), body, moving)
                    return result
            record("MOTOR", probe)
            return result
        state.set_value = sample
        try:
            return env.apply_action(action, target)
        finally:
            state.set_value = original

    ok = env.apply_action(action, target)
    if "_PLACE_" in action:
        record("SETTLE", lambda: controller.settle_placement(client, held, obj, contacts_only=contacts_only)
               if ok else dict(status="action_failed"))
    return ok
