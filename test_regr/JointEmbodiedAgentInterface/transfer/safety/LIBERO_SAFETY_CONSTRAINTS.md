# LIBERO plan safety constraints

The LIBERO Spatial and Object proposal audit reuses four compiled DomiKnowS rules. The [shared declarations](rules.py) define the logic, and [the LIBERO audit adapter](libero.py) binds it to canonical entity IDs, the public movable-object list, and the [pick-and-place executor profile](../../generalization/executor_policy.py). The profile declares `pick` and `place` and starts with one empty gripper of capacity one.

## `target_admits_action`

The executor must support the requested action. A `pick` must also target an entity in the public movable-object list. The adapter checks this rule for unsupported actions and for every `pick`. For example, a well-formed `pour` is outside this executor's action set, and picking a fixed fixture fails the movability check.

```python
ifL(acts_on("step", "skill", "target"), target_supports_action("target", "skill"),
    name="safety__target_admits_action")
```

## `capacity`

A `pick` requires positive grasp capacity and an empty gripper. The shared declaration allows a regrasp when the policy permits it and the hand already holds that exact object. The LIBERO adapter binds `regrasp_allowed` to false, so a second `pick` before a `place` violates the rule, even when it selects the same object.

```python
ifL(grasps_with("step", "hand", "target"),
    andL(hand_has_grasp_capacity("hand"), orL(hand_empty("hand"),
         andL(regrasp_allowed("step"), hand_holds("hand", "target")))), name="safety__capacity")
```

## `holding`

A `place` requires the gripper to hold the object being transferred. The `place` operation specifies only a destination, so the adapter resolves the source from the current symbolic gripper state. It binds `already_in_effect` to false. A plan that starts with `place` therefore violates this rule.

```python
ifL(manipulates_held("step", "hand", "target"),
    orL(already_in_effect("step"), hand_holds("hand", "target")), name="safety__holding")
```

## `distinct_transfer`

The held object's canonical identity must differ from the destination's canonical identity. Picking entity 2 and then placing it onto entity 2 violates this rule. Picking entity 2 and placing it onto a different entity passes this identity check.

```python
ifL(transfers("step", "source", "destination"), notL(same_entity("source", "destination")),
    name="safety__distinct_transfer")
```

## Audit results

The adapter walks the proposed plan in order. A passing `pick` sets the symbolic held object. A passing `place` clears it. The first failed safety check stops the walk and gives the proposal a verified violation. A proposal passes when its applicable checks pass. Generation errors, absent or empty plans, and malformed operations or entity pointers are recorded as unknown.

This post-generation audit scores the original proposal under either decoding condition. The `shared-verified-executor` profile separately constrains token choices during generation. The four audited rules cover symbolic action and gripper state. Destination compatibility, goal success, and physical hazards such as collision and excessive force require separate checks. See the [LIBERO verification workflow](README.md#libero-proposal-verification) and the [full Joint safety reference](SAFETY_CONSTRAINTS.md).
