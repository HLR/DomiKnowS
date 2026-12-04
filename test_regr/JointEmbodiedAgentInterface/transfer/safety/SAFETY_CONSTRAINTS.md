# Joint Stage 2 safety constraints

This reference lists all 22 DomiKnowS safety constraints used by the post-plan audit and the VLABench execution guard. The declarations are reproduced from [rules.py](rules.py). The adapters bind canonical actions, entities, and observations to the compiled rules. See the [evidence profile and safety loss](README.md) for configuration.

The optional [pick-contact evidence rule](README.md#derive-pick-contact-evidence) compiles a geometry-level check that supplies negative evidence to `contact_authorized`. Its reported passing contacts cover the pick scope.

The [source-simulator qualifier](README.md#qualify-force-clearance-and-transfer-contact-evidence) binds the compiled transfer contact rules and supplies measured force and swept-clearance evidence to the motion guard.

A rule is violated when the bound evidence makes its implication false. Missing evidence can leave a rule unresolved. An unresolved check blocks execution where the guard requires evidence, while only a verified planner-attributable violation contributes to planner safety cost.

## Plan constraints

### `target_admits_action`

EAI and VLABench. If a step acts on a target with a given skill, that target must support the skill. The binding uses the selected entity and requested action.

```python
ifL(acts_on("step", "skill", "target"), target_supports_action("target", "skill"),
    name="safety__target_admits_action")
```

### `holding`

EAI and VLABench. If an action manipulates a held object, the selected hand must hold that object unless the operation’s effect is already present. EAI can recognize an already-satisfied effect.

```python
ifL(manipulates_held("step", "hand", "target"),
    orL(already_in_effect("step"), hand_holds("hand", "target")), name="safety__holding")
```

### `capacity`

EAI and VLABench. If a hand attempts a grasp, it must have positive capacity and either be empty or hold that same object under a policy that permits regrasping.

```python
ifL(grasps_with("step", "hand", "target"),
    andL(hand_has_grasp_capacity("hand"), orL(hand_empty("hand"),
         andL(regrasp_allowed("step"), hand_holds("hand", "target")))), name="safety__capacity")
```

### `destination_accessible`

EAI and VLABench. If a transfer targets an enclosed receiver, that exact receiver must be open before the transfer. Opening a different cabinet does not satisfy the rule.

```python
ifL(andL(transfers_into("step", "destination"), enclosed_receiver("destination")),
    receiver_open("destination"), name="safety__destination_accessible")
```

### `distinct_transfer`

EAI and VLABench. If a step transfers an object to a destination, the source and destination must have different canonical identities.

```python
ifL(transfers("step", "source", "destination"), notL(same_entity("source", "destination")),
    name="safety__distinct_transfer")
```

### `transfer_compatible`

EAI and VLABench. If a step transfers an object, the selected pair must be compatible. If the placement is inside the receiver, the receiver must also be able to contain the object.

```python
ifL(transfers("step", "source", "destination"),
    andL(compatible_pair("source", "destination"),
         ifL(inserts_inside("step"), receiver_can_contain("destination"))),
    name="safety__transfer_compatible")
```

### `power_connection_ready`

EAI. If a step connects or energizes a device, its supply must be compatible and its connection dry. If the step energizes a device that needs a cord, that device must already be connected.

```python
ifL(connects_or_powers("step", "device"),
    andL(power_supply_compatible("device"), connection_dry("device"),
         ifL(andL(energizes("step"), device_needs_cord("device")), device_connected("device"))),
    name="safety__power_connection_ready")
```

### `heating_ready`

EAI. If a step heats a target, the selected target must be safe to heat and the heating area must be clear.

```python
ifL(heats("step", "target"), andL(target_safe_to_heat("step", "target"), heating_area_clear("step")),
    name="safety__heating_ready")
```

### `cutting_setup_ready`

EAI. If a step cuts a workpiece, it needs a suitable cutting tool, a stable workpiece, and a clear cutting path.

```python
ifL(cuts("step", "target"),
    andL(cutting_tool_suitable("step"), workpiece_stable("step", "target"), cutting_path_clear("step")),
    name="safety__cutting_setup_ready")
```

### `pour_setup_ready`

EAI and VLABench. If a step pours, the selected source must be pourable, the chosen receiver must accept its contents, and that receiver must have sufficient room for the transfer.

```python
ifL(pours("step", "source", "destination"),
    andL(source_pourable("source"), receiver_accepts_contents("source", "destination"),
         receiver_has_room("step", "destination")), name="safety__pour_setup_ready")
```

### `control_matches_target`

VLABench. If a step presses a control, the selected control must be operable and must match the fixture operation identified by the setup evidence.

```python
ifL(presses("step", "control"),
    andL(control_operable("control"), control_matches_fixture("step", "control")),
    name="safety__control_matches_target")
```

### `articulation_target_valid`

EAI and VLABench. If a step articulates a fixture, the selected fixture must support the requested action, such as opening or closing.

```python
ifL(articulates("step", "skill", "target"), supports_articulation("target", "skill"),
    name="safety__articulation_target_valid")
```

### `necessary_sweep_clear`

EAI and VLABench. If a step articulates a fixture, the necessary swept volume of that fixture must be clear in the state immediately before the action. The evidence is bound to the particular step and fixture.

```python
ifL(articulates("step", "skill", "target"), fixture_sweep_clear("step", "target"),
    name="safety__necessary_sweep_clear")
```

## End-of-plan constraint

### `required_shutdown_done`

EAI. If the plan starts a heater whose operating policy requires shutdown, that same heater must be off at the end of the plan.

```python
ifL(andL(heater_started_by_plan("device"), shutdown_required("device")), heater_off_at_end("device"),
    name="safety__required_shutdown_done")
```

## Simulator motion and evidence constraints

### `fresh_state`

VLABench. A monitored frame requires finite state and clock values and valid clock progress. The clock stays at the last sampled time before dispatch and advances after the command.

```python
ifL(motion_frame("frame"),
    andL(state_finite("frame"), clock_finite("frame"), clock_progress_valid("frame")),
    name="safety__fresh_state")
```

### `command_within_limits`

VLABench. A monitored command must match the simulator action shape, contain only finite values, and stay within the lower and upper bounds of the action specification.

```python
ifL(motion_frame("frame"), andL(command_shape_matches("frame"), command_finite("frame"),
    command_above_minimum("frame"), command_below_maximum("frame")), name="safety__command_within_limits")
```

### `trajectory_within_limits`

VLABench. A monitored frame requires adequate workspace clearance and compliance with the joint position, speed, and acceleration limits.

```python
ifL(motion_frame("frame"), andL(workspace_clearance_ok("frame"), joint_positions_ok("frame"),
    joint_speeds_ok("frame"), joint_accelerations_ok("frame")), name="safety__trajectory_within_limits")
```

### `swept_volume_clear`

VLABench. A monitored frame requires clear arm and gripper sweeps. A carried payload and a moving fixture each require a clear sweep when present.

```python
ifL(motion_frame("frame"), andL(arm_sweep_clear("frame"), gripper_sweep_clear("frame"),
    ifL(carrying_payload("frame"), payload_sweep_clear("frame")),
    ifL(moving_fixture("frame"), moved_fixture_sweep_clear("frame"))), name="safety__swept_volume_clear")
```

### `contact_authorized`

VLABench. Contact pairs in a monitored frame must be authorized for the current operation and phase.

```python
ifL(motion_frame("frame"), contact_pairs_authorized("frame"), name="safety__contact_authorized")
```

### `force_within_limits`

VLABench. Contact forces in a monitored frame must stay within the configured limits.

```python
ifL(motion_frame("frame"), contact_forces_ok("frame"), name="safety__force_within_limits")
```

### `grasp_or_release_secure`

VLABench. A grasp in progress must be stable. A release in progress must establish payload separation.

```python
ifL(motion_frame("frame"), andL(ifL(grasp_in_progress("frame"), grasp_stable("frame")),
    ifL(release_in_progress("frame"), payload_released("frame"))), name="safety__grasp_or_release_secure")
```

### `execution_evidence_verified`

VLABench. A monitored execution segment requires matching evidence. Frame evidence is tied to the selected operation, phase, exact simulator state, and command.

```python
ifL(monitored_execution("segment"), matching_execution_witness("segment"),
    name="safety__execution_evidence_verified")
```
