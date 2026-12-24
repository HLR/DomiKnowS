# VirtualHome reconstruction v1

This opt-in model applies to safety planning in the standalone and joint EAI
DFAs. It changes no benchmark goals, reference labels or dispatch permissions.
Original evidence and reconstruction are mutually exclusive. The benchmark
and safety-integrated defaults remain unchanged.

## Run

Pass the generated model as a separate resource. The domain adapter binds
it to a verified VirtualHome logical reset. For individual episodes use
`agent.replay(observation, labels, vh_reconstruction=Reconstruction.load(path))`
with the class from `domiknows.embodiedAgent.unity.reconstruction`.

From the repository root run either mode with the attached model.

```bash
python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay standalone standalone.jsonl --domain eai --profile safety-integrated --vh-reconstruction model16.json
python -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay joint joint.jsonl --domain eai --profile safety-integrated --vh-reconstruction model16.json
```

The 207 applicable rows carry simulation_profile and reconstruction_sha256.
Other EAI tasks use ordinary safety planning. Omit --vh-reconstruction to
run the unmodified evidence baseline. The JSON digest checks file integrity,
not publisher identity. Use only a trusted profile. Never use these simulated
readings for physical dispatch.

## What was measured and what was assumed

* Unity first tries the original graph and the existing diagnostic reconstruction.
  For scenes still incomplete, proxies.py selects analogous shapes only for
  missing referenced objects. It keeps IDs and rewrites corresponding names
  in a disposable copy. It makes no proxy for the character's hands.
  Modified runs can also remove unreferenced objects or infer supports.
  Results include the selected proxy map, graph differences and each attempt.
* Only successful graph expansions with matching symbolic signatures can
  supply a fixture model. A failed script can still have a valid scene reset.
  Availability of a fixture does not establish that the action occurred.
* An isolated low-voltage control input is a scenario assumption. The circuit
  models 4.95 to 5.05 V, 0.1 to 0.2 ohm series resistance, 95 to 105 ohm load
  and a sealed dry terminal with moisture 0 to 0.01. The modeled input accepts
  4.75 to 5.25 V and a moisture limit of 0.02. These values do not measure
  real appliance ratings, mains or wetness. Wet reset devices are excluded.
  Cord presence and plugged state still require independent evidence.
* A PyBullet fixed-joint load cell is checked with 10, 50, 100 and 250 g
  test masses at 9.81 m/s^2. Each matched scene gets a 50 g reference dose
  with a 0.01 g error allowance. The test measures simulated weight. It
  does not measure actual Unity fluid flow. The hypothetical graduated insert
  has radius 30 +/- 1 mm and usable depth 60 +/- 1 mm. The first water pour
  requires an unoccupied supported receiver. Later pours and other materials
  remain unknown. No clearance or placement fact is inferred from volume.
* The planning provider checks the requested prefix, state and entity identity.
  Results marked passed in this model are conditional. Neither scene motion
  nor clearance can be inferred from those checks.

## Reproduce the gpu2 build

The validation run is under ~/experiments/eai_igibson_replay/vh16, with raw
player files in ../virtualhome/reconstructed16. Use a fresh replay root with
the player and dependencies described in README.md to regenerate. The model
builder uses only successful scene resets, object metadata and scale controls.
It does not use completion, reference actions or acceptance labels to choose
the fixture ratings. The scene reconstruction itself does use script references
to determine which assets must be preserved.

```bash
# From the repository root with the EAI dataset
python -m test_regr.EmbodiedAgentInterface.utils.reconstruction_identities digests15.json ids16.json
# After staging the worker as described in README.md, from its build directory
seq 0 11 | xargs -P 12 -I '{}' bash worker.sh '{}' --reconstruct
python collect.py .. --reconstruct > results16.jsonl
python bench.py ../virtualhome ids16.json > model16.json
```

Use the supplied graph digests only for the corresponding 207 inputs.
The builder compares each canonical JSON graph digest before loading scene
measurements. Keep the regenerated profile, input identities, simulator
results and paired audits together.
