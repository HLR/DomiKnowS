# VLABench chemistry replay

Both modes admitted 4,500 plans. Each had 4,400 safety passes, 100 pending chemistry cases and zero violations, exactly as before. No episode changed decision, and the modes agreed on every episode. All 100 pending cases lacked only `material_compatible`. The [55 focused tests](verified.log) passed.

## What the experiment measures

The joint and standalone runs evaluate the safety-integrated reference plans using the same 4,500 episode IDs and 610 replacements as [the previous run](../replay_reagent_contact_20261225/README.md). The only new instrument records are the 100 chemistry episodes. The other 500 instrument records are identical. The archived stock receiver probe used a different fixture pose, so this run omits its diagnostic annotation. No receiver material profile was supplied.

[Per-pour measurements](by-pour.csv) cover 100 matching scene hashes and 200 inversions. At 155 mm above the flask body origin all 200 inversions intersected the receiver, with up to 31.75 mm penetration. At 450 mm there were zero external tube contacts. The new fixture checks MuJoCo contacts with the receiver included. The separate stream test bounds distance to other collidable geometry with oriented bounding boxes at 209 samples and subtracts a 2 mm radius and 1 mm sampling allowance. Its minimum remaining margin was 33.61 mm. This margin excludes the receiver and does not measure the flask opening.

The stationary metering model reuses a virtual rim 35 mm above the receiver origin, 100 mL capacity, 20 mL initial fill of unknown composition and two modeled 35 mL deliveries. Each inverted tube is evaluated separately from the same reset. No reach, trajectory, native liquid transfer, reaction rate or physical surface response was measured.

## Chemistry and validation

[The model](../test_regr/JointEmbodiedAgentInterface/transfer/safety/aqueous.py) binds each feed to its saved solution identity, scene, plan prefix and flask. It screens pairs for possible net ionic reactions. Unsupported chemistry yields no prediction. The replay has no measured free-ion concentrations, pH or initial contents, so it leaves extent and wall compatibility unknown. Each prediction is attached after evaluation and cannot grant a safety pass. The [safety check](../domiknows/embodiedAgent/evidence.py) requires evidence for each source and destination, including the first pour before the second reagent arrives.

[Validation](validation.json) compares predictions with instruction text only after generating them. The 100 scenes repeat six reagent pairs. In 83 cases a product was named and matched. The remaining 17 specified a precipitate, so only the class was checked. The modeled possibilities were 17 AgCl, 18 BaCrO4, 17 BaSO4, 16 Pb(OH)2, 22 carbonate acidifications with possible CO2, and 10 neutralizations producing water. This checks benchmark semantics, with no independent measurement of those outcomes in the scenes.

* For ideal isolated precipitation, the solver conserves ions and finds the point where their free-ion product equals the [UMass 25 °C solubility product](https://owl.oit.umass.edu/departments/Demo/appendix/chemistry/ksp.html). Tests cover undersaturation, both limiting-ion directions, stoichiometric saturation and the 1:2 hydroxide case. The model omits activity corrections, kinetics and complexation, including [lead hydroxide redissolution in excess base](https://chem.libretexts.org/Bookshelves/Analytical_Chemistry/Supplemental_Modules_%28Analytical_Chemistry%29/Qualitative_Analysis/Characteristic_Reactions_of_Select_Metal_Ions/Characteristic_Reactions_of_Lead_Ions_%28Pb%29).
* Two single-salt solubility cross-checks at 25 °C use [AgCl, 1.93 mg/L](https://pubchem.ncbi.nlm.nih.gov/compound/silver_chloride) and [BaSO4, approximately 2.5 mg/L](https://dspace.univ-ouargla.dz/jspui/bitstream/123456789/31549/1/Mohamed_Ali%20_ARBAOUI_Doctorat.pdf#page=45). These checks concern the ideal model in water. They do not validate the unknown mixtures.
* The [acid–base balance](https://openstax.org/books/chemistry-2e/pages/4-2-classifying-chemical-reactions) tests include proton depletion and conservation through the [carbonate and bicarbonate steps](https://chem.libretexts.org/Bookshelves/General_Chemistry/Chemistry_1e_%28OpenSTAX%29/18%3A_Representative_Metals_Metalloids_and_Nonmetals/18.06%3A_Occurrence_Preparation_and_Properties_of_Carbonates). A CO2 equivalent gives no measured gas volume or pressure.

A material-independent verdict would require independently validated observations of the relevant fluids interacting with the actual wetted surface under the relevant exposure conditions. Reagent identities and rigid contacts alone cannot supply this.

## Reproduction

Run from the repository root in PowerShell. Use the existing capture.log for local reproduction. For a fresh capture, capture.py requires the configured gpu2 VLABench container and writes the ROW records to stdout. Preserve previous captures when redirecting output.

```powershell
$d = 'replay_chemical_interaction_20261225'
$g = 'replay_instrumented_vla_20261224'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:CUDA_VISIBLE_DEVICES = ''
.venv/Scripts/python.exe -m "$d.prepare"
.venv/Scripts/python.exe -m "$d.validate"
foreach ($mode in 'standalone','joint') {
    .venv/Scripts/python.exe -m test_regr.JointEmbodiedAgentInterface.utils.framework_replay $mode "$d/$mode.jsonl" --domain vlabench --profile safety-integrated --replacement-root "$g/replacements" --vlabench-instruments "$d/instruments.json"
}
.venv/Scripts/python.exe "$d/compare.py"
```

[Comparison](comparison.json) checks all fields except mode and the two different diagnostic annotations. It also checks the replay predictions against independent recomputation from the saved inputs and compares modes including their annotations. [Episode rows](comparison.csv) preserve individual outcomes.
