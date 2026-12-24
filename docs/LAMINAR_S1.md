# Individual three-depth S1 node extraction for GBB

Exploratory Python extension for the supplied December 20 GBB tree. It adds files only. It does not change model parameters, D14, existing training defaults or the source dataset. CPU processing, no FreeSurfer, FSL, MATLAB, WSL or GPU required. Run from the repository root.

## Windows pilot

Extract the ZIP into the existing GBB root. Use a fresh output directory for each fold. A dedicated Python environment isolates image processing from ongoing training.

```powershell
Set-Location G:\Projects\AI\GBB
python -m venv .venv-s1
$py = ".\.venv-s1\Scripts\python.exe"
& $py -m pip install -r requirements-laminar.txt pytest
$env:ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS = "2"
& $py -m pytest -q tests/test_laminar_s1.py
& $py -m examples.laminar_phantom

$root = "G:\Projects\AI\data\dresbach_dataset"
$work = "G:\Projects\AI\data\gbb_s1_pilot"
& $py -m gbb.scripts.laminar_s1 discover $root --out "$work\plans"
Get-Content "$work\plans\sub-15\manifest.json"
Get-Content "$work\plans\sub-15\*_design.tsv"

& $py -m gbb.scripts.laminar_s1 process "$work\plans\sub-15\manifest.json" --localizer 1 --allow-nominal --out "$work\pilot15"
Get-Content "$work\pilot15\result.json"
```

Discovery reads the header of each NIfTI. The phantom uses a temporary folder. Processing reads a full 4D run into RAM and writes compressed NIfTIs. Plan for several GB of RAM per process and multiple GB of output per participant. Start with one participant. Do not put these outputs or local paths under version control. To repeat discovery use a new plans folder. An incomplete folder is never taken as a successful run. Only result.json indicates full completion.

## What was observed in ds005238 v1.0.0

| Participants | Task runs per person | Use |
|---|---:|---|
| 05, 06, 09, 10 | 1 | Exploratory maps only if task-localized on the same run |
| 07, 14 | 2 | Localization plus replication, or use independent anatomy |
| 15, 16, 17, 18 | 3 | Pilot with disjoint localization, fitting and evaluation |
| 12 | 4 | Five digits, with two repetitions per digit per run |

11 participants, 24 runs. The supplied tree shows no event files, resting scans, field maps, signed UNI or tissue labels. Only the first five participants in numeric order have whole-brain anatomy. Sub-14 has one high-resolution INV2. Session names vary. Discovery checks the dataset DOI, uses the observed sessions and run numbers, and uses the high-resolution INV2 repeated scans present. No demographic covariates are used.

See ds005238_inventory.csv. I checked the clock and schedule code against the 24 public JSON files with placeholder headers carrying their dcmmeta_shape. No real voxel data were processed here. Actual headers are read on your workstation.

## Timing is a scientific input

The public sidecars have RepetitionTime 2.2697 s. The recorded time.samples.AcquisitionTime sequence implies an average same-contrast interval around 3.873 s. Use the timestamps. NIfTI TR is the mean retained interval. NPZ times_s are relative to the first saved raw frame, and the exported TSV is shifted to the first retained CBV sample. A negative onset is possible. The header TR alone cannot reconstruct the interleaving. The acquisition times are volume timestamps, with no slice-specific correction.

I transcribed the colour key, block orders and onset conventions from [Supplementary Fig. S1 and Table 1](https://pmc-oa-opendata.s3.amazonaws.com/PMC13034615.1/IMAG.a.1157_supp.pdf). Patterns 4 and 5 begin at 0 s, the other patterns begin at 30 s. Nominal blocks last 30 s with 30 s rest. Individual scanner synchronization, actual interruptions and trigger offsets remain unknown. The authors' [stimulation scripts](https://github.com/sdres/s1Anfunco/tree/main/code/stimulation) refer to run-specific design files. The published illustration and the example Presentation script do not uniquely establish actual onsets. Do not use nominal timings as measured logs. For sub-06 and sub-07 run 1 the start of the first task block is lost during trimming.

By default missing events block processing. The flag --allow-nominal explicitly opts into the figure reconstruction for exploratory use. Prefer actual logs. To override, replace each relevant runs[i].events object in the manifest with a table spec below. Editing an exported design preview alone has no effect. Verify acquisition trigger zero and condition order. If necessary, compare a prespecified range of shifts on localization data only, then freeze the choice. Never tune timing on the final evaluation run.

## Processing and review

1. Use the first three retained non-nulled frames of the chosen localization run as a common reference. Realign non-nulled frames with rigid SimpleITK correlation registration. Interpolate small rigid-motion parameters and BOLD onto bracketed nulled timestamps. Remove three initial pairs and any unbracketed nulled sample. The authors' [split](https://github.com/sdres/s1Anfunco/blob/main/code/analysis/func/01-0_mocoCoregistration.py) starts with non-nulled data. Odd frame counts are expected. This implementation differs from their independent motion correction and temporally upsampled procedure.
2. Form the nulled-to-BOLD ratio. Export −100 × (ratio / temporal mean ratio − 1) so blood-volume increases tend to be positive. These are relative, CBV-sensitive changes. There is no conversion to absolute CBV. Inspect the motion TSV. Values over 0.5 mm FD (50 mm rotation radius) are censored from localization and window loading. More than 25% stops processing. No interpolated training windows span excluded frames. FD approximates paired motion and cannot detect all within-pair changes. There is no field-map correction, slice-wise motion correction or physiological regression.
3. Fit condition-specific double-gamma regressors, intercept, linear/quadratic drift and motion to the localizer. The default BOLD fingerprint follows the study's higher-SNR localization strategy. It can contain venous bias. Compare with localizer_contrast set to cbv. D1 and D5 in sub-12 enter the GLM. Only shared D2–D4 contrasts define the group fingerprint. The saved CBV series is not HRF-convolved or temporally filtered. Motion nuisance regression here is for localization only.
4. Rigidly align and average the high-resolution INV2 magnitude images, estimate N4 bias and create an exploratory four-class multi-Otsu tissue map. The ascending intensity assumption is fallible. The archive has magnitude inversions and lacks the phase information needed for a standard signed MP2RAGE UNI reconstruction. Rigid MI registration aligns an EPI contrast proxy to the anatomy. Check epi_reference.nii.gz against anatomy_in_epi.nii.gz in the same grid, particularly both banks of the sulcus. The scanner affine must provide plausible initial overlap. epi_to_anat.tfm maps EPI physical points to anatomical physical points in ITK LPS convention.
5. Without an explicit ROI the code proposes a local cortical territory around the strongest smoothed between-digit beta dispersion. It has no anatomical S1 classifier. It can pick M1, vessels, noisy edges or an adjacent digit area. Verify the right postcentral hand territory before interpreting any maps. The 15 mm default radius is a tuning choice. The participant-specific candidate should be inspected in all planes. Review tissue.nii.gz over anatomy.nii.gz, particularly false bridges and slab boundaries. Check the three PNG previews as a first pass. Do not use a pretty activation map as evidence of correct anatomy.
6. Solve a spacing-weighted 3D Laplace problem in the candidate gray ribbon with CSF at 0, WM at 1 and insulated side walls. Depth outside the ROI is −1. A graph restricted to GM assigns voxels to mid-depth anchors and contracts them into adjacent parent units. The automatic disk is applied to anchors to avoid clipping radial paths. This approximates cortical columns. The implementation uses harmonic depth, not curvature-corrected equivolumetric layering. An independently computed equivolumetric image can be supplied. The depths are measurement compartments and have no unique histological identities.
7. Ward clustering with graph adjacency combines centered, normalized response profiles and physical location. Functional weight is 0.6 by default. Three patches do not guarantee three unique digit preferences. Patch IDs are arbitrary. Subdivide after clustering at 1/3 and 2/3 normalized depth, excluding outer 8% on either side. Each native EPI voxel receives at most one label by high-resolution voting. Default minimum estimated coverage is 35%, winning vote share 55%, and minimum five voxels per node. These are exploratory heuristics. Neither the vote fraction nor nominal voxel count estimates independent resolving power. Sparse nodes stop output. Inspect alignment, motion, low SNR and observed depth support before changing thresholds.
8. Inspect result.json, run-level *_betas.tsv and *_cbv_betas.tsv. The profile cosine and preferred condition agreement use the same localizer contrast in an independent run. They are descriptive reproducibility measures. Reserve the final run for a frozen evaluation before inspecting it. For a strict blind workflow omit the test run from the tuning manifest and reprocess with the unchanged localizer and settings once frozen.

## Replace or refine anatomy

Edit the subject manifest. Use absolute paths with forward slashes in JSON. All supplied tissue, ROI and depth images must have exactly the first anatomy grid and affine.

```json
{
  "tissue": "G:/review/sub-15_tissue.nii.gz",
  "roi": "G:/review/sub-15_S1hand.nii.gz",
  "depth": null,
  "epi_to_anat": "G:/review/sub-15_epi_to_anat.tfm"
}
```

Use 0 for outside, 1 for CSF, 2 for GM and 3 for WM. The optional binary ROI must intersect GM in one connected territory. The tissue map needs both boundary tissue types outside this GM. Supply one area at a time. Depth conventions are 0 pial to 1 WM. To reverse an external convention use 1 minus depth inside the ribbon only. Omit epi_to_anat to estimate it. Review with a NIfTI viewer such as ITK-SNAP. Tissue correction can start with the generated tissue.nii.gz. Use a fresh --out folder after each revision.

## Cross-subject correspondence

After reviewing the pilot, process sub-16 with its own manifest. Keep the same conditions, area, hemisphere, localizer contrast and depth convention. Paths below assume the PowerShell variables above.

```powershell
& $py -m gbb.scripts.laminar_s1 process "$work\plans\sub-16\manifest.json" --localizer 1 --allow-nominal --out "$work\pilot16"
& $py -m gbb.scripts.laminar_s1 match "$work\pilot15" "$work\pilot16" --reference sub-15 --out "$work\match"
& $py -m gbb.scripts.laminar_s1 match "$work\pilot15" "$work\pilot16" --reference sub-15 --soft --out "$work\transport"
```

The cost combines spatial distance clipped at 15 mm and cosine distance between concatenated, condition-centered depth profiles. --weight sets the functional contribution. The default anatomical cue is only the configuration of patch centers in native RAS after centering. This cannot compensate for arbitrary rotation or folding. Supply a validated 4 × 4 common_affine (nested array mapping native EPI RAS mm to common RAS mm) and matching space names to improve this prior. For nonlinear surface registration replace the common coordinates in a copy of result.json with externally registered node coordinates and give the space a distinct name. No atlas normalization is implied. Use --weight 0 with independent ROIs for an anatomy-only clustering control and --weight 0 during matching for a purely spatial baseline.

The hard assignment mode matches equal numbers of parents to the reference via linear assignment, preserving each depth. The default reference is the medoid of the supplied group. For out-of-subject tests specify a reference chosen entirely on training participants. Group IDs are indices of that reference. correspondence.tsv reports the total assignment cost increase if each selected pair is forbidden. Higher is more distinctive. Flags (cost > 0.45 or gap < 0.05) are heuristic. Review flagged matches before interpretation. The algorithm always assigns equal-sized sets. The masks with group IDs stay in each participant's functional grid.

--soft with an explicit reference permits unequal patch counts and implements entropic unbalanced transport with uniform parent masses and KL penalties. transport.tsv repeats each parent link at corresponding depths. Relative row mass and ambiguity should both inform review. Row weights are not calibrated probabilities. Do not transfer an edge matrix as if correspondence were exact.

## Use with GBB

Each subject output root contains group_roi_mask.nii, columnar_mask.nii.gz and mask_metadata.json. The subject/NifTi subfolder follows the existing GBB filenames. Keep each subject separate. The original loader assumes one shared grid, uses a global TR and can collapse conditions. Native coordinates are not MNI. Do not use coordinate-based MNI injection or default BOLD preprocessing blindly.

The included gbb.data.laminar_windows.LaminarWindows provides the existing history/stimulus/future tuple via a PyTorch-compatible map-style dataset. Use the existing GBB Python environment with torch installed for training. In the pilot below run 1 supplies parcellation only.

```python
from gbb.data.laminar_windows import LaminarWindows
folder = r"G:\Projects\AI\data\gbb_s1_pilot\pilot15"
train = LaminarWindows(folder, [2], window_size=12, prediction_horizon=1)
test = LaminarWindows(folder, [3], window_size=12, prediction_horizon=1)
print(train.conditions, len(train), len(test))
print([tuple(x.shape) for x in train[0]])
```

No automatic model fitting is launched. The loader returns raw relative CBV and unconvolved stimulus fractions (impulses as event weights) at the retained sample grid. For fine-time stimulus simulation use exported events.tsv and actual times, not an upsampled copy of the input. All digit channels are included by default. Use all_conditions=False only if the omitted digits are handled separately. Configure the model's stimulus channels, TR, sensory target policy, haemodynamic head and normalization deliberately. A separate train-only scaling step may be appropriate. No run boundary or censor gap is crossed. Run-specific mean normalization uses all frames in a run, so these series are for offline analysis rather than causal online forecasting. A zero-based order permutation can reorder node columns into reference order. Avoid using the same data to learn matches and demonstrate parameter agreement.

## Extending to another dataset

The JSON manifest is the adapter boundary. Duplicate one generated manifest. Replace source paths and identities and remove ds005238 nominal events. All file paths are absolute or relative to the process working directory. Supply a T1-like first anatomy with reliable geometry. Set hemisphere, area, conditions, patches, localizer_contrast, and optional derivatives. Available run layouts are bold_first and nulled_first (alternating frames) or corrected (already processed, sign 1 or -1 required, localizer_contrast cbv). Provide VolumeTiming, scanner AcquisitionTime arrays, explicit times_s, or an explicitly verified raw_tr. Do not use this interleaved adapter for arbitrary variable-resolution acquisitions or separate acquisitions without first implementing a new reader. The loader rejects materially irregular intervals. Sidecar inheritance and full BIDS validation are outside this reader.

Examples for the events field follow. The onset origin is the first raw stored frame. Positive offset_s shifts all events later. Log times measured from a trigger before the first stored frame generally need a negative offset.

```json
[
  {"format":"table","path":"G:/events/run1_events.tsv"},
  {"format":"table","path":"G:/events/log.csv","condition":"finger","unit":"ms","offset_s":-2.0},
  {"format":"fsl","files":{"D2":"G:/events/index.txt","D3":"G:/events/middle.txt"}},
  {"format":"spm","path":"G:/events/multiple_conditions.mat"},
  {"format":"blocks","order":["D2","D3","D2","D3"],"start":30,"period":60,"duration":30},
  {"format":"sampled","path":"G:/events/task_stim.tsv.gz","json":"G:/events/task_stim.json"}
]
```

Tables require onset, duration and a condition column. Amplitude is optional. FSL files contain seconds, duration and amplitude. SPM support covers classic names/onsets/durations cell arrays in seconds, without modulators or MATLAB 7.3. Sampled stimuli require a headerless numeric table or NPY plus SamplingFrequency, StartTime and Columns. Use this adapter for piecewise constant stimuli, not arbitrary high-rate analogue signals. The fixed-block adapter never infers random orders. Single-condition or resting designs need a different validated fingerprint strategy.

## Evidence and limits

- [OpenNeuro ds005238 v1.0.0](https://openneuro.org/datasets/ds005238/versions/1.0.0) and [Dresbach et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13034615/). The paper used expert-corrected tissue segmentation. Its preprocessing and manual selection are not reproduced exactly here.
- [BIDS events](https://bids-specification.readthedocs.io/en/stable/modality-agnostic-files/events.html), [continuous recordings](https://bids-specification.readthedocs.io/en/stable/modality-specific-files/physiological-recordings.html), [FSL FEAT](https://fsl.fmrib.ox.ac.uk/fsl/docs/task_fmri/feat/user_guide.html), [SPM](https://www.fil.ion.ucl.ac.uk/spm/docs/manual/fmri_spec/fmri_spec/).
- [Kenshu ds003216](https://github.com/OpenNeuroDatasets/ds003216) varies timing and resolution. [Event-related VASO](https://openneuro.org/datasets/ds004539) illustrates a different design. Only the adapter interface is provided for such datasets.
- [Laplace depth](https://pmc.ncbi.nlm.nih.gov/articles/PMC6872107/) and [Ward clustering](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AgglomerativeClustering.html). No synthetic or real-data validation of the proposed thresholds is implied.

Before scientific use, quantify stability across swapped localizer runs, alternative segmentations, timing offsets, anatomical-only matching, shuffled digit identities, depth thresholds and patch counts. Evaluate mechanism recovery in synthetic data matched to the actual stimulus schedule, point spread and sampling before interpreting τ, drive or interactions.
