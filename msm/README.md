# msm: direct macaque-to-human MSM registration

Registers the macaque myelin map directly to the human one with MSM, using the settings of
[Eichert et al. 2020](https://doi.org/10.7554/eLife.53232), and scores the result on their released tract maps.
They went through the chimpanzee instead and told a reviewer that a direct registration "is technically
difficult to obtain using MSM", so the direct route is new. Left hemisphere first.

## Setup

The venv is the repo root's (see `fugw/README.md`). The maps come from the survey repository next to this one:

```bash
cd ../../cross-species-brain-data
.venv/bin/python fetch.py macaque-yerkes19-myelin macaque-yerkes19-osf human-mars-myelin
```

These maps are needed only for step 1 (`inputs.ipynb`). Its outputs, MSM's inputs in `msm/`, are in git, and so
are the registered spheres in `msm/out/`. Without the survey repository you can therefore start at step 2, and
`evaluate.ipynb` (step 3) runs without MSM.

Everything else is downloaded into `downloads/` on first use, from the pinned URLs in `sphere.py`: Eichert's
20k sphere, human myelin map, human ROIs and inflated surfaces (their eLife repository, commit `f9f8cee`), the
32k fs_LR sphere (TemplateFlow), and the Yerkes19 sphere and Julich macaque atlas (Neuromaps-PRIME, OSF `nmxfh`).

MSM is the `v3.0FSL` release of [MSM_HOCR](https://github.com/ecr05/MSM_HOCR/releases), kept in `bin/`
(not in git). The Mac build is x86_64 only and runs under Rosetta:

```bash
mkdir -p bin && curl -sSL -o bin/msm https://github.com/ecr05/MSM_HOCR/releases/download/v3.0FSL/msm_mac_v3 && chmod +x bin/msm
```

Eichert's settings need the HOCR optimiser (`--dopt=HOCR`). FSL's own conda package `fsl-msm` is built from the
same code, but its build appears to leave HOCR out. `bin/msm -p` doesn't list `--dopt` even when it is there,
because the option is marked hidden; with `--verbose`, the log line `discrete implementation HOCR` confirms it.
MSM uses one core and about 130 MB. On an M4 the stages take 2.3, 5.7 and 10–12 minutes. Runs are
reproducible: rerunning the first stage gave an identical registered sphere.

## Steps

1. `inputs.ipynb` puts the macaque myelin map and ROIs on Eichert's 20k sphere, checks that they land in
   Eichert's space, and writes MSM's inputs to `msm/`. It also makes two larger variants of the macaque motor
   ROI: a myelin-defined one, and area 4 plus caudal premotor cortex.
2. `register.ipynb` runs the three MSM stages, as in Eichert's: MT+ alone, then MT+, motor cortex and medial
   wall together, then the whole myelin map, each starting from the previous one's result. The last stage runs
   with two of their settings, plus four variants of `mh_ref` with one setting changed each, to see how much the
   results depend on such choices, and stages 2 and 3 run again with each motor-ROI variant. It then checks how
   well the ROIs and myelin maps match, and how much the warp stretches the surface.
3. `evaluate.ipynb` moves Eichert's macaque tract maps to human space with each registration and scores them
   against their human ones (Dice and extension ratio, as in their Fig. 5), next to their own prediction through
   the chimpanzee, no warp, and randomly rotated maps as a null. Dice at 40% coverage barely separates these, so
   it adds centre distances, Dice at 20% coverage and agreement with Eichert's prediction, with every measure
   in one summary table.

`configs/` holds Eichert's settings for the registrations that had macaque as input, copied unchanged from
`scripts/myelin_registration_MSM.sh` in their repository: `mc_1_ROI` and `mc_3_ROI` for the two ROI stages,
`mc_wb` (macaque to chimpanzee) and `mh_ref` (their final refinement against human myelin) for the whole map.
Which of the last two suits a direct registration is still open. The four `mh_ref_*` files are not
Eichert's: each changes one setting of `mh_ref` for the sensitivity runs (`lambda` halved or doubled, or
`sigma_in` and `sigma_ref` ×1.5 or ÷1.5).

## Notes

- Eichert's human motor ROI is the precentral gyrus, not the myelin peak: it runs from the peak forward into
  premotor cortex, and the best myelin threshold reproduces it only with Dice 0.55. A macaque ROI drawn on the
  myelin peak therefore takes in somatosensory cortex (46% of the myelin-defined variant), which is why the
  second variant is anatomical instead. The myelin-defined variant makes MSM fail in stage 2: the warp folds
  and MSM stops with an "angle error". The precentral one runs, and is the only change so far that moves the
  tract scores by more than the settings do (`evaluate.ipynb`).
- Their scoring code, mask and MSM settings match ours: `localcorr_dice_extension.m` line by line, and the
  configs against the parameter table in their Supplementary file 2. Their subject-level scores are in the
  supplement's `elife-53232-app3-fig2-data1.csv`. For their own macaque prediction, the subject-level mean Dice
  without CST is 0.68, against 0.72 at group level here.
- The Yerkes19 32k sphere is identical to the 32k fs_LR sphere, so macaque and human maps move to Eichert's
  sphere the same way. `inputs.ipynb` checks this against their files.
- That shared sphere is a shared vertex grid, not a cross-species alignment, so "no warp" means "no
  registration". The papers on the atlas align the macaques only to each other (MSM-Sulc to a macaque
  template) and the left hemisphere to the right (45 landmark contours). None aligns it to human, and none says
  the grid is the human one ([Donahue et al. 2016](https://doi.org/10.1523/JNEUROSCI.0493-16.2016), Methods,
  "The Yerkes19 macaque atlas"; [Donahue et al. 2018](https://doi.org/10.1073/pnas.1721653115), Methods). The
  data agree: before any warp, macaque MT and area 4 have their centres 42° and 25° from Eichert's human MT+ and
  motor ROIs (`register.ipynb`). What "no warp" does get right is the rough layout (medial wall centres 10°
  apart), presumably because both spheres come from brains in the same orientation.
- The macaque ROIs come from the Julich atlas rather than being drawn by hand. As a one-off check (2026-11-23),
  the Markov atlas on Yerkes19, also in Neuromaps-PRIME, gives nearly the same areas on the 20k sphere: MT Dice
  0.86 (centres 3.3° apart), area 4 against Markov's F1 Dice 0.73 (2.7° apart).
- The 7 maps in Eichert's tract files are AF, CST, IFO, ILF, MDLF, SLF3 and VOF, in that order. Their separate
  CST file matches map 2 exactly.
