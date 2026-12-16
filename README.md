# Hyperspectral crop spectra: AVIRIS-NG × California i15 crop maps

## The paper

**[Generalization of crop classification from AVIRIS-NG imaging spectroscopy in California across fields, areas and product versions](docs/white-paper.pdf)**
Bruno Lopez, December 2026. 9 pages, not peer reviewed.

On fields it had never seen, a 1D-CNN named 26 crops with 87.7% accuracy, against 74.1% for a random forest on raw
reflectance. In new areas it got 64.3%, and on two 2022 flights that NASA processed differently, 48.4% and 9.3%. The
paper shows what changed in the files and how far retraining helps.

[![Three pages of the paper: the abstract, a crop map of one flight line, and the same fields in 2018 and 2022](docs/paper_preview.jpg)](docs/white-paper.pdf)

## The project

![AVIRIS Flyover over Tulare County: the flight has stopped over an alfalfa field that the robust 1D-CNN calls corn, sorghum, sudan](docs/flyover.jpg)

*AVIRIS Flyover (`flyover/`): a 3 m flight along a NASA AVIRIS-NG line over Tulare County, stopped at an alfalfa field the model calls corn.*

Cut California's field-level crop maps (DWR / Land IQ "i15", 2014–2024) out of
NASA AVIRIS-NG surface-reflectance cubes (425 bands, 380–2510 nm, 1–8 m
pixels). The result is a pixel table ready for a classifier, plus spectra plots
for every crop: the median with the 25th–75th percentile band.

```
data/raw/i15/<year>/            i15 crop map zip (unzipped automatically)
data/raw/aviris/<year>/         angYYYYMMDDtHHMMSS_corr_v2*_img.bin + .hdr
data/interim/pixels/<line>.parquet   one table per flight line
data/processed/pixels.parquet   final table: one row per pixel, one column per wavelength
figures/                        plots
```

## Setup (Windows, conda)

```bash
conda create -n hsc python=3.11 -y
conda activate hsc
pip install -r requirements.txt
```

NASA downloads need a free Earthdata account (https://urs.earthdata.nasa.gov).
The first download asks for your username and password and saves them to `%USERPROFILE%\_netrc`.

On Windows 11, Smart App Control can stop Python from loading its libraries: a
task exits at once with code -1058471934 and writes nothing. Task 34 checks
every library and writes `logs/diag_python.log`.

## Run

```bash
# 1. first test line (2018-10-05, Ripon / Escalon, 4.4 GB) + the 2018 crop map
python scripts/01_download.py --year 2018 --lines ang20181005t222416 --i15

# 2. cookie-cut the labeled fields out of every downloaded cube
python scripts/02_extract_pixels.py

# 3. merge, apply minimum-sample rules, add spatial folds   (stops before training)
python scripts/03_build_dataset.py

# 4. plots
python scripts/04_plot_spectra.py
python scripts/04_plot_spectra.py --compare cherries almonds walnuts

# 5. what the scene looks like: true-color flight line + crop fields + zoomed inset of sampled pixels
python scripts/05_scene_preview.py --line ang20181005t222416
```

Scaling up: `01_download.py --year 2018 --rank --top 20` ranks every 2018 line
by how many labeled crop fields and crop types it crosses and downloads the
best 20. Repeat per year (2014, 2016, 2018, 2019, 2020, 2022). Steps 2–4 pick up
whatever has been downloaded.

## One-click in VS Code

Terminal > Run Task:
1 setup env · 2 first test line · 7 run the whole pipeline (extract -> dataset -> plots -> scene preview) ·
8 rank flight lines (writes `data/interim/aviris_lines_*_ranked.csv`) · 9 download the lines listed in
`data/interim/selected_lines_2018.txt` · 13–17 random forest, experiment grid, PyTorch setup and 1D-CNN ·
18 results package · 19 redraw charts and maps · 20–21 per-pixel analysis and flyover data ·
22 check that field outlines line up with each image · 23 retrain without excluded lines and redo every
result (long) · 24–25 flyover views (a quick test, then every line) · 26–32 the 2022 new-year test and the
robust CNN · 33 make the robust CNN the main model · 34 check that Python and its libraries load ·
35 open the flyover · 36 and 38 download the lines for the films · 37 find AVIRIS-NG lines over burn scars ·
39 film layers (Ripon 2018 vs 2022, the Cave Fire, the Los Alamos time-lapse) · 40 and 41 the Mosquito Fire
lines and layers.

Years without a crop map (2017) are labeled from the maps on either side: only perennial fields that are
the same crop in both (`label_years` in `config.yaml`).

## How it works

**Labels.** `src/crop_codes.py` reads every i15 attribute layout (2014 crop
names, 2016/2018 `CROPTYP`, 2019+ `MAIN_CROP`) and maps the DWR codes to 47
crop classes (`data/i15_crop_codes.csv`, from DWR's 2022 land use legend).
Dropped: non-crop, unclassified fallow, young orchards, greenhouses, and fields
flagged abandoned, burned, fallow or tilled. Annual crops are kept only on
single-crop fields, because on a double-cropped field the flight may show the
other crop.

**Cookie cutting.** AVIRIS-NG cubes sit on a UTM grid rotated to the flight
heading. Instead of warping the cube, which would resample the spectra, each
field polygon is shrunk 10 m inward to drop edge and mixed pixels. It is then
rasterized onto the cube's own rotated grid. Up to 2,000 pixels per field are
kept (`max_pixels_per_field`), and the cube is read in row blocks, so a 7 GB
cube never has to fit in memory.

**Quality.** Pixels are dropped if they are nodata (-9999), have any
reflectance outside 0–1.2, or are dark (mean < 0.02: shadow or water). The
water-vapor bands (1340–1455 and 1790–1960 nm) are removed.

**One wavelength grid.** Every line is resampled to the same 5 nm grid from
400 to 2450 nm: 352 columns, `wl_0400` … `wl_2450`. That way 2014 data
(432 bands) and 2022 data (425 bands) share columns.

**Minimum samples.** A crop is kept only with ≥10 separate fields and ≥1,000
pixels (checked again after any flight line is excluded). Instead of capping
common crops, training weights pixels so every field and every crop counts
equally. See `data/processed/class_summary.csv` for what was kept.

**Splits for later.** `fold` (0–4) is assigned by 10 km spatial block, so
neighboring fields never span train and test. `year` and `line_id` support
leave-one-year-out testing.

## Data QA: do the field outlines line up with the image?

`scripts/02b_check_alignment.py` asks, for each flight line, how much of the
image's NDVI pattern the i15 outlines explain where they are placed, compared
with the same outlines shifted up to 60 m and moved 300 m away (results in
`data/interim/alignment_qa.csv`, figures in `figures/qa/`). Lines that fail are
listed under `exclude_lines` in `config.yaml` with the reason; every loader,
model, map and the flyover leave them out. One 2018 line (ang20181010t191456)
failed by eye: its outlines cut across the fields in the image.

## Training and results (scripts 06–10)

* `07_experiments.py`: random forest experiment grid (raw bands, trimmed
  bands, brightness-normalized "shape" features, field-level features,
  visible-only labels), each scored on unseen fields and on unseen 10 km areas.
* `08_train_cnn.py`: 1D-CNN on the GPU (PyTorch) with the same shape features
  as two input channels. Saves out-of-fold predictions, one model per fold and
  the input normalization, so maps can use the model that never saw a field.
* `09_results.py`: model comparison, per-crop F1, confusion matrices
  (`figures/results/`). `10_prediction_maps.py`: predictions painted back onto
  the flight lines (`figures/predictions/`).

Never use a random pixel split: pixels in one field are near duplicates, and a
random split inflates accuracy a lot. Results here are scored per field (the
field's pixels vote) on field-grouped folds and on 10 km spatial blocks.

### Results

A field counts as right when its pixel vote matches the crop map; macro F1, in
brackets, weighs every crop equally (`figures/results/`, `figures/new_year/`).

| Model | 2018, unseen fields | 2018, unseen 10 km areas | 2022, 4.1 m pixels | 2022, 2.6 m pixels |
|---|---|---|---|---|
| Random forest, shape features | 80.9% (0.71) | 49.6% (0.27) | not tested | not tested |
| 1D-CNN, standard | 87.7% (0.77) | 64.3% (0.39) | 48.4% (0.22) | 9.3% (0.14) |
| 1D-CNN, robust (main model) | 86.0% (0.76) | 59.8% (0.35) | 73.5% (0.42) | 26.9% (0.31) |

2022 never enters training (`holdout_years` in `config.yaml`).
`15_new_year_test.py` scores the 2018 models on two 16 September 2022 flights
from NASA's newer processing: 1,137 fields of crops the model knows, all but 4
of them in places the 2018 flights never covered. The standard CNN dropped to
48.4% on the 4.1 m line, and blanking unstable bands only lifted it to 51.6%.
The robust CNN leaves out the bands next to water, CO2, CH4 and O2 absorptions
and trains on perturbed spectra. It gives up 1.7 points on unseen 2018 fields
and 4.5 on unseen areas and gains 25 on that line, so it is the model behind
the maps, the per-pixel analysis and the flyover (`cnn_tag: robust` in
`config.yaml`; `cnn_tag: ""` brings back the standard model).

Two more 2022 lines had no part in designing the robust CNN, so they are the fairer test of it. Both were flown on
17 September 2022 over ground that 2018 flights had covered, in San Joaquin and Sacramento Counties. On their 127
fields the standard CNN is right 46.5% of the time and the robust CNN 55.1% (95% interval of the gain: 0 to 20
points). Every field is in `figures/new_year/later_lines.csv`.

Still weak: the 2.6 m line (26.9% at best; smoothing its spectra only lowered
the score, so noise alone does not explain it), bare fields (20.7% of fields
with NDVI below 0.25 are right, against 62.5% of green ones), avocados, and
plums, prunes and apricots.

### Why 2022 is harder: a different processing version

`21_processing_check.py` compares six perennial crops, green pixels only, between flight lines. The 2018 files
(`corr`) are smoothed and the 2022 files (`rfl`) are not, and their headers list different calibration files. The
overall shape of the 2022 spectra is ordinary (at most 2.1 standard deviations from 2018), but their band-to-band
slope is off by up to 27 standard deviations at 1,972.5 nm, where no 2018 line passes 5.8 at any band. The two 2022
lines share nearly the same pattern (correlation 0.94), which points to the files rather than the crops. How much of
the drop it explains can't be separated from the change of year, place, crop mix and pixel size. Results are in
`figures/qa/processing_check.csv` and `processing_check_slope.csv`.

## Inside the fields (scripts 11–13) and the flyover

* `11_line_pixels.py`: every pixel 10 m inside each field, classified by the
  fold model that never saw that field, with NDVI, NDRE, PRI, NDWI, spectral
  angle to the crop's and to the field's own median spectrum, and distance to
  the field edge.
* `12_pixel_disagreement.py`: why pixels disagree with their label (whole-field
  mistakes, gaps and bare soil, unusual patches, look-alike crops), case
  studies, a gallery of within-field patches next to a gallery of fields the
  model gets right, and the CNN's two input channels (shape and first
  derivative) for each patch (`figures/pixels/`). The reasons are rule-based
  hints, not a diagnosis.
* `13_flyover_export.py`: the flyover's crop layers (crop map, model crop,
  agreement, within-field deviation), field outlines, the fields worth stopping
  at, and typical spectra for each crop.
* `flyover/`: AVIRIS Flyover, a continuous flight along each line in the style
  of Sentinel Flyover. The camera flies the strip at 3 m (heading up on a tall
  screen), changes views with a scan line, and slows down over chosen fields to
  show what the crop map says, what the model called it, and the field's
  spectra against the typical spectrum of each crop. A north arrow, scale bar,
  California locator and a minimap of the whole line keep you oriented. Keys:
  Space pause, arrows speed and detail, 1–0 and [ ] views, S next field,
  L next flight, O outlines,
  H hide overlays, F full screen; drag to look around. Open it with task 35 (or
  `python scripts/serve_flyover.py`): browsers won't load the data straight
  from disk, so it needs a local web server; any static host works too.
  The repository carries one flight line (Tulare County, 22 September 2018), so the
  app runs straight after cloning; tasks 21 and 25 build the rest.
  Panels are frosted glass, with a refraction filter in Chromium browsers
  (add `?flat` to the address to turn it off), and a star field fills the
  screen between flights. Type is Jost (SIL Open Font License, in
  `flyover/fonts`). The first version is kept as `flyover/v1.html`.
* `scripts/film_flyover.py`: records the flyover as an MP4 (portrait 1080×1350
  by default) with a footer and closing card, stepping the page's clock frame
  by frame; the flight, views and stops come from a plan such as
  `flyover/films/tulare.json`. Needs Playwright with Chromium, and ffmpeg.
* `14_flyover_views.py`: the flyover's views, precomputed because each cube is
  4.6–7.4 GB. One pass over every cube saves small pictures at the full 3 m:
  the band composites Sentinel Flyover has (true color, color infrared,
  shortwave IR, agriculture, NDVI, NDRE) and views only narrow bands can make
  (red-edge position, leaf water at 1,240 nm, PRI, crop residue at 2,100 nm,
  clay at 2,200 nm, spectral-shape PCA), with `views.json` holding each view's
  formula, color ramp and note.

## Films

![Five AVIRIS Flyover films: Merced, Ripon, Los Alamos, the Cave Fire and the Mosquito Fire](docs/films.jpg)

Each film is a plan in `flyover/films/` that `scripts/film_flyover.py` plays through the app and records
(1080×1350, 30 fps, about 70 s). `scripts/film_probe.py <plan>` prints where the camera is and what it
shows second by second, for timing captions and view changes.

| Film | Place and dates | What it shows | Plan |
|---|---|---|---|
| Walkthrough | Tulare County, 22 Sep 2018 | Ten views of one line, from true color to leaf water and the model's crop | `tulare.json` |
| Right and wrong | Merced County, 5 Oct 2018 | The robust CNN against the crop map, field by field: 314 of 347 fields right | `merced_right_wrong.json` |
| Same fields | Ripon, 5 Oct 2018 and 17 Sep 2022 | 18 of 64 fields changed crop; trained on 2018, the model matches 47 of 79 fields in 2022 | `ripon_2018_2022.json` |
| Time-lapse | Los Alamos, 14 SHIFT flights, 24 Feb to 15 Sep 2022 | Mean NDVI falls from 0.62 to 0.19 as the grass dries; oak crowns stay green, vineyards change little | `los_alamos_timelapse.json` |
| Burn scars | Santa Barbara front range, 29 Jun 2019 and 31 Jul 2020 | Cave Fire (Nov 2019): burn ratio down 0.23 inside its perimeter; the Thomas Fire scar (Dec 2017) still shows | `cave_fire.json` |
| Wildfire | Mosquito Fire, 9 Sep 2022, 15:02 PDT | Smoke in true color; shortwave IR at 2430, 1650 and 1250 nm sees through it; 34 ha of pixels glow at 2430 nm | `mosquito_fire.json` |

The layers behind the last four come from `scripts/17_film_layers.py` (`pair`, `burn`, `timelapse` and
`fire`), which puts other flights onto one picture by nearest pixel, so spectra are never blended. Fire
perimeters are CAL FIRE's (FRAP), matched to flight lines by `scripts/16_burn_scar_search.py`. A pixel
counts as glowing when its apparent reflectance at 2430 nm tops 0.5 and climbs from 2060 nm: flames give off
shortwave infrared of their own, so a reflectance product reads up to 11.8 there. Film-only lines are listed
in `flyover/data/film_lines.json` and stay out of git like the other flight lines.

## Crop fingerprints

![Six crops' spectra against their average: almonds, walnuts, pistachios, cherries, grapes, cotton](docs/crop_fingerprints.png)

`scripts/19_crop_fingerprints.py` draws each crop's spectrum against the average of six (1080×1350, for a
post or a slide). Each field counts once: the median of its green pixels (NDVI above 0.3) in each flight line
where it has at least 20, then the median across lines, then each crop's median across its fields.
Almonds, walnuts and cherries come first. The other three are picked one at a time: among single crops with
30 or more fields, the one farthest (RMS difference) from every crop already chosen. On the 2018 lines
(2,323 fields) that adds cotton, grapes and pistachios. Almonds, walnuts and cherries reflect within 1
percentage point of each other in visible light, but up to 4.1 points apart in the near infrared, at
the bands both networks use (narrow ranges where water vapor or oxygen disturbs the spectra are left out).

## Methane check

![Six things that fooled the methane filter, each a surface rather than a plume](docs/methane_check.png)

`scripts/18_methane.py` (task 42) asks the downloaded lines whether they show methane plumes, with no new
imagery. It is a cluster-tuned matched filter. Each line's pixels are sorted into 8 surface classes by the
shape of their 2,122–2,488 nm spectrum, and each class gets its own background mean and covariance. The
target is methane's unit absorption, from mag1c's lookup table (Foote et al. 2020, BSD-3, in
`data/methane/`) convolved with the line's bands. Water and dark ground are masked, the result is
destriped in 128-row blocks and smoothed, and clusters above 500 ppm·m and 4 times their class's noise
become candidates. Thin shapes, shapes hugging water and other materials are dropped (a residual test: a
plume only adds methane's signature to the ground, a solar panel differs from it in many other ways).

On 41 lines it lists 4,723 candidates in `data/interim/methane_candidates.csv`. None of the 24 strongest
on the 2018 farm lines looked like a plume when checked against true color: each followed the outline of
something built (pond liners, farm roofs and shelters, solar panels, roads, a yard of vehicles). The
strongest spot on the 2022 Santa Barbara flights covers two fields near Santa Ynez and recurs on 12 of the
15 flights there, so it is the ground too. Reflectance stands in for radiance and there is no wind data, so
weak plumes could be missed: the candidates are a list to check by eye, not detections.

To check the filter on a plume that is really there, `scripts/20_benchmark_download.py` (task 43) fetches
a scene from JPL's AVIRIS-NG methane benchmark (avirisng.jpl.nasa.gov): covered dairy waste lagoons near
Corcoran, 16 June 2017, with JPL's own methane map, made with mag1c from radiance, on the same grid. On that
flight the filter's strongest candidate lies 52 m from the centre of JPL's plume, the two maps correlate at
0.58 pixel by pixel across the 1 km around it, and the filter reads the plume a little weaker (1,168 against
1,488 ppm·m on average over it), as reflectance stands in for radiance.

![The filter beside JPL's published map over a real plume near Corcoran](docs/methane_plume.png)

## Caveats

* Flight dates are mostly late summer to fall. Harvested annuals (wheat in
  October) look like soil. Filter with `--min-ndvi 0.3` in the plots, or use
  the `ndvi` column.
* Pixels in one field are correlated, so report results per field as well as per pixel.
* Single pixels disagree with their field's label for real reasons too (gaps, replanted blocks,
  stressed patches, harvest), so pixel accuracy understates how well fields are recognized.
* There are no soybeans in the California legend. Corn is grouped with sorghum and Sudan grass (`corn_sorghum_sudan`).
* A new year depends on the flight: on 2022 the robust CNN gets 73.5% of fields
  on the 4.1 m line but 26.9% on the 2.6 m line (see Results).
* AVIRIS-3 (2024) and the SHIFT campaign's own netCDF release need a reader; not included yet. The
  time-lapse uses SHIFT's flights as the AVIRIS-NG L2 collection (ORNL DAAC 2110) carries them, as ENVI files.

Data: AVIRIS-NG L2 reflectance, ORNL DAAC, doi:10.3334/ORNLDAAC/2110.
Crop maps: California DWR / Land IQ Statewide Crop Mapping.
Fire perimeters: CAL FIRE FRAP.
