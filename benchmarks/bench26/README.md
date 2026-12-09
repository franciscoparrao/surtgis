# Independent 2026 benchmark (bench26)

Performance of SurtGIS against GDAL, GRASS, WhiteboxTools, TauDEM and SAGA,
every tool driven through its own command line. The accuracy study
(Prescott et al. 2025 analytical routing cases, metamorphic tests) is a
separate step and is not in this folder yet.

## Machine

Node `lidic` (LIDIC, UNSL): AMD Ryzen 7 1700X, 8 cores / 16 threads, 23 GB
RAM, Ubuntu 18.04, glibc 2.27. Thread levels 1, 4, 8, 12 (12 stays under the
node's usage cap; above 8 it relies on SMT). Times measured there are not
mixed with times from other machines.

## Tools and environments (micromamba, conda-forge)

| Tool | Version | Environment | Note |
|---|---|---|---|
| SurtGIS | 1.10.4 (git v1.10.4-1-g81c98b2) | `bench26` | built on the node with the release feature set `cloud,zarr,projections,server,ecw` |
| GDAL | 3.13.3 | `bench26` | |
| WhiteboxTools | 2.4.0 | `bench26` | binary fetched by the `whitebox` 2.3.6 wrapper |
| GRASS | 8.5.0 | `bench26-grass` | links GDAL 3.12.3 (GRASS 8.5 pins it) |
| TauDEM | 5.3.8 | `bench26-taudem` | GDAL 3.6.4 and MPICH 4.3.1 (only builds available) |
| SAGA | 9.14.3 | `bench26-saga` | built from source (sha256 `e2c92b1c…904b3ff`), no GUI, GDAL 3.13.3 |

Three environments are needed because the tools pin incompatible GDAL builds.
GDAL only does I/O in GRASS, TauDEM and SAGA.

## Inputs

The fBm DEMs of the EMS paper (`benchmarks/results/dems/fbm_{N}_raw.tif`,
uncompressed Float32, 10 m, EPSG:32719), N = 1000, 5000, 10000, 20000.

| File | sha256 |
|---|---|
| fbm_1000_raw.tif | `4112af8bb4bcf20c6e92902c4216a366ff2d437c91d3d5bba0a58d516433193f` |
| fbm_5000_raw.tif | `16c1389bdb5fe8edd5318f963e5dce81563be8060d8b3bbf54a6effd88141c9c` |
| fbm_10000_raw.tif | `78bbcbdfc62ac9350b16dcf91e4b8207420c6915b0d8617e7ca320c9ebb8df96` |
| fbm_20000_raw.tif | `7cff3cae4784f779a57b36800531916c7f89e3acae4d2cc90472837fb2606565` |

The same hashes were checked on the node after the copy.

Flow accumulation starts from one depression-filled DEM per size, made with
SurtGIS `priority-flood --epsilon 0.001` (not timed). The default epsilon
(1e-4 m) is below the Float32 step at ~2000 m (1.2e-4 m): after rounding,
19,575 interior cells of fbm_1000 had no lower neighbour, and each tool
resolved those flats its own way. With 1e-3 there are none.

## Protocol

* Wall time of the full command (read, compute, write) with
  `time.perf_counter`, warm page cache, 1 warm-up run per configuration,
  then 5 runs (sizes below 10K) or 3 runs (10K and 20K). Report the median.
* Peak memory: the larger of the process-tree RSS sum sampled every 20 ms
  (counts all MPI ranks and GRASS modules) and the kernel's `ru_maxrss`
  from `wait4` (catches runs shorter than one sample).
* Threads set with each tool's own option plus `OMP_NUM_THREADS`. Pairs without
  an option run at 1 thread only: GDAL (`gdaldem`), GRASS `r.relief`,
  `r.fill.dir`, `r.watershed`.
* Before each configuration the harness waits until fewer than 1 core is busy
  (other users) and records the reading.
* Limits: 1 h per run, 20 GB tree RSS. A failure stops larger sizes for that
  tool, algorithm and thread count.

## Commands per algorithm

| Algorithm | SurtGIS | GDAL | GRASS | WhiteboxTools | TauDEM | SAGA |
|---|---|---|---|---|---|---|
| slope | `terrain slope` | `gdaldem slope -compute_edges` | `r.slope.aspect slope=` | `Slope` | — | `ta_morphometry 0 -METHOD 2` (Horn) |
| aspect | `terrain aspect` | `gdaldem aspect -compute_edges` | `r.slope.aspect -n aspect=` | `Aspect` | — | same tool, must also write slope |
| hillshade | `terrain hillshade` | `gdaldem hillshade -compute_edges` | `r.relief` | `Hillshade` | — | `ta_lighting 0` |
| fill | `hydrology priority-flood` | — | `r.fill.dir` | `FillDepressions` | `pitremove` | `ta_preprocessor 4` (Wang & Liu) |
| D8 accumulation | `flow-direction` + `flow-accumulation` | — | `r.watershed -s` | `D8FlowAccumulation` | `d8flowdir` + `aread8 -nc` | `ta_hydrology 0 -METHOD 0` |

SurtGIS writes Float32 (`--output-dtype f32`) like the other tools, and keeps
its default provenance record (input hashing), which costs it time.

GRASS links the input with `r.external` and exports with
`r.out.gdal -f type=Float32`. `r.external.out` would avoid the export copy,
but in the conda-forge GRASS 8.5.0 build it carries the interface of
`r.external` (checked 2026-12-05).

## Output agreement on fbm_1000 (sanity check, `check_outputs.py`)

Interior cells (2-cell border dropped).

* Slope and aspect: SurtGIS, GRASS and SAGA agree with GDAL to 1e-4°
  (RMSE). WhiteboxTools differs by 4.6° RMSE in slope (it uses a different
  derivative method), as reported in the EMS paper.
* Hillshade: each tool uses another scale (GDAL and SurtGIS 0-255,
  r = 0.99999; WhiteboxTools 0-32767; SAGA an angle in radians).
* Fill: TauDEM matches SurtGIS within 5 mm. SAGA keeps a 0.1° minimum
  slope (+1.1 m RMSE). `r.fill.dir` leaves cells far below the reference
  minimum (probably one pass does not fill every depression).
* D8 accumulation, against SurtGIS + 1 (SurtGIS does not count the cell
  itself by default): identical in 99.2 % of cells (TauDEM), 98.8 %
  (WhiteboxTools), 98.2 % (SAGA, after dividing its m² by 100), 79.7 %
  (`r.watershed`, a least-cost A* router). Probable cause of the remaining
  1 %: different tie-breaking between equally steep neighbours. TauDEM
  leaves the grid edge as nodata.
* Accumulation is written as Float32 by every tool; above 2^24 cells
  (reachable on the 20K grid) values stop being exact integers.

## Files

* `run_perf.py`: the harness (resumable; appends to `results/perf.csv`).
* `check_outputs.py`: cross-tool agreement of the kept 1K outputs.

## Results

* `results/perf.csv`: full run, 2026-12-05 08:20 to 2026-12-06 04:17,
  SurtGIS 1.10.4. 1306 runs ok, 1 timeout (`r.fill.dir` on 10K; it was not
  run on 20K). Other users kept at most 0.03 cores busy; the median
  coefficient of variation between repetitions is 1.2 %.
* `results_fix/perf.csv`: SurtGIS slope, aspect and hillshade on 10K and
  20K again, after the streaming-threshold fix (branch
  `fix/streaming-memory-threshold`). Same protocol and machine.

The run found that SurtGIS 1.10.4 streamed every file above 500 MB on one
thread: on 20K it took the same time with 1 and 12 threads and lost to
`gdaldem` in slope, aspect and hillshade. See the CHANGELOG entry of the fix.

## Accuracy: analytical cases of Prescott et al. (2025)

`accuracy_prescott.py` scores D8, D-infinity and MFD (p = 1.1) of SurtGIS,
TauDEM, WhiteboxTools, SAGA and GRASS on the outward cone, inward cone and
30° plane of Prescott, Pelletier, Chataut & Ananthanarayan (2025, Earth
Surf. Dynam. 13, 239-256, doi:10.5194/esurf-13-239-2025). The protocol
(101 x 101 grid, 1 m cells, analytical `a`, evaluated cells, mean absolute
error and mean bias) is taken from the authors' evaluation codes in
Zenodo 10.5281/zenodo.10947079 (`MFDandDInfevaluationcodes/*.c`, read line
by line). Run on the node with `--prescott-dir` pointing at that archive.

Two anchors check the harness: the authors' own TauDEM 5.3.7 D-infinity
outputs scored by this code give the same numbers as SurtGIS and
WhiteboxTools D-infinity (plane MAE 7.507, bias -7.497), and a Python port
of the authors' MFD gives exactly the WhiteboxTools FD8 and SAGA MFD values
on the outward cone (MAE 0.325, bias +0.250).

The plane reference of `MFDplane.c` walks upstream at 26.6° instead of the
30° flow line and stops at the last whole step inside the grid; the plane
is reported against that reference and against an exact one.

Findings:

* SurtGIS MFD weighted neighbours by `(tan β · L)^p` (Quinn 1991 contour
  lengths) while documenting `tan β^p`: outward-cone MAE 0.85 against 0.33
  for WhiteboxTools, SAGA and the authors' MFD. Fixed on branch
  `fix/mfd-freeman-weights`; SurtGIS MFD now equals WhiteboxTools on all
  three cases (`results_acc/accuracy_v1.10.5.csv` before,
  `accuracy_after_mfd_fix.csv` after).
* D8 and D-infinity of SurtGIS equal WhiteboxTools on all three cases.
* SurtGIS `flow-accumulation-dinf` and `flow-accumulation-mfd` leave the
  own cell out (apex = 0); the harness adds 1 to every such output.
* TauDEM leaves cells next to the grid edge or to nodata without a value,
  so it is scored on fewer cells. `r.watershed` routes the inward cone's
  central sink out of the map (A* search), so GRASS is not comparable there.

## Accuracy: metamorphic tests

`metamorphic.py` transforms the input DEM in ways whose exact effect on the
output is known and counts the cells where SurtGIS breaks the relation
(cf. Kearney et al. 2026 on TopoToolbox): vertical shift, vertical scale,
rotations by 90/180/270°, left-right and up-down reflection, transpose,
and, for the flat fill, a strictly increasing transform of z. DEMs: a
300 x 300 crop of `fbm_1000_raw.tif`, a 201 x 201 rough cone
(z = 100 - r + 0.2 U, no pits and no D8 ties) and the fbm crop filled with
priority-flood (eps 1e-3), which has slope ties. Float64 in and out; binary
built from commit 1a6ff1b (code of v1.10.6). Results:
`results_meta/metamorphic.csv`.

* 66 of 78 relations hold, all to floating-point rounding (largest
  difference 6e-9): slope, aspect and hillshade (azimuth turned with the
  grid) under every relation; fill exactly under shift, monotone transform,
  rotation and reflection; D8, D-infinity and MFD on the cone under every
  relation; MFD on the filled fbm under every relation.
* The 12 others are D8 and D-infinity on the filled fbm under rotation and
  reflection (0.6-3.4 % of the cells differ). `tie_attribution_d8.py` and
  `tie_attribution_dinf.py` show that every direction that changes is at a
  cell with tied steepest slopes (D8: 116, 154 and 185 changed directions
  under rot90, flipud and transpose, all at the 215 tied cells; D-infinity
  under flipud: 215 changed angles, all at the 229 cells with tied facets),
  and that on every untied cell the SurtGIS direction equals the steepest
  descent computed independently (89,771 cells). The differences are
  tie-breaking, which depends on the neighbour scan order, not defects;
  MFD splits flow and has no ties.

### The same relations on the other tools (`metamorphic_tools.py`)

Same DEMs and relations, on the node, GDAL 3.13.3, GRASS 8.5.0,
WhiteboxTools 2.4.0, TauDEM 5.3.8 and SAGA 9.14.3 (default options, as in
the speed runs). The tolerance follows each output's sample type.
Results: `results_meta/metamorphic_tools.csv` (358 relations).

* **Tie-breaking, every tool.** D8 and D-infinity on the filled fbm fail
  the six rotations and reflections in SurtGIS, WhiteboxTools, SAGA and
  TauDEM alike (D-infinity not offered by GDAL or GRASS).
* **Clean otherwise:** SurtGIS, WhiteboxTools and SAGA hold every other
  relation (slope, aspect, hillshade, fill, D8/D-infinity/MFD on the cone,
  MFD on the filled fbm).
* **Float32 arithmetic (checked):** gdaldem and TauDEM compute from a
  Float32 copy of the input (rounding the input to Float32 first gives
  identical outputs), so shifting z by 1000 m moves gdaldem slope by up to
  0.0014° and TauDEM D-infinity accumulation by up to 1.9 cells on the
  cone. GRASS `r.slope.aspect` writes single precision by default
  (aspect differs by 1.5e-5° under rotation); with `precision=DCELL` the
  rotation relation holds to 1e-13.
* **gdaldem `-compute_edges` corners (checked):** under rot90, rot270 and
  transpose, slope, aspect and hillshade change at exactly the four corner
  cells (slope by 8-13°); everywhere else slope agrees to 0.0007°.
* **GRASS, observed (cause not checked):** `r.fill.dir` is not
  rotation-equivariant (157-977 cells, up to 50 m), consistent with it
  leaving depressions unfilled (see the fbm_1000 agreement check);
  `r.watershed` is not invariant to scaling z (D8: 717 cone cells; MFD:
  every cone cell, up to 0.25), and its MFD changes under rotation of the
  filled fbm (up to 16,052 cells).
