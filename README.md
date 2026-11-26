# Small interior gaps on PHercParis4 surface charts

This experiment asks how well a missing patch of coordinates on an otherwise intact papyrus sheet can be estimated from two rings of surrounding vertices. It compares a discrete thin-plate interpolator with VC3D's native C++ hole filler. One source voxel in these verified PHercParis4 patches spans 9.6 micrometers. The possible effect on ink legibility remains unmeasured. [Dataset coordinate conventions](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md)

| Independent sample | Surface patches | Mean native 3D RMSE | Mean thin-plate 3D RMSE | Patches improved |
| --- | ---: | ---: | ---: | ---: |
| First held-out set | 30 | 1.635 | 0.817 | 20 |
| Second held-out set | 101 | 1.446 | 0.772 | 77 |

Each patch contributes one case with equal weight. In the second set, the median patch RMSE fell from 0.913 to 0.611 voxels. The average improvement was 0.675 voxels (paired patch bootstrap 95% interval 0.247–1.269). Removing the single most favorable difference still gave an average improvement of 0.485 voxels. The thin-plate method performed worse on 24 of the 101 patches.

Three native fills had a 3D RMSE above 10 voxels, including two in the second set. Their errors were mostly along the sheet. As a sensitivity check, excluding those two cases leaves a mean improvement of 0.293 voxels across 99 regions, with 75 improved. Excluding the one such case in the first set leaves a mean improvement of 0.189 voxels across 29 regions. All three cases remain in the main results.

## Method and evaluation

The alternative minimizes horizontal, vertical and mixed second finite differences of XYZ in the local chart. The mixed derivative has squared weight two. All observed coordinates in the two-cell collar stay fixed. The estimator takes a chart with the target coordinates already removed. It has no fitted coefficients. Its smoothness assumption can be wrong near a fold, physical tear or transition between sheets.

The experiments used public PHercParis4 surface annotations and a fixed hash ordering of the listed patch names. Small files with enough intact coordinates were retained. Data extraction requires fully valid rectangular neighborhoods; this selects for relatively intact regions. Disk, slit and larger disk masks rotate by case. Each patch supplies at most one case, and the enclosing 3D spheres of all selected regions are disjoint, with an additional 20-voxel margin. Six development charts precede the first test. A second acquisition starts at position 160 of the same ordering and excludes the first set's physical footprints. The two test sets contain 530 and 1,773 hidden vertices respectively. [Organizer data documentation](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md)

The reference was compiled from the unmodified `InpaintSurface.cpp` and its matching header at commit `659e2fadb836d44063ed831d85517154ec852f11`. It gets the same blinded ROI and the nominal physical grid spacing from the patch metadata (about 20 voxels). The native program uses the default 2,000-iteration cap and its original diffusion initialization, Ceres solver, OpenCV connected components and float output. The separate SciPy implementation is a diagnostic cross-check. The primary results above are from the native program. [VC3D baseline source](https://github.com/ScrollPrize/villa/blob/659e2fadb836d44063ed831d85517154ec852f11/volume-cartographer/core/src/InpaintSurface.cpp)

## Reproduce

With Python, NumPy, SciPy, OpenCV and Requests, run the following from this directory. `sources.json` and `sources-replication.json` identify the exact patches and original asset hashes for the recorded run. An upstream listing can change over time. To reproduce the exact snapshots, download the entries in those manifests and check the hashes before use.

```sh
python fetch_patches.py --from-manifest sources.json
python study.py --split development
python study.py --split holdout
python fetch_patches.py --from-manifest sources-replication.json
python study.py --split replication
python native_replay.py prepare
bash prepare-native.sh
python native_replay.py score
python inventory_gaps.py
```

The native build script runs on Ubuntu, extracts its Ceres/OpenCV build dependencies into a temporary directory and requires a C++20 compiler and Eigen headers. `native-results.json` contains the paired per-patch errors. The estimator is in `fill_gap.py`.

For an actual annotation, an operator can choose one existing hole by row and column and run `python propose.py surface.tifxyz ROW COL`. The output is a CSV of proposed coordinates for inspection against the scan. The source files are untouched. Outside padding, holes larger than 29 cells or wider than nine grid coordinates, and interrupted collars are rejected. Masked regions with existing coordinates are never treated as missing. The tool does not determine whether the physical sheet continues across the hole. On the downloaded charts 72 existing interior gaps in 40 distinct annotations met the geometric selection criteria. Their missing coordinates have no reference labels, so they contribute no accuracy observations.

For inspection in a mesh viewer, add `--export-patch proposed.tifxyz`. This writes a new cropped tifxyz mesh with the original sample spacing, a two-cell observed collar, a fresh patch identifier, source-grid origin, and a list of proposed cells in the metadata. If a compatible source mask exists the matching portion is preserved. The operator tool uses available coordinate values as anchors even where a separate annotation mask excludes them. The accuracy tests used fully valid neighborhoods. Existing output directories are rejected.

For one 24-vertex natural gap, `ct_section.py` uses Matplotlib to visualize 12 public level-2 CT chunks (24 MiB of voxel data). The verified patches already use the coordinates of level 2 in the organizer's 2.4-micrometer volume. The script samples that level directly. The rendered cross-section places the proposal along the edge of a continuous bright band in the inspected row. One row cannot establish sheet identity throughout the gap. The example has no reference coordinates and contributes no reported RMSE. The private inspection figure and raw chunks stay local. [Organizer coordinate conventions](https://scrollprize.org/data/datasets/spiral-input-PHercParis4-README.md)

EduceLab-Scrolls and the Vesuvius Challenge community provide the data. The organizer's dataset terms apply to the source data. [Dataset terms](https://dl.ash2txt.org/LICENSE.txt) and [EduceLab-Scrolls paper](https://doi.org/10.48550/arXiv.2304.02084).
