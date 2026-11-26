# Small-gap surface repair for PHercParis4

I built a local repair tool for the EduceLab-Scrolls PHercParis4 surface annotations. An annotator selects a small missing region inside one chart. The tool uses the sheet geometry in the surrounding two grid cells to propose new coordinates, then exports a separate tifxyz patch for inspection against the CT. The annotator can see exactly which vertices were inferred.

The contribution is a curvature-based alternative to VC3D's existing interior-hole fill, with a reproducible comparison against its unmodified C++ implementation. On 101 held-out charts with spatially separated test regions, I removed 1,773 known vertices before reconstruction. Mean per-patch 3D error fell from 1.446 to 0.772 voxels at 9.6 micrometers per voxel. The median fell from 0.913 to 0.611 voxels, and 77 patches improved. Two large baseline errors account for much of the mean difference. Excluding them leaves 75 improvements in 99 regions and a mean reduction of 0.293 voxels. A separate first held-out set favored the same method on 20 of 30 patches.

I found 72 existing small holes with intact collars in 40 of the 142 downloaded annotations. For one 24-vertex gap, the example script samples the original CT on the proposed sheet and along a perpendicular section so that a reviewer can inspect local continuity. These natural gaps have no reference coordinates. The measured errors come only from the blinded tests. The contribution addresses local geometry. Its impact on ink detection or reading remains untested.

I developed the tool with AI assistance. The repository contains original code, aggregate and per-patch numerical results, source identifiers, and scripts for retrieving the public inputs directly from their providers.
