# Shared-trajectory LoRA averaging diagnostic

Each site ran one ten-update PackedStorage10 trajectory at seed 7. The two readouts used that
trajectory's final adapter and the mean effective adapter from post-update states 6–10.
The stock readout replay matched bit-for-bit. Both branches used the same scoring mask.
Each used its own predicted camera gauge for the supplied-camera readout.

Changes are effective mean minus final adapter. Negative values indicate a smaller surface distance.

| Site | Native accuracy | Native completeness | Supplied accuracy | Supplied completeness |
| --- | ---: | ---: | ---: | ---: |
| arkit/382851/41254432 | -4.170 mm (-5.46%) | -5.101 mm (-4.84%) | -2.728 mm (-3.62%) | -3.034 mm (-2.95%) |
| hypersim/ai_014_006/cam_00 | -0.102 mm (-0.69%) | +0.001 mm (+0.01%) | -0.146 mm (-0.97%) | -0.179 mm (-1.65%) |
| arkit/382854/41254400 | +0.704 mm (+2.38%) | +0.130 mm (+0.19%) | +0.890 mm (+3.02%) | -0.410 mm (-0.62%) |
| hypersim/ai_018_001/cam_00 | -0.271 mm (-0.71%) | -0.355 mm (-1.57%) | -0.149 mm (-0.36%) | -0.444 mm (-1.83%) |
| Site-equal mean (4/4) | -0.960 mm (-1.12%) | -1.331 mm (-1.55%) | -0.533 mm (-0.48%) | -1.017 mm (-1.76%) |

Four sites and one trajectory per site are descriptive. This comparison is separate from the
primary delivery, quality and resource endpoints.
