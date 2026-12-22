# 12/22 numbers · main study: 400 scenes (clutter 100, shelf 100, bin 100, thin 100)

R2 threshold τ used: ['0.4'], straight entry (m): ['0.25']

Errors: 0

## Scenes and candidates (ideal)

| family | objects (mean) | target barely observed | in cone (mean) | truth-feasible in cone top-100 (mean) | same without cone (mean) | scenes with 0 truth-feasible (cone) | same without cone |
| --- | --- | --- | --- | --- | --- | --- | --- |
| clutter | 7.3 | 2/100 | 251 | 35.5 | 10.7 | 8/98 | 41/98 |
| shelf | 3.3 | 5/100 | 136 | 12.7 | 1.9 | 26/95 | 75/95 |
| bin | 6.4 | 3/100 | 167 | 7.2 | 1.4 | 55/97 | 79/97 |
| thin | 2.5 | 0/100 | 296 | 22.1 | 2.0 | 16/100 | 54/100 |

- ideal: budget median 16658 points, inner voxel median 2.0 mm, contact-ROI outer voxel median 6.0 mm, approach-ROI 6.7 mm, budget-feasible contact ROI 1.00
- stereo: budget median 18110 points, inner voxel median 2.0 mm, contact-ROI outer voxel median 6.3 mm, approach-ROI 7.4 mm, budget-feasible contact ROI 1.00
- seconds per scene (one worker): median 36

## Lifted · ideal

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.38 (37/98) | 0.18 (17/95) | 0.12 (12/97) | 0.41 (41/100) | 0.27 (107/390) |
| truth | R0 | 0.48 (48/100) | 0.37 (37/100) | 0.23 (23/100) | 0.63 (63/100) | 0.43 (171/400) |
| truth | R1 | 0.51 (51/100) | 0.37 (37/100) | 0.24 (24/100) | 0.79 (79/100) | 0.48 (191/400) |
| uniform | R0 | 0.49 (49/100) | 0.33 (33/100) | 0.24 (24/100) | 0.61 (61/100) | 0.42 (167/400) |
| uniform | R1 | 0.51 (51/100) | 0.33 (33/100) | 0.26 (26/100) | 0.73 (73/100) | 0.46 (183/400) |
| uniform | R2 | 0.49 (49/100) | 0.31 (31/100) | 0.22 (22/100) | 0.69 (69/100) | 0.43 (171/400) |
| contact | R2 | 0.49 (49/100) | 0.31 (31/100) | 0.21 (21/100) | 0.72 (72/100) | 0.43 (173/400) |
| shifted_contact | R2 | 0.49 (49/100) | 0.31 (31/100) | 0.22 (22/100) | 0.68 (68/100) | 0.42 (170/400) |
| approach | R2 | 0.48 (48/100) | 0.31 (31/100) | 0.21 (21/100) | 0.74 (74/100) | 0.43 (174/400) |
| reference | R2 | 0.48 (48/100) | 0.31 (31/100) | 0.21 (21/100) | 0.74 (74/100) | 0.43 (174/400) |
| contact | R1 | 0.52 (52/100) | 0.33 (33/100) | 0.25 (25/100) | 0.75 (75/100) | 0.46 (185/400) |
| reference | R1 | 0.51 (51/100) | 0.33 (33/100) | 0.24 (24/100) | 0.77 (77/100) | 0.46 (185/400) |

## Abstain · ideal

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.00 (0/98) | 0.00 (0/95) | 0.00 (0/97) | 0.00 (0/100) | 0.00 (0/390) |
| truth | R0 | 0.13 (13/100) | 0.33 (33/100) | 0.59 (59/100) | 0.34 (34/100) | 0.35 (139/400) |
| truth | R1 | 0.10 (10/100) | 0.31 (31/100) | 0.58 (58/100) | 0.16 (16/100) | 0.29 (115/400) |
| uniform | R0 | 0.12 (12/100) | 0.19 (19/100) | 0.56 (56/100) | 0.26 (26/100) | 0.28 (113/400) |
| uniform | R1 | 0.08 (8/100) | 0.19 (19/100) | 0.54 (54/100) | 0.03 (3/100) | 0.21 (84/400) |
| uniform | R2 | 0.13 (13/100) | 0.37 (37/100) | 0.60 (60/100) | 0.16 (16/100) | 0.32 (126/400) |
| contact | R2 | 0.14 (14/100) | 0.37 (37/100) | 0.62 (62/100) | 0.09 (9/100) | 0.30 (122/400) |
| shifted_contact | R2 | 0.13 (13/100) | 0.37 (37/100) | 0.60 (60/100) | 0.16 (16/100) | 0.32 (126/400) |
| approach | R2 | 0.15 (15/100) | 0.36 (36/100) | 0.62 (62/100) | 0.09 (9/100) | 0.30 (122/400) |
| reference | R2 | 0.15 (15/100) | 0.37 (37/100) | 0.62 (62/100) | 0.17 (17/100) | 0.33 (131/400) |
| contact | R1 | 0.09 (9/100) | 0.20 (20/100) | 0.56 (56/100) | 0.00 (0/100) | 0.21 (85/400) |
| reference | R1 | 0.09 (9/100) | 0.20 (20/100) | 0.56 (56/100) | 0.04 (4/100) | 0.22 (89/400) |

## Approach hit (non-target, non-support) · ideal

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.59 (58/98) | 0.79 (75/95) | 0.90 (87/97) | 0.05 (5/100) | 0.58 (225/390) |
| truth | R0 | 0.03 (3/100) | 0.09 (9/100) | 0.01 (1/100) | 0.00 (0/100) | 0.03 (13/400) |
| truth | R1 | 0.02 (2/100) | 0.10 (10/100) | 0.01 (1/100) | 0.00 (0/100) | 0.03 (13/400) |
| uniform | R0 | 0.03 (3/100) | 0.42 (42/100) | 0.03 (3/100) | 0.01 (1/100) | 0.12 (49/400) |
| uniform | R1 | 0.03 (3/100) | 0.41 (41/100) | 0.03 (3/100) | 0.00 (0/100) | 0.12 (47/400) |
| uniform | R2 | 0.03 (3/100) | 0.16 (16/100) | 0.02 (2/100) | 0.00 (0/100) | 0.05 (21/400) |
| contact | R2 | 0.05 (5/100) | 0.18 (18/100) | 0.02 (2/100) | 0.00 (0/100) | 0.06 (25/400) |
| shifted_contact | R2 | 0.04 (4/100) | 0.16 (16/100) | 0.02 (2/100) | 0.00 (0/100) | 0.06 (22/400) |
| approach | R2 | 0.04 (4/100) | 0.18 (18/100) | 0.02 (2/100) | 0.00 (0/100) | 0.06 (24/400) |
| reference | R2 | 0.04 (4/100) | 0.17 (17/100) | 0.02 (2/100) | 0.00 (0/100) | 0.06 (23/400) |
| contact | R1 | 0.03 (3/100) | 0.42 (42/100) | 0.03 (3/100) | 0.00 (0/100) | 0.12 (48/400) |
| reference | R1 | 0.03 (3/100) | 0.41 (41/100) | 0.04 (4/100) | 0.00 (0/100) | 0.12 (48/400) |

## Clean (lifted, no hit) · ideal

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.21 (21/98) | 0.12 (11/95) | 0.07 (7/97) | 0.41 (41/100) | 0.21 (80/390) |
| truth | R0 | 0.45 (45/100) | 0.34 (34/100) | 0.22 (22/100) | 0.63 (63/100) | 0.41 (164/400) |
| truth | R1 | 0.49 (49/100) | 0.34 (34/100) | 0.23 (23/100) | 0.79 (79/100) | 0.46 (185/400) |
| uniform | R0 | 0.47 (47/100) | 0.26 (26/100) | 0.23 (23/100) | 0.61 (61/100) | 0.39 (157/400) |
| uniform | R1 | 0.49 (49/100) | 0.26 (26/100) | 0.25 (25/100) | 0.73 (73/100) | 0.43 (173/400) |
| uniform | R2 | 0.46 (46/100) | 0.27 (27/100) | 0.22 (22/100) | 0.69 (69/100) | 0.41 (164/400) |
| contact | R2 | 0.45 (45/100) | 0.26 (26/100) | 0.21 (21/100) | 0.72 (72/100) | 0.41 (164/400) |
| shifted_contact | R2 | 0.46 (46/100) | 0.27 (27/100) | 0.22 (22/100) | 0.68 (68/100) | 0.41 (163/400) |
| approach | R2 | 0.44 (44/100) | 0.26 (26/100) | 0.21 (21/100) | 0.74 (74/100) | 0.41 (165/400) |
| reference | R2 | 0.44 (44/100) | 0.26 (26/100) | 0.21 (21/100) | 0.74 (74/100) | 0.41 (165/400) |
| contact | R1 | 0.50 (50/100) | 0.25 (25/100) | 0.24 (24/100) | 0.75 (75/100) | 0.43 (174/400) |
| reference | R1 | 0.49 (49/100) | 0.25 (25/100) | 0.23 (23/100) | 0.77 (77/100) | 0.43 (174/400) |

## Candidate false-free rate · ideal

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| uniform | R0 | 0.015 | 0.045 | 0.008 | 0.017 | 0.021 |
| uniform | R1 | 0.024 | 0.047 | 0.008 | 0.134 | 0.054 |
| uniform | R2 | 0.012 | 0.007 | 0.005 | 0.077 | 0.026 |
| contact | R2 | 0.006 | 0.007 | 0.004 | 0.018 | 0.009 |
| shifted_contact | R2 | 0.011 | 0.007 | 0.005 | 0.080 | 0.026 |
| approach | R2 | 0.006 | 0.007 | 0.005 | 0.020 | 0.010 |
| reference | R2 | 0.004 | 0.006 | 0.003 | 0.007 | 0.005 |
| contact | R1 | 0.017 | 0.047 | 0.008 | 0.060 | 0.033 |
| reference | R1 | 0.009 | 0.044 | 0.006 | 0.028 | 0.022 |

## Candidate false-blocked rate · ideal

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| uniform | R0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| uniform | R1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| uniform | R2 | 0.154 | 0.027 | 0.026 | 0.075 | 0.071 |
| contact | R2 | 0.154 | 0.027 | 0.026 | 0.075 | 0.071 |
| shifted_contact | R2 | 0.154 | 0.027 | 0.026 | 0.075 | 0.071 |
| approach | R2 | 0.154 | 0.027 | 0.026 | 0.075 | 0.071 |
| reference | R2 | 0.154 | 0.027 | 0.026 | 0.075 | 0.071 |
| contact | R1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| reference | R1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## Median |clearance error| (mm, capped at 50) · ideal

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| uniform | R0 | 0.383 | 1.796 | 0.554 | 0.002 | 0.672 |
| uniform | R1 | 0.383 | 1.796 | 0.554 | 0.002 | 0.672 |
| uniform | R2 | 0.383 | 1.796 | 0.554 | 0.002 | 0.672 |
| contact | R2 | 0.324 | 1.966 | 0.609 | 0.003 | 0.712 |
| shifted_contact | R2 | 0.419 | 1.631 | 0.652 | 0.004 | 0.666 |
| approach | R2 | 0.209 | 2.119 | 0.303 | 0.004 | 0.645 |
| reference | R2 | 0.077 | 1.076 | 0.140 | 0.001 | 0.316 |
| contact | R1 | 0.324 | 1.966 | 0.609 | 0.003 | 0.712 |
| reference | R1 | 0.077 | 1.076 | 0.140 | 0.001 | 0.316 |

## Paired (lifted) · ideal

| family | comparison | A only | B only | p |
| --- | --- | --- | --- | --- |
| clutter | contact R2 vs uniform R2 | 0 | 0 | 1.000 |
| clutter | shifted_contact R2 vs uniform R2 | 0 | 0 | 1.000 |
| clutter | approach R2 vs uniform R2 | 0 | 1 | 1.000 |
| clutter | reference R2 vs uniform R2 | 0 | 1 | 1.000 |
| clutter | contact R1 vs uniform R1 | 1 | 0 | 1.000 |
| clutter | uniform R1 vs uniform R0 | 6 | 4 | 0.754 |
| clutter | uniform R2 vs uniform R1 | 3 | 5 | 0.727 |
| clutter | uniform R1 vs top none | 19 | 5 | 0.007 |
| clutter | truth R1 vs uniform R1 | 1 | 1 | 1.000 |
| shelf | contact R2 vs uniform R2 | 0 | 0 | 1.000 |
| shelf | shifted_contact R2 vs uniform R2 | 0 | 0 | 1.000 |
| shelf | approach R2 vs uniform R2 | 0 | 0 | 1.000 |
| shelf | reference R2 vs uniform R2 | 0 | 0 | 1.000 |
| shelf | contact R1 vs uniform R1 | 0 | 0 | 1.000 |
| shelf | uniform R1 vs uniform R0 | 0 | 0 | 1.000 |
| shelf | uniform R2 vs uniform R1 | 3 | 5 | 0.727 |
| shelf | uniform R1 vs top none | 18 | 2 | 0.000 |
| shelf | truth R1 vs uniform R1 | 6 | 2 | 0.289 |
| bin | contact R2 vs uniform R2 | 0 | 1 | 1.000 |
| bin | shifted_contact R2 vs uniform R2 | 0 | 0 | 1.000 |
| bin | approach R2 vs uniform R2 | 0 | 1 | 1.000 |
| bin | reference R2 vs uniform R2 | 0 | 1 | 1.000 |
| bin | contact R1 vs uniform R1 | 0 | 1 | 1.000 |
| bin | uniform R1 vs uniform R0 | 2 | 0 | 0.500 |
| bin | uniform R2 vs uniform R1 | 0 | 4 | 0.125 |
| bin | uniform R1 vs top none | 14 | 0 | 0.000 |
| bin | truth R1 vs uniform R1 | 0 | 2 | 0.500 |
| thin | contact R2 vs uniform R2 | 8 | 5 | 0.581 |
| thin | shifted_contact R2 vs uniform R2 | 4 | 5 | 1.000 |
| thin | approach R2 vs uniform R2 | 9 | 4 | 0.267 |
| thin | reference R2 vs uniform R2 | 8 | 3 | 0.227 |
| thin | contact R1 vs uniform R1 | 8 | 6 | 0.791 |
| thin | uniform R1 vs uniform R0 | 22 | 10 | 0.050 |
| thin | uniform R2 vs uniform R1 | 1 | 5 | 0.219 |
| thin | uniform R1 vs top none | 37 | 5 | 0.000 |
| thin | truth R1 vs uniform R1 | 9 | 3 | 0.146 |
| all | contact R2 vs uniform R2 | 8 | 6 | 0.791 |
| all | shifted_contact R2 vs uniform R2 | 4 | 5 | 1.000 |
| all | approach R2 vs uniform R2 | 9 | 6 | 0.607 |
| all | reference R2 vs uniform R2 | 8 | 5 | 0.581 |
| all | contact R1 vs uniform R1 | 9 | 7 | 0.804 |
| all | uniform R1 vs uniform R0 | 30 | 14 | 0.023 |
| all | uniform R2 vs uniform R1 | 7 | 19 | 0.029 |
| all | uniform R1 vs top none | 88 | 12 | 0.000 |
| all | truth R1 vs uniform R1 | 16 | 8 | 0.152 |

## Same choice as uniform (R2) · ideal

- contact: 0.802 (321/400)
- shifted_contact: 0.897 (359/400)
- approach: 0.802 (321/400)
- reference: 0.830 (332/400)

## What uniform R1 / R2 hit · ideal

- R1: bin:bin_wally1 1, bin:obj 2, clutter:obj 3, shelf:obj 5, shelf:shelf_back 1, shelf:shelf_left 4, shelf:shelf_leg 1, shelf:shelf_right 6, shelf:shelf_top 28, shelf:table 8
- R2: bin:bin_wally1 1, bin:obj 1, clutter:obj 3, shelf:obj 3, shelf:shelf_left 1, shelf:shelf_right 2, shelf:shelf_top 8, shelf:table 3

## Lifted · stereo

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.30 (29/98) | 0.09 (8/94) | 0.12 (12/97) | 0.42 (42/100) | 0.23 (91/389) |
| truth | R0 | 0.43 (43/100) | 0.31 (31/100) | 0.23 (23/100) | 0.56 (56/100) | 0.38 (153/400) |
| truth | R1 | 0.48 (48/100) | 0.29 (29/100) | 0.24 (24/100) | 0.77 (77/100) | 0.45 (178/400) |
| uniform | R0 | 0.34 (34/100) | 0.22 (22/100) | 0.15 (15/100) | 0.42 (42/100) | 0.28 (113/400) |
| uniform | R1 | 0.42 (42/100) | 0.20 (20/100) | 0.17 (17/100) | 0.71 (71/100) | 0.38 (150/400) |
| uniform | R2 | 0.37 (37/100) | 0.18 (18/100) | 0.12 (12/100) | 0.68 (68/100) | 0.34 (135/400) |
| contact | R2 | 0.36 (36/100) | 0.18 (18/100) | 0.09 (9/100) | 0.71 (71/100) | 0.34 (134/400) |
| shifted_contact | R2 | 0.37 (37/100) | 0.18 (18/100) | 0.12 (12/100) | 0.68 (68/100) | 0.34 (135/400) |
| approach | R2 | 0.37 (37/100) | 0.18 (18/100) | 0.09 (9/100) | 0.73 (73/100) | 0.34 (137/400) |
| reference | R2 | 0.36 (36/100) | 0.18 (18/100) | 0.09 (9/100) | 0.72 (72/100) | 0.34 (135/400) |
| contact | R1 | 0.40 (40/100) | 0.21 (21/100) | 0.15 (15/100) | 0.74 (74/100) | 0.38 (150/400) |
| reference | R1 | 0.40 (40/100) | 0.21 (21/100) | 0.14 (14/100) | 0.74 (74/100) | 0.37 (149/400) |

## Abstain · stereo

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.00 (0/98) | 0.00 (0/94) | 0.00 (0/97) | 0.00 (0/100) | 0.00 (0/389) |
| truth | R0 | 0.09 (9/100) | 0.28 (28/100) | 0.47 (47/100) | 0.34 (34/100) | 0.29 (118/400) |
| truth | R1 | 0.08 (8/100) | 0.27 (27/100) | 0.47 (47/100) | 0.09 (9/100) | 0.23 (91/400) |
| uniform | R0 | 0.15 (15/100) | 0.22 (22/100) | 0.56 (56/100) | 0.39 (39/100) | 0.33 (132/400) |
| uniform | R1 | 0.08 (8/100) | 0.21 (21/100) | 0.54 (54/100) | 0.01 (1/100) | 0.21 (84/400) |
| uniform | R2 | 0.22 (22/100) | 0.59 (59/100) | 0.76 (76/100) | 0.13 (13/100) | 0.42 (170/400) |
| contact | R2 | 0.23 (23/100) | 0.62 (62/100) | 0.79 (79/100) | 0.13 (13/100) | 0.44 (177/400) |
| shifted_contact | R2 | 0.21 (21/100) | 0.59 (59/100) | 0.77 (77/100) | 0.10 (10/100) | 0.42 (167/400) |
| approach | R2 | 0.23 (23/100) | 0.61 (61/100) | 0.80 (80/100) | 0.11 (11/100) | 0.44 (175/400) |
| reference | R2 | 0.23 (23/100) | 0.62 (62/100) | 0.80 (80/100) | 0.15 (15/100) | 0.45 (180/400) |
| contact | R1 | 0.09 (9/100) | 0.21 (21/100) | 0.58 (58/100) | 0.01 (1/100) | 0.22 (89/400) |
| reference | R1 | 0.09 (9/100) | 0.21 (21/100) | 0.60 (60/100) | 0.02 (2/100) | 0.23 (92/400) |

## Approach hit (non-target, non-support) · stereo

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.57 (56/98) | 0.86 (81/94) | 0.88 (85/97) | 0.04 (4/100) | 0.58 (226/389) |
| truth | R0 | 0.02 (2/100) | 0.09 (9/100) | 0.00 (0/100) | 0.01 (1/100) | 0.03 (12/400) |
| truth | R1 | 0.01 (1/100) | 0.09 (9/100) | 0.00 (0/100) | 0.00 (0/100) | 0.03 (10/400) |
| uniform | R0 | 0.12 (12/100) | 0.52 (52/100) | 0.09 (9/100) | 0.00 (0/100) | 0.18 (73/400) |
| uniform | R1 | 0.11 (11/100) | 0.53 (53/100) | 0.09 (9/100) | 0.01 (1/100) | 0.18 (74/400) |
| uniform | R2 | 0.03 (3/100) | 0.10 (10/100) | 0.05 (5/100) | 0.00 (0/100) | 0.04 (18/400) |
| contact | R2 | 0.04 (4/100) | 0.08 (8/100) | 0.02 (2/100) | 0.00 (0/100) | 0.04 (14/400) |
| shifted_contact | R2 | 0.05 (5/100) | 0.12 (12/100) | 0.05 (5/100) | 0.00 (0/100) | 0.06 (22/400) |
| approach | R2 | 0.04 (4/100) | 0.09 (9/100) | 0.02 (2/100) | 0.00 (0/100) | 0.04 (15/400) |
| reference | R2 | 0.03 (3/100) | 0.08 (8/100) | 0.02 (2/100) | 0.00 (0/100) | 0.03 (13/400) |
| contact | R1 | 0.12 (12/100) | 0.53 (53/100) | 0.06 (6/100) | 0.01 (1/100) | 0.18 (72/400) |
| reference | R1 | 0.11 (11/100) | 0.53 (53/100) | 0.05 (5/100) | 0.01 (1/100) | 0.17 (70/400) |

## Clean (lifted, no hit) · stereo

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.18 (18/98) | 0.05 (5/94) | 0.06 (6/97) | 0.42 (42/100) | 0.18 (71/389) |
| truth | R0 | 0.41 (41/100) | 0.28 (28/100) | 0.23 (23/100) | 0.56 (56/100) | 0.37 (148/400) |
| truth | R1 | 0.47 (47/100) | 0.26 (26/100) | 0.24 (24/100) | 0.77 (77/100) | 0.43 (174/400) |
| uniform | R0 | 0.30 (30/100) | 0.14 (14/100) | 0.13 (13/100) | 0.42 (42/100) | 0.25 (99/400) |
| uniform | R1 | 0.39 (39/100) | 0.12 (12/100) | 0.15 (15/100) | 0.71 (71/100) | 0.34 (137/400) |
| uniform | R2 | 0.34 (34/100) | 0.15 (15/100) | 0.10 (10/100) | 0.68 (68/100) | 0.32 (127/400) |
| contact | R2 | 0.34 (34/100) | 0.15 (15/100) | 0.09 (9/100) | 0.71 (71/100) | 0.32 (129/400) |
| shifted_contact | R2 | 0.35 (35/100) | 0.14 (14/100) | 0.10 (10/100) | 0.68 (68/100) | 0.32 (127/400) |
| approach | R2 | 0.35 (35/100) | 0.15 (15/100) | 0.09 (9/100) | 0.73 (73/100) | 0.33 (132/400) |
| reference | R2 | 0.34 (34/100) | 0.15 (15/100) | 0.09 (9/100) | 0.72 (72/100) | 0.33 (130/400) |
| contact | R1 | 0.38 (38/100) | 0.13 (13/100) | 0.15 (15/100) | 0.74 (74/100) | 0.35 (140/400) |
| reference | R1 | 0.39 (39/100) | 0.13 (13/100) | 0.14 (14/100) | 0.74 (74/100) | 0.35 (140/400) |

## Candidate false-free rate · stereo

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| uniform | R0 | 0.014 | 0.051 | 0.005 | 0.031 | 0.025 |
| uniform | R1 | 0.026 | 0.054 | 0.006 | 0.111 | 0.050 |
| uniform | R2 | 0.005 | 0.004 | 0.002 | 0.054 | 0.017 |
| contact | R2 | 0.004 | 0.004 | 0.001 | 0.024 | 0.008 |
| shifted_contact | R2 | 0.006 | 0.004 | 0.001 | 0.060 | 0.018 |
| approach | R2 | 0.003 | 0.004 | 0.001 | 0.025 | 0.008 |
| reference | R2 | 0.002 | 0.004 | 0.001 | 0.017 | 0.006 |
| contact | R1 | 0.026 | 0.051 | 0.005 | 0.070 | 0.038 |
| reference | R1 | 0.016 | 0.049 | 0.004 | 0.044 | 0.028 |

## Candidate false-blocked rate · stereo

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| uniform | R0 | 0.153 | 0.064 | 0.077 | 0.015 | 0.077 |
| uniform | R1 | 0.122 | 0.067 | 0.075 | 0.073 | 0.084 |
| uniform | R2 | 0.283 | 0.114 | 0.096 | 0.141 | 0.159 |
| contact | R2 | 0.283 | 0.116 | 0.096 | 0.141 | 0.160 |
| shifted_contact | R2 | 0.283 | 0.114 | 0.096 | 0.142 | 0.159 |
| approach | R2 | 0.285 | 0.116 | 0.097 | 0.143 | 0.161 |
| reference | R2 | 0.286 | 0.117 | 0.097 | 0.144 | 0.161 |
| contact | R1 | 0.121 | 0.071 | 0.076 | 0.074 | 0.086 |
| reference | R1 | 0.130 | 0.072 | 0.077 | 0.078 | 0.089 |

## Median |clearance error| (mm, capped at 50) · stereo

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| uniform | R0 | 1.395 | 7.018 | 6.326 | 0.460 | 3.743 |
| uniform | R1 | 1.395 | 7.018 | 6.326 | 0.460 | 3.743 |
| uniform | R2 | 1.395 | 7.018 | 6.326 | 0.460 | 3.743 |
| contact | R2 | 1.563 | 6.965 | 6.485 | 0.496 | 3.821 |
| shifted_contact | R2 | 1.584 | 7.129 | 6.461 | 0.461 | 3.851 |
| approach | R2 | 1.440 | 7.265 | 6.511 | 0.480 | 3.865 |
| reference | R2 | 1.260 | 6.865 | 6.465 | 0.527 | 3.724 |
| contact | R1 | 1.563 | 6.965 | 6.485 | 0.496 | 3.821 |
| reference | R1 | 1.260 | 6.865 | 6.465 | 0.527 | 3.724 |

## Paired (lifted) · stereo

| family | comparison | A only | B only | p |
| --- | --- | --- | --- | --- |
| clutter | contact R2 vs uniform R2 | 2 | 3 | 1.000 |
| clutter | shifted_contact R2 vs uniform R2 | 1 | 1 | 1.000 |
| clutter | approach R2 vs uniform R2 | 3 | 3 | 1.000 |
| clutter | reference R2 vs uniform R2 | 2 | 3 | 1.000 |
| clutter | contact R1 vs uniform R1 | 1 | 3 | 0.625 |
| clutter | uniform R1 vs uniform R0 | 11 | 3 | 0.057 |
| clutter | uniform R2 vs uniform R1 | 4 | 9 | 0.267 |
| clutter | uniform R1 vs top none | 19 | 6 | 0.015 |
| clutter | truth R1 vs uniform R1 | 8 | 2 | 0.109 |
| shelf | contact R2 vs uniform R2 | 0 | 0 | 1.000 |
| shelf | shifted_contact R2 vs uniform R2 | 0 | 0 | 1.000 |
| shelf | approach R2 vs uniform R2 | 0 | 0 | 1.000 |
| shelf | reference R2 vs uniform R2 | 0 | 0 | 1.000 |
| shelf | contact R1 vs uniform R1 | 1 | 0 | 1.000 |
| shelf | uniform R1 vs uniform R0 | 2 | 4 | 0.688 |
| shelf | uniform R2 vs uniform R1 | 4 | 6 | 0.754 |
| shelf | uniform R1 vs top none | 14 | 2 | 0.004 |
| shelf | truth R1 vs uniform R1 | 12 | 3 | 0.035 |
| bin | contact R2 vs uniform R2 | 0 | 3 | 0.250 |
| bin | shifted_contact R2 vs uniform R2 | 0 | 0 | 1.000 |
| bin | approach R2 vs uniform R2 | 0 | 3 | 0.250 |
| bin | reference R2 vs uniform R2 | 0 | 3 | 0.250 |
| bin | contact R1 vs uniform R1 | 1 | 3 | 0.625 |
| bin | uniform R1 vs uniform R0 | 2 | 0 | 0.500 |
| bin | uniform R2 vs uniform R1 | 1 | 6 | 0.125 |
| bin | uniform R1 vs top none | 9 | 4 | 0.267 |
| bin | truth R1 vs uniform R1 | 10 | 3 | 0.092 |
| thin | contact R2 vs uniform R2 | 6 | 3 | 0.508 |
| thin | shifted_contact R2 vs uniform R2 | 4 | 4 | 1.000 |
| thin | approach R2 vs uniform R2 | 7 | 2 | 0.180 |
| thin | reference R2 vs uniform R2 | 6 | 2 | 0.289 |
| thin | contact R1 vs uniform R1 | 5 | 2 | 0.453 |
| thin | uniform R1 vs uniform R0 | 37 | 8 | 0.000 |
| thin | uniform R2 vs uniform R1 | 3 | 6 | 0.508 |
| thin | uniform R1 vs top none | 31 | 2 | 0.000 |
| thin | truth R1 vs uniform R1 | 7 | 1 | 0.070 |
| all | contact R2 vs uniform R2 | 8 | 9 | 1.000 |
| all | shifted_contact R2 vs uniform R2 | 5 | 5 | 1.000 |
| all | approach R2 vs uniform R2 | 10 | 8 | 0.815 |
| all | reference R2 vs uniform R2 | 8 | 8 | 1.000 |
| all | contact R1 vs uniform R1 | 8 | 8 | 1.000 |
| all | uniform R1 vs uniform R0 | 52 | 15 | 0.000 |
| all | uniform R2 vs uniform R1 | 12 | 27 | 0.024 |
| all | uniform R1 vs top none | 73 | 14 | 0.000 |
| all | truth R1 vs uniform R1 | 37 | 9 | 0.000 |

## Same choice as uniform (R2) · stereo

- contact: 0.830 (332/400)
- shifted_contact: 0.870 (348/400)
- approach: 0.823 (329/400)
- reference: 0.855 (342/400)

## What uniform R1 / R2 hit · stereo

- R1: bin:bin_wallx0 2, bin:bin_wally0 4, bin:bin_wally1 2, bin:table 1, clutter:obj 13, shelf:obj 10, shelf:shelf_back 3, shelf:shelf_left 2, shelf:shelf_leg 3, shelf:shelf_right 7, shelf:shelf_top 29, shelf:table 13, thin:obj 1
- R2: bin:bin_wally0 2, bin:bin_wally1 2, bin:table 1, clutter:obj 3, shelf:obj 2, shelf:shelf_back 2, shelf:shelf_leg 1, shelf:shelf_right 1, shelf:shelf_top 3, shelf:table 2

## Multi-object and occlusion (ideal, uniform R2 and truth R1)

### clutter
- objects 0–5: uniform R2 lifted 0.83, truth R1 0.83 (n = 6)
- objects 6–7: uniform R2 lifted 0.39, truth R1 0.43 (n = 51)
- objects 8–10: uniform R2 lifted 0.56, truth R1 0.56 (n = 43)
- target points low (tertiles 2875/5468): lifted 0.55 (n = 33)
- target points mid (tertiles 2875/5468): lifted 0.59 (n = 34)
- target points high (tertiles 2875/5468): lifted 0.33 (n = 33)

### bin
- objects 0–5: uniform R2 lifted 0.23, truth R1 0.26 (n = 35)
- objects 6–7: uniform R2 lifted 0.27, truth R1 0.27 (n = 41)
- objects 8–10: uniform R2 lifted 0.12, truth R1 0.17 (n = 24)
- target points low (tertiles 1272/2431): lifted 0.09 (n = 33)
- target points mid (tertiles 1272/2431): lifted 0.27 (n = 33)
- target points high (tertiles 1272/2431): lifted 0.29 (n = 34)

## Dynamic (120 scenes)

### ideal_stale

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.11 (3/27) | 0.07 (2/30) | 0.12 (3/26) | 0.13 (4/30) | 0.11 (12/113) |
| uniform | R1 | 0.23 (7/30) | 0.10 (3/30) | 0.13 (4/30) | 0.50 (15/30) | 0.24 (29/120) |
| uniform | R2 | 0.23 (7/30) | 0.10 (3/30) | 0.10 (3/30) | 0.50 (15/30) | 0.23 (28/120) |
| contact | R2 | 0.20 (6/30) | 0.10 (3/30) | 0.10 (3/30) | 0.57 (17/30) | 0.24 (29/120) |
| truth | R1 | 0.23 (7/30) | 0.13 (4/30) | 0.17 (5/30) | 0.57 (17/30) | 0.28 (33/120) |

approach hit

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| uniform | R1 | 0.07 (2/30) | 0.50 (15/30) | 0.07 (2/30) | 0.00 (0/30) | 0.16 (19/120) |
| uniform | R2 | 0.03 (1/30) | 0.07 (2/30) | 0.00 (0/30) | 0.00 (0/30) | 0.03 (3/120) |

### ideal_update

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.30 (9/30) | 0.10 (3/29) | 0.11 (3/27) | 0.40 (12/30) | 0.23 (27/116) |
| uniform | R1 | 0.50 (15/30) | 0.37 (11/30) | 0.20 (6/30) | 0.80 (24/30) | 0.47 (56/120) |
| uniform | R2 | 0.43 (13/30) | 0.20 (6/30) | 0.07 (2/30) | 0.57 (17/30) | 0.32 (38/120) |
| contact | R2 | 0.43 (13/30) | 0.20 (6/30) | 0.07 (2/30) | 0.53 (16/30) | 0.31 (37/120) |
| truth | R1 | 0.50 (15/30) | 0.43 (13/30) | 0.20 (6/30) | 0.83 (25/30) | 0.49 (59/120) |

approach hit

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| uniform | R1 | 0.07 (2/30) | 0.60 (18/30) | 0.03 (1/30) | 0.07 (2/30) | 0.19 (23/120) |
| uniform | R2 | 0.03 (1/30) | 0.03 (1/30) | 0.00 (0/30) | 0.00 (0/30) | 0.02 (2/120) |

### stereo_stale

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.10 (3/30) | 0.03 (1/30) | 0.19 (5/27) | 0.20 (6/30) | 0.13 (15/117) |
| uniform | R1 | 0.20 (6/30) | 0.07 (2/30) | 0.13 (4/30) | 0.47 (14/30) | 0.22 (26/120) |
| uniform | R2 | 0.20 (6/30) | 0.07 (2/30) | 0.10 (3/30) | 0.47 (14/30) | 0.21 (25/120) |
| contact | R2 | 0.20 (6/30) | 0.07 (2/30) | 0.10 (3/30) | 0.40 (12/30) | 0.19 (23/120) |
| truth | R1 | 0.17 (5/30) | 0.03 (1/30) | 0.17 (5/30) | 0.47 (14/30) | 0.21 (25/120) |

approach hit

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| uniform | R1 | 0.07 (2/30) | 0.50 (15/30) | 0.23 (7/30) | 0.00 (0/30) | 0.20 (24/120) |
| uniform | R2 | 0.03 (1/30) | 0.10 (3/30) | 0.00 (0/30) | 0.00 (0/30) | 0.03 (4/120) |

### stereo_update

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| top | none | 0.31 (9/29) | 0.24 (7/29) | 0.15 (4/26) | 0.33 (10/30) | 0.26 (30/114) |
| uniform | R1 | 0.40 (12/30) | 0.30 (9/30) | 0.17 (5/30) | 0.67 (20/30) | 0.38 (46/120) |
| uniform | R2 | 0.17 (5/30) | 0.07 (2/30) | 0.00 (0/30) | 0.37 (11/30) | 0.15 (18/120) |
| contact | R2 | 0.17 (5/30) | 0.07 (2/30) | 0.00 (0/30) | 0.27 (8/30) | 0.12 (15/120) |
| truth | R1 | 0.50 (15/30) | 0.30 (9/30) | 0.20 (6/30) | 0.80 (24/30) | 0.45 (54/120) |

approach hit

| planner | rule | clutter | shelf | bin | thin | all |
| --- | --- | --- | --- | --- | --- | --- |
| uniform | R1 | 0.17 (5/30) | 0.60 (18/30) | 0.07 (2/30) | 0.03 (1/30) | 0.22 (26/120) |
| uniform | R2 | 0.00 (0/30) | 0.03 (1/30) | 0.00 (0/30) | 0.00 (0/30) | 0.01 (1/120) |

- ideal uniform R2: update only 19, stale only 9, p = 0.087
- ideal uniform R1: update only 31, stale only 4, p = 0.000
- ideal top none: update only 17, stale only 5, p = 0.017
- stereo uniform R2: update only 8, stale only 15, p = 0.210
- stereo uniform R1: update only 24, stale only 4, p = 0.000
- stereo top none: update only 22, stale only 7, p = 0.008
- ideal stale: target barely observed in 7/120 scenes
- ideal update: target barely observed in 4/120 scenes
- stereo stale: target barely observed in 3/120 scenes
- stereo update: target barely observed in 6/120 scenes

## Pick and place (60 scenes)

### ideal
- top none clutter: lifted 0.33, placed 0.20 (6/30; placed | lifted 6/10)
- top none thin: lifted 0.37, placed 0.20 (6/30; placed | lifted 6/11)
- uniform R2 clutter: lifted 0.50, placed 0.43 (13/30; placed | lifted 13/15)
- uniform R2 thin: lifted 0.67, placed 0.40 (12/30; placed | lifted 12/20)
- contact R2 clutter: lifted 0.47, placed 0.40 (12/30; placed | lifted 12/14)
- contact R2 thin: lifted 0.60, placed 0.43 (13/30; placed | lifted 13/18)
- truth R1 clutter: lifted 0.53, placed 0.37 (11/30; placed | lifted 11/16)
- truth R1 thin: lifted 0.63, placed 0.43 (13/30; placed | lifted 13/19)

### stereo
- top none clutter: lifted 0.33, placed 0.23 (7/30; placed | lifted 7/10)
- top none thin: lifted 0.37, placed 0.20 (6/30; placed | lifted 6/11)
- uniform R2 clutter: lifted 0.37, placed 0.33 (10/30; placed | lifted 10/11)
- uniform R2 thin: lifted 0.63, placed 0.43 (13/30; placed | lifted 13/19)
- contact R2 clutter: lifted 0.37, placed 0.33 (10/30; placed | lifted 10/11)
- contact R2 thin: lifted 0.63, placed 0.37 (11/30; placed | lifted 11/19)
- truth R1 clutter: lifted 0.40, placed 0.27 (8/30; placed | lifted 8/12)
- truth R1 thin: lifted 0.67, placed 0.40 (12/30; placed | lifted 12/20)

## Bin: every candidate in the cone (4000 samples) vs main (1000, top 100)

- ideal: candidates per scene 514; scenes with 0 truth-feasible 55/97 → 36/97
  - top none: lifted 12 → 11 (new only 3, old only 4, p = 1.000); abstain 0 → 0; hit 87 → 88
  - uniform R1: lifted 26 → 33 (new only 8, old only 1, p = 0.039); abstain 54 → 34; hit 3 → 12
  - uniform R2: lifted 22 → 29 (new only 7, old only 0, p = 0.016); abstain 60 → 47; hit 2 → 5
  - contact R2: lifted 21 → 28 (new only 7, old only 0, p = 0.016); abstain 62 → 49; hit 2 → 5
  - truth R1: lifted 24 → 32 (new only 8, old only 0, p = 0.008); abstain 58 → 39; hit 1 → 3
- stereo: candidates per scene 474; scenes with 0 truth-feasible 44/97 → 21/97
  - top none: lifted 12 → 11 (new only 2, old only 3, p = 1.000); abstain 0 → 0; hit 85 → 86
  - uniform R1: lifted 17 → 24 (new only 7, old only 0, p = 0.016); abstain 54 → 25; hit 9 → 24
  - uniform R2: lifted 12 → 17 (new only 5, old only 0, p = 0.062); abstain 76 → 58; hit 5 → 6
  - contact R2: lifted 9 → 14 (new only 5, old only 0, p = 0.062); abstain 79 → 61; hit 2 → 4
  - truth R1: lifted 24 → 30 (new only 8, old only 2, p = 0.109); abstain 47 → 24; hit 0 → 1

## Deep insertion (150 scenes)

### ideal

| family | planner | rule | n | lifted | abstain | hit | mean depth (mm) | false free (deep variants) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clutter | uniform | R2 | 50 | 0.48 | 0.16 | 0.02 | 0.0 | 0.009 |
| clutter | uniform+deep | R2 | 50 | 0.48 | 0.16 | 0.02 | 13.1 | 0.018 |
| clutter | contact+deep | R2 | 50 | 0.46 | 0.18 | 0.04 | 12.7 | 0.007 |
| clutter | approach+deep | R2 | 50 | 0.44 | 0.20 | 0.04 | 12.0 | 0.007 |
| clutter | reference+deep | R2 | 50 | 0.44 | 0.20 | 0.04 | 12.0 | 0.003 |
| clutter | truth | R1 | 50 | 0.52 | 0.14 | 0.02 | 0.0 | nan |
| clutter | truth+deep | R1 | 50 | 0.50 | 0.14 | 0.02 | 11.2 | nan |
| shelf | uniform | R2 | 50 | 0.32 | 0.36 | 0.12 | 0.0 | 0.005 |
| shelf | uniform+deep | R2 | 50 | 0.34 | 0.36 | 0.16 | 25.6 | 0.008 |
| shelf | contact+deep | R2 | 50 | 0.34 | 0.36 | 0.18 | 24.7 | 0.008 |
| shelf | approach+deep | R2 | 50 | 0.32 | 0.34 | 0.18 | 25.5 | 0.009 |
| shelf | reference+deep | R2 | 50 | 0.32 | 0.36 | 0.16 | 25.3 | 0.006 |
| shelf | truth | R1 | 50 | 0.34 | 0.30 | 0.10 | 0.0 | nan |
| shelf | truth+deep | R1 | 50 | 0.42 | 0.30 | 0.14 | 24.6 | nan |
| thin | uniform | R2 | 50 | 0.78 | 0.12 | 0.00 | 0.0 | 0.083 |
| thin | uniform+deep | R2 | 50 | 0.76 | 0.12 | 0.00 | 3.2 | 0.039 |
| thin | contact+deep | R2 | 50 | 0.82 | 0.06 | 0.00 | 2.3 | 0.007 |
| thin | approach+deep | R2 | 50 | 0.80 | 0.06 | 0.00 | 2.6 | 0.010 |
| thin | reference+deep | R2 | 50 | 0.82 | 0.14 | 0.00 | 2.1 | 0.002 |
| thin | truth | R1 | 50 | 0.84 | 0.12 | 0.00 | 0.0 | nan |
| thin | truth+deep | R1 | 50 | 0.84 | 0.12 | 0.00 | 2.3 | nan |
| all | uniform | R2 | 150 | 0.53 | 0.21 | 0.05 | 0.0 | 0.033 |
| all | uniform+deep | R2 | 150 | 0.53 | 0.21 | 0.06 | 12.8 | 0.022 |
| all | contact+deep | R2 | 150 | 0.54 | 0.20 | 0.07 | 11.8 | 0.007 |
| all | approach+deep | R2 | 150 | 0.52 | 0.20 | 0.07 | 12.0 | 0.009 |
| all | reference+deep | R2 | 150 | 0.53 | 0.23 | 0.07 | 12.0 | 0.004 |
| all | truth | R1 | 150 | 0.57 | 0.19 | 0.04 | 0.0 | nan |
| all | truth+deep | R1 | 150 | 0.59 | 0.19 | 0.05 | 11.8 | nan |

- clutter uniform+deep vs uniform: 1 vs 1 (p = 1.000)
- clutter contact+deep vs uniform+deep: 0 vs 1 (p = 1.000)
- clutter approach+deep vs uniform+deep: 0 vs 2 (p = 0.500)
- clutter reference+deep vs uniform+deep: 0 vs 2 (p = 0.500)
- clutter truth+deep vs truth: 0 vs 1 (p = 1.000)
- shelf uniform+deep vs uniform: 2 vs 1 (p = 1.000)
- shelf contact+deep vs uniform+deep: 0 vs 0 (p = 1.000)
- shelf approach+deep vs uniform+deep: 0 vs 1 (p = 1.000)
- shelf reference+deep vs uniform+deep: 0 vs 1 (p = 1.000)
- shelf truth+deep vs truth: 5 vs 1 (p = 0.219)
- thin uniform+deep vs uniform: 0 vs 1 (p = 1.000)
- thin contact+deep vs uniform+deep: 4 vs 1 (p = 0.375)
- thin approach+deep vs uniform+deep: 4 vs 2 (p = 0.688)
- thin reference+deep vs uniform+deep: 4 vs 1 (p = 0.375)
- thin truth+deep vs truth: 0 vs 0 (p = 1.000)
- all uniform+deep vs uniform: 3 vs 3 (p = 1.000)
- all contact+deep vs uniform+deep: 4 vs 2 (p = 0.688)
- all approach+deep vs uniform+deep: 4 vs 5 (p = 1.000)
- all reference+deep vs uniform+deep: 4 vs 4 (p = 1.000)
- all truth+deep vs truth: 5 vs 2 (p = 0.453)

### stereo

| family | planner | rule | n | lifted | abstain | hit | mean depth (mm) | false free (deep variants) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clutter | uniform | R2 | 50 | 0.42 | 0.24 | 0.04 | 0.0 | 0.004 |
| clutter | uniform+deep | R2 | 50 | 0.42 | 0.24 | 0.06 | 16.1 | 0.005 |
| clutter | contact+deep | R2 | 50 | 0.38 | 0.26 | 0.04 | 15.4 | 0.002 |
| clutter | approach+deep | R2 | 50 | 0.40 | 0.24 | 0.06 | 15.8 | 0.003 |
| clutter | reference+deep | R2 | 50 | 0.40 | 0.26 | 0.04 | 15.9 | 0.001 |
| clutter | truth | R1 | 50 | 0.44 | 0.12 | 0.02 | 0.0 | nan |
| clutter | truth+deep | R1 | 50 | 0.50 | 0.12 | 0.02 | 14.3 | nan |
| shelf | uniform | R2 | 50 | 0.16 | 0.56 | 0.10 | 0.0 | 0.002 |
| shelf | uniform+deep | R2 | 50 | 0.26 | 0.56 | 0.12 | 19.1 | 0.003 |
| shelf | contact+deep | R2 | 50 | 0.24 | 0.60 | 0.08 | 17.5 | 0.002 |
| shelf | approach+deep | R2 | 50 | 0.26 | 0.60 | 0.08 | 18.5 | 0.002 |
| shelf | reference+deep | R2 | 50 | 0.24 | 0.60 | 0.08 | 18.0 | 0.003 |
| shelf | truth | R1 | 50 | 0.28 | 0.30 | 0.08 | 0.0 | nan |
| shelf | truth+deep | R1 | 50 | 0.32 | 0.30 | 0.14 | 23.7 | nan |
| thin | uniform | R2 | 50 | 0.78 | 0.12 | 0.00 | 0.0 | 0.055 |
| thin | uniform+deep | R2 | 50 | 0.74 | 0.12 | 0.00 | 4.3 | 0.029 |
| thin | contact+deep | R2 | 50 | 0.80 | 0.10 | 0.00 | 2.4 | 0.017 |
| thin | approach+deep | R2 | 50 | 0.78 | 0.10 | 0.00 | 2.2 | 0.019 |
| thin | reference+deep | R2 | 50 | 0.80 | 0.14 | 0.00 | 2.1 | 0.015 |
| thin | truth | R1 | 50 | 0.84 | 0.06 | 0.00 | 0.0 | nan |
| thin | truth+deep | R1 | 50 | 0.82 | 0.06 | 0.00 | 1.3 | nan |
| all | uniform | R2 | 150 | 0.45 | 0.31 | 0.05 | 0.0 | 0.021 |
| all | uniform+deep | R2 | 150 | 0.47 | 0.31 | 0.06 | 11.7 | 0.013 |
| all | contact+deep | R2 | 150 | 0.47 | 0.32 | 0.04 | 10.1 | 0.007 |
| all | approach+deep | R2 | 150 | 0.48 | 0.31 | 0.05 | 10.4 | 0.008 |
| all | reference+deep | R2 | 150 | 0.48 | 0.33 | 0.04 | 10.4 | 0.006 |
| all | truth | R1 | 150 | 0.52 | 0.16 | 0.03 | 0.0 | nan |
| all | truth+deep | R1 | 150 | 0.55 | 0.16 | 0.05 | 12.1 | nan |

- clutter uniform+deep vs uniform: 0 vs 0 (p = 1.000)
- clutter contact+deep vs uniform+deep: 0 vs 2 (p = 0.500)
- clutter approach+deep vs uniform+deep: 1 vs 2 (p = 1.000)
- clutter reference+deep vs uniform+deep: 1 vs 2 (p = 1.000)
- clutter truth+deep vs truth: 3 vs 0 (p = 0.250)
- shelf uniform+deep vs uniform: 5 vs 0 (p = 0.062)
- shelf contact+deep vs uniform+deep: 0 vs 1 (p = 1.000)
- shelf approach+deep vs uniform+deep: 0 vs 0 (p = 1.000)
- shelf reference+deep vs uniform+deep: 0 vs 1 (p = 1.000)
- shelf truth+deep vs truth: 5 vs 3 (p = 0.727)
- thin uniform+deep vs uniform: 0 vs 2 (p = 0.500)
- thin contact+deep vs uniform+deep: 4 vs 1 (p = 0.375)
- thin approach+deep vs uniform+deep: 4 vs 2 (p = 0.688)
- thin reference+deep vs uniform+deep: 4 vs 1 (p = 0.375)
- thin truth+deep vs truth: 0 vs 1 (p = 1.000)
- all uniform+deep vs uniform: 5 vs 2 (p = 0.453)
- all contact+deep vs uniform+deep: 4 vs 4 (p = 1.000)
- all approach+deep vs uniform+deep: 5 vs 4 (p = 1.000)
- all reference+deep vs uniform+deep: 5 vs 4 (p = 1.000)
- all truth+deep vs truth: 8 vs 4 (p = 0.388)

## Clearing a clutter scene object by object

| policy | scenes | objects | picked | cleared scenes | attempts | approach hits | abstentions |
| --- | --- | --- | --- | --- | --- | --- | --- |
| map | 20 | 149 | 91 | 1 | 208 | 3 | 14 |
| none | 20 | 149 | 77 | 0 | 209 | 79 | 0 |


## Calibration: best τ = 0.4

