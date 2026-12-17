## Arm-level summary (5-arm methodology ablation, 3 seeds x 40 problems)

Lower sim = better. `speedup` = geomean over problems of baseline/best (median seed).

| arm | runs | problems | geo speedup | median speedup | mean score calls | mean wall (s) | mean ktok in | mean ktok out |
|-----|------|----------|-------------|----------------|------------------|---------------|--------------|---------------|
| FULL | 120 | 40 | 1.158 | 1.237 | 17.5 | 255 | 287.6 | 18.5 |
| NOA | 120 | 40 | 1.130 | 1.104 | 17.5 | 253 | 282.7 | 18.4 |
| NOB | 120 | 40 | 1.114 | 1.037 | 17.1 | 248 | 272.7 | 17.8 |
| NOC | 120 | 40 | 1.152 | 1.210 | 17.1 | 257 | 281.4 | 18.7 |
| NOADV | 120 | 40 | 1.146 | 1.186 | 17.5 | 259 | 291.9 | 18.9 |

