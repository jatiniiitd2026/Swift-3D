# Selection of `aug190m`

Source checkpoint: `checkpoints/swift3d_190m_cw_augmented/final.pt` (step 190,316,544)
SHA-256: `39c21f1dce274af9d30e6d5d88f1811a6007eac6e1e59a808e736e9fd469c731`

Rule: reports/MODEL_SELECTION_PROTOCOL.md (pre-registered 2026-11-26).

| policy | S | 95% CI | L_CCW | L_CW | L_Mixed | pre-lap crash | crash | median lap s | track SD |
|---|---|---|---|---|---|---|---|---|---|
| aug190m | 27.03 | [20.4, 33.7] | 44.28 | 8.44 | 28.37 | 63.27 | 71.38 | 7.93 | 24.1 |
| aug200m | 23.36 | [16.9, 30.2] | 41.34 | 6.65 | 22.10 | 64.75 | 71.12 | 7.82 | 23.9 |
| baseline180m | 22.38 | [16.3, 28.6] | 43.12 | 4.64 | 19.38 | 67.04 | 76.81 | 7.96 | 23.8 |
| ccw190m | 18.98 | [13.5, 24.5] | 40.69 | 3.53 | 12.71 | 69.14 | 80.21 | 7.35 | 22.5 |
| ccw200m | 18.06 | [12.6, 23.7] | 37.83 | 2.00 | 14.34 | 68.03 | 76.10 | 6.15 | 21.9 |

Decision trail:
* Primary: highest S = aug190m (27.03%). Within 1.0 pp: ['aug190m']
