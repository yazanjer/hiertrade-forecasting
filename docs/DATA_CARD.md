# DATA CARD - Paper F-II (HierTradeNet), wider Iraqi mirror panel

Source of every number: raw cache `trackf_f2_comtrade_raw.tar.gz` and `trackf_f2_aux_raw.tar.gz` on branch `r/f2-pull`
(commit message "final complete=True new_calls=3025"). Pull job `src/hiertradenet/data/f2_pull.py` at commit bb6f056 on
a 2-vCPU machine, 2026-12-17 14:20 to 2026-12-18 08:08 UTC (17.8 h),
3,025 new Comtrade calls (keyless preview API), 17 quota waits; 1,722 F-I responses reused from F-I branch r/gate1-pull.
Total cached responses: 4,747.

## Partner selection (rule fixed before the pull; configs/data/f2_pull.json)
24 candidate reporters scanned with the 2023 annual TOTAL (X, M) and a June 2023 monthly probe. Kept: monthly reporters
with 2023 mirror value >= USD 250 million in a flow, ranked by X+M, at most 12. Selected (flows): KR (X, M), NL (X, M),
GR (M), IT (X, M), DE (X, M), FR (X, M), ES (M), SA (X), BR (X), TH (X), JP (X), EG (X). Jordan had no monthly data for
June 2023 and was not selected. Full scan table: `partner_selection.json` on r/f2-pull.

## Panel (src/hiertradenet/panel2.py, configs/data/f2_panel.json)
Window per partner-flow: from the first month of the run of consecutively reported months ending at the last reported
month (last month must be >= 2024-12); dropped when shorter than 96 months. Chapter selection as F-I (90 % of value up to
2022-12, remainder OTHER, plus TOTAL).

| Partner | Flow | Start | End | Months |
|---|---|---|---|---|
| TR | X, M | 2003-06 | 2025-12 | 271 |
| CN | X, M | 2016-01 | 2024-12 | 108 (no 2025 monthly data in the preview API on 2026-12-18) |
| IN | X, M | 2011-01 | 2025-12 | 180 |
| US | X, M | 2010-01 | 2025-12 | 192 |
| KR | X, M | 2013-01 | 2025-12 | 156 |
| NL, IT, DE, FR | X, M | 2012-01 | 2025-12 | 168 |
| GR | M | 2012-11 | 2025-12 | 158 |
| SA | X | 2018-01 | 2025-12 | 96 |
| BR, TH, JP, EG | X | 2012-01 | 2025-12 | 168 |
| ES | M | 2021-12 | 2025-12 | 49, dropped (gap 2021-11) |

Result: 256 series = 230 bottom (chapters + OTHER) + 24 partner TOTAL + 2 national nodes (224 import-side, 32 export-side).
National nodes IRQ_X_ALL and IRQ_M_ALL sum the partner TOTALs observed from 2013-01 to 2025-12
(X: BR DE EG FR IN IT JP KR NL TH TR US; M: DE FR GR IN IT KR NL TR US). CN and SA are partner subtrees outside the
national nodes. The F-I 101 series are reproduced exactly by the same code on the F-I cache (check 2026-12-17).

## Coverage of World Bank merchandise totals (sum of partner TOTALs / WDI TM or TX)
| Year | Imports F-II | Imports F-I | Exports F-II | Exports F-I |
|---|---|---|---|---|
| 2023 | 64 % | 50 % | 103 % | 76 % |
| 2024 | 52 % | 39 % | 103 % | 77 % |
| 2025 | 34 % | 21 % | 62 % | 39 % (CN missing) |
Export-side mirror sums exceed the WDI total in 2023-2024 (CIF valuation of partner imports; WDI partly built from partner data).

## Auxiliary (aux_manifest.json)
WDI TM/TX/NE.IMP/NE.EXP (200); WDI PA.NUS.FCRF, FP.CPI.TOTL, NY.GDP (request failed, not used); FRED Brent, US CPI,
DEXCHUS, DEXINUS, DEXKOUS, DEXJPUS, DEXUSEU, DEXBZUS, DEXTHUS, DEXMAUS, CCUSMA02TRM618N (TRY), DTWEXBGS; EIA Brent; GPR index; IMF IMTS.
