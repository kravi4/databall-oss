# Historical data quality

[All papers](README.md) · [Research home](../README.md)

## 038 · Reconstructing NBA player histories under incomplete information

[PDF](038/main.pdf) · [LaTeX](038/main.tex) · [Figures](038/) · Code · [models](../../implementations/source/warehouse/history_ab/models.py) · [bench](../../implementations/source/warehouse/history_ab/bench.py) · 11 pages

A player can be traded without appearing for the acquiring team. A team can announce a trade of draft rights without employing the prospect. We examine the resulting measurement problem across twelve NBA seasons. Of 963 movement legs under review, 359 pass an extended evidence rule. A separate identity crosswalk agrees on 303, while only 31 have a matching destination in our selected NBA extracts. On 1,675 strict veteran arrivals, adding movement and injury signals to a matched calibration model increases points, rebounds and assists error by 0.00326. We retain the incumbent forecasts and release a private, reversible reconstruction with separate historical and prediction clocks.
