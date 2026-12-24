Raw price data

File:        ember_hourly_Germany.csv
Source:      Ember, European Wholesale Electricity Price Data (hourly), country file for Germany
             https://ember-energy.org/data/european-wholesale-electricity-price-data/
Upstream:    ENTSO-E Transparency Platform (day-ahead prices, DE-LU bidding zone)
Licence:     CC BY 4.0, attribution: Ember. Redistributed here unchanged.
Obtained:    2026-11-29
Coverage:    2015-01-01 00:00 to 2026-11-30 22:00 (UTC), 104,447 hourly rows
Columns:     Country, ISO3 Code, Datetime (UTC), Datetime (Local), Price (EUR/MWhe)
SHA-256:     09f43bd49b047ec89a5723c42ec586e2323750e429e130b7e2e658f37c8baf98

Only the year 2024 (local time, Europe/Berlin) is used in the study. run_all.py (src/data.py) selects it,
checks it and writes data/processed/de_lu_dayahead_2024_hourly.csv. To check that the file is
unchanged, run: sha256sum ember_hourly_Germany.csv
