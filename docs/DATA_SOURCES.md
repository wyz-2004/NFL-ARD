# Data Sources

## CDC RESP-NET

- Endpoint: `https://data.cdc.gov/resource/kvib-3txy.json`
- Raw cache: `data/raw/cdc_respnet_overall_observed.csv`
- Filters:
  - `age_group='Overall'`
  - `sex='Overall'`
  - `race_ethnicity='Overall'`
  - `site='Overall'`
  - `rate_type='Observed'`
  - `surveillance_network in('Combined','RSV-NET','FluSurv-NET','COVID-NET')`

## Google Trends

- Accessed through `pytrends`
- Raw cache: `data/raw/google_trends_us_monthly.csv`
- Region: United States
- Keywords: `fever`, `flu`, `COVID-19`
- Time frame: `2018-10-01 2025-11-30`

Google Trends values may be rescaled when queried at different times. The raw
cache is included so local runs can be repeated without depending on a fresh
Google Trends request.
