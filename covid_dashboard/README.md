# COVID-19 spread & demographics explorer (Streamlit)

Interactive dashboard: choropleth maps, age / sex / location breakdowns, time-series trends,
summary statistics, CSV upload, and a cleaning pipeline. **No external API calls** – everything
reads local CSVs from `data/`.

```
app.py                       UI (sidebar, tabs)
data_loader.py               CSV loading, alias mapping, cleaning, JHU "wide" support
data_processing.py           filters, aggregation, per-100k, smoothing, KPIs
visualizations.py            Plotly figure builders
generate_sample_data.py      builds the SYNTHETIC demographic demo file
prepare_jhu_data.py          offline converter: raw JHU files -> data/jhu_global_weekly.csv
data/jhu_global_weekly.csv                  real JHU CSSE data, weekly, 197 countries
data/sample_demographics_synthetic.csv      synthetic, with age / sex / continent
```

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
Push this folder to a GitHub repo → *New app* → main file `app.py`. No secrets or settings needed.

## The two bundled datasets
| | JHU CSSE (real) | Synthetic demo |
|---|---|---|
| Cases / deaths over time, by country | ✅ | ✅ |
| Population → per-100k rates | ✅ | ✅ |
| Age and sex breakdown | ❌ not in the source | ✅ **invented numbers** |
| Continent filter | ❌ | ✅ |

Global public time series (JHU, WHO) don't include age/sex, and national line lists each have their own
schema, so the demographic views are demonstrated on synthetic data that is clearly labelled in the app.
To see real demographics, upload your own file (below).

**JHU data**: Johns Hopkins University CSSE COVID-19 Data Repository, CC BY 4.0
(<https://github.com/CSSEGISandData/COVID-19>). Please cite: Dong E, Du H, Gardner L. *An interactive
web-based dashboard to track COVID-19 in real time.* Lancet Inf Dis 20(5):533-534.
JHU stopped updating on 9 Mar 2023. Weekly values are aggregated to weeks ending Sunday (last week partial).
Per-100k uses each country's own population from JHU's lookup table; overseas territories that JHU
folds into a country's case counts (e.g. France, UK) are not in its population, a small (<5%) bias.

## Uploading your own data
Required: a date column, a region/country column, and `new_cases` and/or `new_deaths`.
Optional: `iso3`, `continent`, `age_group`, `sex`, `population` (population of that region/age/sex row).
The sidebar has a template download. Recognised aliases include WHO (`Date_reported`, `Country`, `New_cases`),
Our World in Data (`location`, `iso_code`) and JHU wide time-series files (cumulative counts, auto-converted).

Cleaning applied (and logged in the *Data & summary* tab): header normalisation, trimming, country-name fixes,
date parsing (month-first, then day-first), blank/non-numeric counts → 0, negative corrections → 0,
aggregate rows (World, continents, income groups) dropped, duplicate rows merged, "All" rows dropped when a
detailed split exists, ISO-3 / continent / population made consistent per region.
Don't mix total rows and detailed rows for the same region unless the totals are labelled `All`/`Total`.

## Refreshing the JHU file (offline step)
Download the three raw files yourself (`time_series_covid19_confirmed_global.csv`,
`time_series_covid19_deaths_global.csv`, `UID_ISO_FIPS_LookUp_Table.csv`) and run
`python prepare_jhu_data.py --confirmed … --deaths … --lookup …`.

## Notes and limitations
* Map outlines: world maps use plotly's built-in geometry matched on ISO-3 codes. plotly.js normally loads its
  small static topology files from Plotly's CDN in the *browser*; no data leaves the app. For a fully
  air-gapped setup, upload your own GeoJSON in the Map tab (it is used instead).
* Reported counts depend on testing and reporting practice and are not strictly comparable across countries.
* Deaths ÷ cases is a crude ratio, not an infection-fatality rate.
