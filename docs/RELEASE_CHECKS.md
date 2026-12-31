# Release checks (Phase 8, Part A)

Checked 2026-12-10. This is a reading of public pages, not legal advice.

## 1. Data permissions

**IMD: permission needed before releasing the models.**
- The [IMD Pune site disclaimer](https://imdpune.gov.in/disclaimer.html), for the site our rainfall comes from, says its data "should not be reproduced anywhere without prior permission".
- IMD's [Data Service Portal](https://dsp.imdpune.gov.in/home_freedataaccess.php) and the [Earth Engine listing](https://developers.google.com/earth-engine/datasets/catalog/IMD_RAINFALL) restrict commercial reproduction only. The two rules differ, so assume the stricter one.
- No page found says whether trained models count as reproduction. Model weights hold no rainfall records, but that does not settle it.
- The [download page](https://imdpune.gov.in/cmpg/Griddata/Rainfall_25_Bin.html) asks papers and presentations to cite Pai et al. (2014), so use in papers is expected. Maps of IMD values, including the demo screenshot, figures and notebook, are still not explicitly allowed for a public repository.
- Precedent, not permission: an IITM-led team released IMD-derived daily rainfall under CC BY 4.0 ([Zenodo 21819376](https://zenodo.org/records/21819376)).
- Contact listed by the Data Service Portal for gridded data: `cmagpune@gmail.com`.

**ERA5: may be shared with credit.** It is [CC BY 4.0](https://apps.ecmwf.int/datasets/licences/copernicus/). Credit ERA5 and Copernicus, say the data was modified, and state that neither the European Commission nor ECMWF is responsible for its use.

## 2. What going public would expose (rechecked 2026-12-11)
- **No passwords, keys or tokens** in any file or past commit (pattern search of the full history).
- **No data or model files** were ever committed. The largest file is the README's demo recording (5 MB).
- **Author details:** the author is happy for their name and commit address to be visible.
- **IMD rainfall appears as pictures** in the README, report, figures and one notebook. Remove or keep these according to IMD's reply.
- **Licences** (D027): MIT for code, CC BY-NC 4.0 for the models.

## 3. PrecipCorrDiff: no head-to-head comparison
Its outputs are public (792 MB, CC BY 4.0, 2014–2018), but it **starts from IMD's observed rain for the same day**. Vrishti sees only ERA5 and has to estimate that rain. Averaging their maps back to our grid would largely return the observations, so a score comparison would not be fair. Discuss the difference in the report.

Also read: [rs-10772032](https://www.researchsquare.com/article/rs-10772032/v1) downscales a 1° version of its own rainfall data (MSWX) to 0.1° over India, without ERA5 atmosphere inputs. It reports under-dispersed ensembles too, and says its weights and MIT-licensed code are public.

## 4. ERA5 after January 2023: available without sign-up
Google's public [ARCO-ERA5](https://github.com/google-research/arco-era5) store (`gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`) opens anonymously. On 2026-12-10 it ran to 2026-12-04, with final data to 2026-08-31.

- **7 of 8 inputs match** our stored data to rounding error after area-weighted averaging to 1.5°.
- **Moisture transport is approximate.** Our source integrates 300–1000 hPa in hPa units; ARCO offers the full column in SI units. Scaling by per-cell factors fitted on six 1985–2010 times gives correlation 0.993 and error 11% of the standard deviation. An exact match needs about 1.4 GB per day of pressure-level data.
- **Effect on rainfall maps is small:** on four validation days, members changed by 0.2–1.4 mm/day RMS, against 8–22 mm/day between random seeds. The all-India mean changed by 0.02 mm/day or less on three days and 0.25 on the fourth.
- **Cost:** about 120 MB and 19 s per day.

**This makes a new test possible.** IMD offers 2023, 2024 and 2025, and ERA5 is final for those monsoons: 366 unseen days. D018 called this impossible because it considered only the WeatherBench 2 store. No 2023–2025 result has been computed.
