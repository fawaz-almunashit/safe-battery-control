# Data

`homes.npz` holds one year of hourly values for 17 real homes, and three series of electricity prices. [`scripts/download_data.py`](../scripts/download_data.py) builds it from fixed versions of public files in the [CityLearn repository](https://github.com/intelligent-environments-lab/CityLearn).

| Array | Shape | Meaning | Source in CityLearn |
|---|---|---|---|
| `ids` | 17 | home numbers | |
| `load` | 17 × 8,760 | electricity use, kWh per hour | `citylearn_challenge_2022_phase_all/Building_*.csv` |
| `solar` | 17 × 8,760 | output of the solar panels, kWh per hour | the same files, times the panel size in `schema.json` |
| `hour` | 8,760 | hour of the day, 0 to 23 | |
| `price_time_of_use` | 8,760 | time-of-use tariff, USD per kWh | `citylearn_challenge_2022_phase_all/pricing.csv` |
| `price_market_2023`, `price_market_2024` | 8,760 | Iberian day-ahead market (OMIE), EUR per kWh | `pt_rec_4/shared/pricing_omie.parquet` |

The homes are in Fontana, California, and the year runs from August 2016 to July 2017. The market years are rearranged to run from August to July too.

CityLearn is published under the MIT license, which is included here as [`LICENSE-CityLearn`](LICENSE-CityLearn). If you use the homes in research, please cite:

> K. Nweye et al., "The CityLearn Challenge 2022: Overview, Results, and Lessons Learned," *Proceedings of Machine Learning Research*, 220, 85–103, 2023.
