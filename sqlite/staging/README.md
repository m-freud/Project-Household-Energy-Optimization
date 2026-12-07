# Staging Databases Overview

This folder contains the transformed, clean, and normalized SQLite staging databases for each target domain before scenario selection and assembly.

| Database | Tables | Format / Details | Dimensions / Volume |
| :--- | :--- | :--- | :--- |
| **`CH_loads.db`** | `load` | Wide format (`timestamp_utc`, `period`, `<household_id>` columns) in kW | ~55 MB (Swiss smart meter data across time) |
| **`DE_pv_gen.db`** | `pv_gen` | Wide format (`timestamp_utc`, `period`, `residential1..6` columns) in kW | ~5 MB (German OPSD residential PV profiles) |
| **`PSRC_ev_status.db`** | `ev_status`, `ev_at_charging_station`, `ev_distances`, `ev_metadata` | Long format per vehicle-day; 96 quarter-hour periods, charging-station series only for work-days | 255,031 trips from 428 vehicles across 51,730 vehicle-days |

---

### EV selection and training

Runtime selects 20 vehicles with at least 180 valid days, assigning ten
vehicles to each channel and using each vehicle's 25 latest days. All other
vehicles form the training pool; at most 1,000 vehicle-days are sampled while
ensuring each non-runtime vehicle is represented. Feature splits are grouped
by source vehicle ID.