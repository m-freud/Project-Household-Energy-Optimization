from pathlib import Path
import pandas as pd

compact_trips_path = Path(__file__).parent / 'gpstrips_compact.csv'

trips_df = pd.read_csv(compact_trips_path)

# trip days are indexed by veh_id and date.
# a trip day must contain at least 2 trips, the first starting at home after 6am and the last ending at home before 10pm.

# filter experiment == True
trips_df = trips_df[trips_df['experiment']]

# filter start_time, end_time
trips_df = trips_df[(trips_df["start_time"] >= "06:00:00") & (trips_df["end_time"] <= "22:00:00")]

# enforce dist_km > 0.5 and round
trips_df = trips_df[trips_df['dist_km'] > 0.5]
trips_df['dist_km'] = trips_df['dist_km'].round(2)

# filter trip days with at least 2 trips
day = ["veh_id", "date"]
grouped = trips_df.groupby(day)

valid_day = (
    grouped["trip_no"].transform("size").ge(2)
    & grouped["from_home"].transform("first")
    & grouped["to_home"].transform("last")
#    & ~grouped["tour_h_h"].transform("all")
)

trips_df = trips_df[valid_day]

print(trips_df.head(12))

# save to new csv
trips_df.to_csv(Path(__file__).parent / 'gpstrips_filtered.csv', index=False)