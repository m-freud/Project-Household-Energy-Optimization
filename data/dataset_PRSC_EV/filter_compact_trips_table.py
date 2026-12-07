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
trips_df = trips_df[trips_df['dist_km'] > 0.1]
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

# ~~~ work days
# valid_day = valid_day & grouped["to_work"].transform("any") & grouped["from_work"].transform("any")

trips_df = trips_df[valid_day]


def print_histogram():
    # print histogram: how many veh_ids with 0-100, 101-200, 201-300, 301-400, 401-500, 501-600, 601-700, 701-800, 801-900, 901-1000 trips
    # count trips by counting tripno=1 rows
    # Count trips per vehicle, then count vehicles in each trip-count range.
    # Count distinct trip-days per vehicle, then bin vehicles by day count.
    day_counts = trips_df.groupby("veh_id")["date"].nunique()

    bins = [0, 50, 100, 150, 160, 170, 180, 190, 200, 250]
    # todo synchronize with bins
    labels = [
        "1-50", "51-100", "101-150",
        "151-160", "161-170", "171-180",
        "181-190", "191-200", "201-250",
    ]

    histogram = pd.cut(
        day_counts, bins=bins, labels=labels, include_lowest=True
    ).value_counts(sort=False)

    print(histogram)
    print("1001+:", (day_counts > 1000).sum())

    # print(trips_df.head(12))

def print_distribution():
    vehicle_days = trips_df[["veh_id", "date", "work_day"]].drop_duplicates(
        ["veh_id", "date"]
    )
    inconsistent_days = (
        trips_df.groupby(["veh_id", "date"])["work_day"].nunique().gt(1)
    )
    if inconsistent_days.any():
        raise ValueError("work_day values are inconsistent within a vehicle-day")

    distribution = (
        vehicle_days.groupby("veh_id")["work_day"]
        .agg(
            work_days="sum",
            non_work_days=lambda values: (~values).sum(),
        )
        .reset_index()
    )
    # sort by work_days descending, then non_work_days descending
    distribution = distribution.sort_values(["work_days", "non_work_days"], ascending=[False, False])

    distribution["total_days"] = distribution["work_days"] + distribution["non_work_days"]

    output_path = Path(__file__).parent / "gpstrips_workday_counts_by_vehicle.csv"
    distribution.to_csv(output_path, index=False)
    print(f"Saved vehicle-day work/non-work counts to {output_path}")

# save to new csv
trips_df.to_csv(Path(__file__).parent / 'gpstrips_filtered.csv', index=False)

if __name__ == "__main__":
    # print_histogram()
    print_distribution()