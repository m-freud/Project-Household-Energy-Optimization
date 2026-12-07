
from pathlib import Path
import pandas as pd

gpstrips_path = Path(__file__).parent / 'psrc_06_full_survey' / 'v_gpstrips.csv'

trips_df = pd.read_csv(gpstrips_path)

trips_df.drop(columns=['bktp_mt_tolled', 'bktp_mt_zero_tolled', 'bktp_mt_non_tolled', 'obu_serial_number', 'toll_amount', 'start_latitude', 'start_longitude', 'stop_longitude', 'start_x_coord', 'start_y_coord', 'stop_x_coord', 'stop_y_coord', 'start_grid_cell', 'stop_grid_cell', 'stop_latitude', 'geom'], inplace=True)

# ~~~ TRANSFORMATIONS ~~~

# join sampno and vehno to veh_id
trips_df['veh_id'] = trips_df['sampno'].astype(str) + '_' + trips_df['vehno'].astype(str)
trips_df.drop(columns=['sampno', 'vehno'], inplace=True)

# create date and start_time, end_time columns from bktp by splitting  bktp_start_date and bktp_end_date on space
trips_df['date'] = pd.to_datetime(trips_df['bktp_start_date']).dt.date
trips_df['start_time'] = pd.to_datetime(trips_df['bktp_start_date']).dt.time
trips_df['end_time'] = pd.to_datetime(trips_df['bktp_end_date']).dt.time
trips_df['duration'] = (pd.to_datetime(trips_df['bktp_end_date']) - pd.to_datetime(trips_df['bktp_start_date'])).dt.total_seconds() / 60  # duration in minutes
trips_df['duration'] = trips_df['duration'].round(0).astype(int)

# keep bktp_mt_total but convert miles to km and rename dist_km
trips_df['dist_km'] = trips_df['bktp_mt_total'] * 1.60934
trips_df.drop(columns=['bktp_mt_total'], inplace=True)

# keep day_of_week but convert to int and add Mon/Tue etc column day_of_week_str
# first, enforce that day_of_week is in 1-7 range and not null
trips_df = trips_df[trips_df['day_of_week'].between(1, 7)]
trips_df['day_of_week'] = trips_df['day_of_week'].astype(int)
day_of_week_map = {1: 'Sun', 2: 'Mon', 3: 'Tue', 4: 'Wed', 5: 'Thu', 6: 'Fri', 7: 'Sat'}
trips_df['day_of_week_str'] = trips_df['day_of_week'].map(day_of_week_map)

# enforce good_trip == 't' and drop the column
trips_df = trips_df[trips_df['good_trip'] == 't']
trips_df.drop(columns=['good_trip'], inplace=True)

# enforce fake_ends and fake_distance are both 'f' and drop the columns
trips_df = trips_df[trips_df['fake_ends'] == 'f']
trips_df = trips_df[trips_df['fake_distance'] == 'f']
trips_df.drop(columns=['fake_ends', 'fake_distance'], inplace=True)

# keep: to_home,from_home,from_work,to_work,tour_h_h,tour_h_w,tour_w_h,tour_w_w but change all t/f to bool
trips_df[['to_home', 'from_home', 'from_work', 'to_work', 'tour_h_h', 'tour_h_w', 'tour_w_h', 'tour_w_w', 'experiment']] = trips_df[['to_home', 'from_home', 'from_work', 'to_work', 'tour_h_h', 'tour_h_w', 'tour_w_h', 'tour_w_w', 'experiment']] == 't'

# add work_day column: True if to_work, from_work, tour_h_w, tour_w_h, tour_w_w are True, for any trip of the day
work_columns = ['to_work', 'from_work', 'tour_h_w', 'tour_w_h', 'tour_w_w']
work_trip = trips_df[work_columns].any(axis=1)
trips_df['work_day'] = work_trip.groupby(
    [trips_df['veh_id'], trips_df['date']]
).transform('any')
# sort
trips_df.sort_values(by=['veh_id', 'date', 'start_time'], inplace=True)

# add trip_no for consecutive trips of same veh_id and date, starting at 1
trips_df['trip_no'] = trips_df.groupby(['veh_id', 'date']).cumcount() + 1

# explicitly keep columns above
trips_df = trips_df[[
    'veh_id', 'date', 'trip_no',
    'start_time', 'end_time',
    'duration', 'dist_km',
    'day_of_week', 'day_of_week_str',
    'to_home', 'from_home', 'from_work', 'to_work',
    'tour_h_h', 'tour_h_w', 'tour_w_h', 'tour_w_w',
    'work_day',
    'experiment'
]]

# save to csv
trips_df.to_csv(Path(__file__).parent / 'gpstrips_compact.csv', index=False)
