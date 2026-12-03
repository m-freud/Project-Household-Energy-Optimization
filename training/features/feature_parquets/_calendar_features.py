from datetime import date

import pandas as pd


def _add_calendar_features(feature_df: pd.DataFrame, profile_date: str) -> pd.DataFrame:
    calendar_date = date.fromisoformat(profile_date)
    weekday = calendar_date.weekday()
    month = calendar_date.month
    calendar_features = {
        **{
            f"weekday_{day}": int(weekday == day)
            for day in range(7)
        },
        **{
            f"month_{month_number}": int(month == month_number)
            for month_number in range(1, 13)
        },
    }
    calendar_frame = pd.DataFrame(
        {name: value for name, value in calendar_features.items()},
        index=feature_df.index,
    )
    return pd.concat([feature_df, calendar_frame], axis=1)
