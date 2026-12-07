import pandas as pd

from src.simulation.controllers.mpc.predictors.ml.shared_helpers._misc import (
    encode_calendar_date,
)


def _add_calendar_features(feature_df: pd.DataFrame, profile_date: str) -> pd.DataFrame:
    calendar_features = encode_calendar_date(profile_date)
    calendar_frame = pd.DataFrame(
        {name: value for name, value in calendar_features.items()},
        index=feature_df.index,
    )
    return pd.concat([feature_df, calendar_frame], axis=1)
