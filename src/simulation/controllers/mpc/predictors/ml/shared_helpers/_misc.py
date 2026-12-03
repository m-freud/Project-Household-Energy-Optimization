import math
from datetime import date
from src.runtime_config import RuntimeConfig


def encode_time_cyclic(timestep: int) -> tuple[float, float]:
    """
    Encode a timestep as cyclic features (sine and cosine).

    Args:
        timestep (int): The current timestep to encode.

    Returns:
        tuple[float, float]: A tuple containing the sine and cosine values for the encoded timestep.
    """
    total_timesteps = RuntimeConfig.TOTAL_TIMESTEPS_DAY
    angle = 2 * math.pi * (timestep / total_timesteps)
    return math.sin(angle), math.cos(angle)


def encode_calendar_date(profile_date: str) -> dict[str, int]:
    calendar_date = date.fromisoformat(profile_date)
    return {
        **{
            f"weekday_{day}": int(calendar_date.weekday() == day)
            for day in range(7)
        },
        **{
            f"month_{month}": int(calendar_date.month == month)
            for month in range(1, 13)
        },
    }
