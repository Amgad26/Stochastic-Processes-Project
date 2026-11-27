import pandas as pd

SUNNY_CODES = {0, 1}                                         # clear sky, mainly clear
RAINY_CODES = set(range(51, 68)) | {80, 81, 82, 95, 96, 99}  # drizzle, rain, showers, thunderstorm
SNOWY_CODES = {71, 73, 75, 77, 85, 86}                       # snow fall, snow grains, snow showers

WET_THRESHOLD_MM = 1.0     # precipitation_sum >= this counts as a wet day
SUN_RATIO_THRESHOLD = 0.5  # sun_ratio >= this counts as sunny

def make_states(row: pd.Series) -> str:
    if row.weather_code in SNOWY_CODES:
        return "Snowy"
    if row.precipitation_sum >= WET_THRESHOLD_MM:
        return "Rainy"
    if row.sun_ratio >= SUN_RATIO_THRESHOLD:
        return "Sunny"
    return "Cloudy"