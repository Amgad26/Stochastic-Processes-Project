import requests
import pandas as pd
import numpy as np

# Getting the data from the API

def get_data(name , lat , long):
    params = {
    "latitude": lat, "longitude": long,
    "start_date": "2016-01-01", "end_date": "2025-12-31",
    "daily": "precipitation_sum,sunshine_duration,daylight_duration,"
            "cloud_cover_mean,temperature_2m_mean,weather_code",
    "timezone": "auto",
    "models": "era5",
    }
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params)
    r.raise_for_status()
    df = pd.DataFrame(r.json()["daily"])
    df["time"] = pd.to_datetime(df["time"])
    
    return df

    
CITIES = (("berlin" , 52.52 , 13.41),
          ("moscow",  55.7558, 37.6173),
          ("tokyo",  35.68, 139.69),
          ("cairo",  30.04, 31.24),
          ("new york", 40.7128, 74.006),
          ("amsterdam", 52.374, 4.8897),
          ("budapest", 47.4979, 19.0402),
          ("Copenhagen", 55.6759, 12.5655))
CHOICE = 1
df = get_data(*CITIES[CHOICE])

# ------------------------------------------------------------------------------------------------------------
# Discretizing the data (making the states)

SUNNY_CODES = {0, 1}                                         # clear sky, mainly clear
RAINY_CODES = set(range(51, 68)) | {80, 81, 82, 95, 96, 99}  # drizzle, rain, showers, thunderstorm
SNOWY_CODES = {71, 73, 75, 77, 85, 86}                       # snow fall, snow grains, snow showers

WET_THRESHOLD_MM = 1.0     # precipitation_sum >= this counts as a wet day
SUN_RATIO_THRESHOLD = 0.5  # sun_ratio >= this counts as sunny

def make_states(row: pd.Series):
    if row.weather_code in SNOWY_CODES:
        return "Snowy"
    if row.precipitation_sum >= WET_THRESHOLD_MM:
        return "Rainy"
    if row.sun_ratio >= SUN_RATIO_THRESHOLD:
        return "Sunny"
    return "Cloudy"


df["sun_ratio"] = df["sunshine_duration"] / df["daylight_duration"]
df["state"] = df.apply(make_states , axis = 1)

# ------------------------------------------------------------------------------------------------------------
# Discretizing the temperature column (for the hidden states)

# I chose these thresholds based on the distribution of the temperature column
LABELS = ["cold", "mild", "warm"]

# the columns that contains the data and the name of the new col that'll be created
COLUMN_NAMES = ["temperature_2m_mean", "temp_class"] 

# binning the temperatures into three classes using quantiles
df[COLUMN_NAMES[1]] = pd.qcut(df[COLUMN_NAMES[0]], q=3, labels=LABELS)

# ------------------------------------------------------------------------------------------------------------
# Separating the data into 2 separate files (one containing the temperature data and the other containing the rest)

df1 = df.drop(columns=COLUMN_NAMES)
df2 = df[["time"] + COLUMN_NAMES]

df1.to_csv(f"Data/{CITIES[CHOICE][0]}_weather_data.csv" , index = False)
df2.to_csv(f"Data/{CITIES[CHOICE][0]}_{COLUMN_NAMES[1].split('_')[0]}_data.csv" , index = False)

