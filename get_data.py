import pandas as pd
import requests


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
    df.to_csv(f"Data/{name}_weather.csv", index=False)
    
# get_data("berlin" , 52.52 , 13.41)
# get_data("tokyo",  35.68, 139.69)
get_data("cairo",  30.04, 31.24)