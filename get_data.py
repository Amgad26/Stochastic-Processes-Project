import requests, pandas as pd

params = {
    "latitude": 52.52, "longitude": 13.41,
    "start_date": "2016-01-01", "end_date": "2025-12-31",
    "daily": "precipitation_sum,sunshine_duration,daylight_duration,"
             "cloud_cover_mean,temperature_2m_mean",
    "timezone": "Europe/Berlin",
    "models": "era5",
}
r = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params)
r.raise_for_status()
df = pd.DataFrame(r.json()["daily"])
df["time"] = pd.to_datetime(df["time"])
df.to_csv("berlin_daily_2016_2025.csv", index=False)
print(df.shape, df.isna().sum())