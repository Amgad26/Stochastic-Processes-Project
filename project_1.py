import pandas as pd

from common import make_states

city = "berlin"
df = pd.read_csv(f"Data/{city}_weather.csv")
print(df.head())

df["sun_ratio"] = df["sunshine_duration"] / df["daylight_duration"]
df["state"] = df.apply(make_states , axis = 1)
df.to_csv(f"Data/{city}_clean_data.csv" , index = False)

states = df["state"].value_counts().index.to_list()
print(df["state"].value_counts(normalize=True)[states])

# moves the column up by one row, so each row gets tomorrow's state next to today's
df["next"] = df["state"].shift(-1)

# builds a table of how many times each (today, tomorrow) pair occurred.
counts = pd.crosstab(df["state"], df["next"]).reindex(index = states, columns = states, fill_value = 0)
# example result 
# today \ tomorrow	sunny	cloudy	rainy	snowy
# sunny	            800	    300	    150	    0
# cloudy	        250	    700	    400	    5

# Normalizing the table values by dividing each value by the sum of its row
P = counts.div(counts.sum(axis = 1), axis = 0) 
print(P.round(3))