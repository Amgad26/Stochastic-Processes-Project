import pandas as pd

def get_P(df: pd.DataFrame):
    """Returns the one step transition matrix from a given dataframe"""
    
    states = df["state"].value_counts().index.to_list()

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

    return P

