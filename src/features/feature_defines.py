import logging
import numpy as np
import pandas as pd
logger = logging.getLogger(__name__)
def parse_datetime(s):
    return pd.to_datetime(s, format="%Y-%m-%d %H:%M:%S UTC", utc=True)
def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0088
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))
def scale_longitude(lon_column):
    return (lon_column + 78) / 8.0
def scale_latitude(lat_column):
    return (lat_column - 37) / 8.0
def drop_unnecessary_rows(df):
    before = len(df)
    df = df.dropna()
    df = df[df["fare_amount"] > 0]
    valid = (
        df["pickup_latitude"].between(-90, 90) & df["dropoff_latitude"].between(-90, 90)
        & df["pickup_longitude"].between(-180, 180) & df["dropoff_longitude"].between(-180, 180)
        & (df["pickup_latitude"] != 0) & (df["dropoff_latitude"] != 0)
        & (df["pickup_longitude"] != 0) & (df["dropoff_longitude"] != 0))
    df = df[valid]
    logger.info("Dropped %d of %d rows during cleaning", before - len(df), before)
    return df.copy()
def drop_unnecessary_cols(df):
    return df.drop(columns=["key", "Unnamed: 0", "pickup_datetime"], errors="ignore")
def feature_build(df):
    df = drop_unnecessary_rows(df)
    dt = parse_datetime(df["pickup_datetime"])
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek
    df["month"] = dt.dt.month
    df["year"] = dt.dt.year
    df["distance_km"] = haversine_km(df["pickup_latitude"], df["pickup_longitude"], df["dropoff_latitude"], df["dropoff_longitude"])
    df["pickup_latitude"] = scale_latitude(df["pickup_latitude"])
    df["dropoff_latitude"] = scale_latitude(df["dropoff_latitude"])
    df["pickup_longitude"] = scale_longitude(df["pickup_longitude"])
    df["dropoff_longitude"] = scale_longitude(df["dropoff_longitude"])
    return drop_unnecessary_cols(df)