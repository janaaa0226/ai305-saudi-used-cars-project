# preprocess.py
# The same preparation steps we used in Task 2 and Task 3, so a new car sent to the API
# is cleaned exactly like the training cars before it reaches the model.

import numpy as np
import pandas as pd

# big SUVs / pickups that can't have a tiny engine (same list as Task 1, 2 and 3)
BIG_MODELS = ["Tahoe", "Suburban", "Yukon", "Land Cruiser", "Patrol", "Expedition", "Sierra", "Silverado"]


def fix_wrong_values(data):
    """Set impossible values to missing (fixed rules from Task 1)."""
    data = data.copy()
    data.loc[data["Mileage"] > 1000000, "Mileage"] = np.nan                               # impossible mileage
    data.loc[(data["Mileage"] < 1000) & (data["Year"] < 2020), "Mileage"] = np.nan        # old car with < 1000 km
    data.loc[data["Engine_Size"] > 8, "Engine_Size"] = np.nan                             # engines above 8 L
    data.loc[data["Type"].isin(BIG_MODELS) & (data["Engine_Size"] < 2.5), "Engine_Size"] = np.nan  # big SUV, tiny engine
    return data


def fill_numbers(data, saved):
    """Fill missing Engine_Size and Mileage with the medians learned from the train set."""
    data = data.copy()
    data["Engine_Size"] = data["Engine_Size"].fillna(data["Type"].map(saved["engine_by_type"]))
    data["Engine_Size"] = data["Engine_Size"].fillna(data["Make"].map(saved["engine_by_make"]))
    data["Engine_Size"] = data["Engine_Size"].fillna(saved["engine_overall"])
    data["Mileage"] = data["Mileage"].fillna(data["Year"].map(saved["mileage_by_year"]))
    data["Mileage"] = data["Mileage"].fillna(saved["mileage_overall"])
    return data


def group_type(data, saved):
    """Rare models: the model itself if known, else '<brand> Other', else 'Other' (same rule as group_rare)."""
    data = data.copy()
    known = saved["known_types"]

    def model_group(row):
        if row["Type"] in known and row["Type"] != "Other":
            return row["Type"]
        if row["Make"] + " Other" in known:
            return row["Make"] + " Other"
        return "Other"

    data["Type"] = data.apply(model_group, axis=1)
    return data


def group_color_region(data, saved):
    """Colors and regions that were not seen in train become 'Other' (only saved for the Task 3 models)."""
    data = data.copy()
    if "known_colors" in saved:
        data["Color"] = data["Color"].where(data["Color"].isin(saved["known_colors"]), "Other")
    if "known_regions" in saved:
        data["Region"] = data["Region"].where(data["Region"].isin(saved["known_regions"]), "Other")
    return data


def prepare(cars, saved):
    """Run all the steps in the same order as in training and return the model inputs."""
    cars = fix_wrong_values(cars)
    cars = fill_numbers(cars, saved)
    cars = group_type(cars, saved)
    cars = group_color_region(cars, saved)
    return cars[saved["features"]]
