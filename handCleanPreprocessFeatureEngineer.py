#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a Hand Landmark data cleaner, preprocessor, and feature engineering process for Task 2 Q6

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   09/11/2026

"""

import pandas as pd


LANDMARK_DIR_1 = "Hands/Connor_Hand_Images/Landmark_Data/handLandmarks_connor.csv"
LANDMARK_DIR_2 = "Hands/Giorgio_Hand_Images/Landmark_Data/handLandmarks_giorgio.csv"
LANDMARK_DIR_3 = "Hands/Jade_Hand_Images/Landmark_Data/handLandmarks_jade.csv"

alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

def clean(combinedDF):
    """
    Cleans dataset, indicating the problems and removing rows if viable.
    Returns None if not viable to clean dataset (e.g. unbalanced or missing classes), and cleaned dataframe is viable.
    """

    """
    Class balance and class count check (immediate fail if unbalanced and not 26 classes)
    """
    # Check if number of images per class matches the expected, as well as there being 1 class per letter (26)
    print(f"Checking dataset balance and if 1 class per letter exists (26 expected)...")
    expectedClassCounts = 10 * len(landmarkDirs) # 10 images expected per class per directory
    actualClassCounts = combinedDF['classLabel'].value_counts()

    if len(actualClassCounts) == 26 and (actualClassCounts == expectedClassCounts).all(): # Dataset balance check: all classes should have the same number of images
        print("Dataset balanced (PASS)\n")
    else:
        print("Dataset unbalanced (FAIL)")

        for letter in alphabet:
            if letter not in actualClassCounts:
                print(f"Missing class: {letter}")
            elif actualClassCounts[letter] != expectedClassCounts:
                print(f"Class {letter} has {actualClassCounts[letter]} images, expected {expectedClassCounts}")
        return None # Return None to indicate failure due to unbalanced dataset or missing classes

    """
    Image name check
    """
    # Check for duplicate image names in the combined dataframe
    print(f"Checking for duplicate image names...")
    duplicateImages = combinedDF.loc[combinedDF["imageName"].duplicated(), "imageName"].unique().tolist()

    if len(duplicateImages) > 0:
        print(f"Duplicate image names found: {duplicateImages} (FAIL)")
        combinedDF = combinedDF.drop_duplicates(subset="imageName", keep="first") # Remove duplicates, keeping the first occurrence
        combinedDF = combinedDF.reset_index(drop=True)
        print(f"Removed {len(duplicateImages)} duplicate image names from the dataset.\n")
    else:
        print("No duplicate image names found (PASS)\n")


    """
    Feature value checks
    """
    # Check and remove columns with null feature values
    print(f"Checking for null feature values...")
    nullImages = []
    for _, row in combinedDF.iterrows():
        if row[featureColumns].isnull().any(): # Check if any feature value is null
            nullImages.append(row["imageName"])
    if len(nullImages) > 0:
        print(f"Images with null feature values: {nullImages} (FAIL)")
        combinedDF = combinedDF.dropna(subset=featureColumns) # Remove rows with null feature values
        combinedDF = combinedDF.reset_index(drop=True)
        print(f"Removed {len(nullImages)} rows with null feature values from the dataset.\n")
    else:
        print("No images with null feature values found (PASS)\n")

    # Check for all-feature zero rows
    print(f"Checking for all-zero feature rows...")
    zeroImages = []
    zeroImagesIndexes = []
    for index, row in combinedDF.iterrows():
        if (row[featureColumns] == 0.0).all(): # Check if all feature values are zero
            zeroImages.append(row["imageName"])
            zeroImagesIndexes.append(index)
    if len(zeroImages) > 0:
        print(f"Images with all-zero features: {zeroImages} (FAIL)")
        combinedDF = combinedDF.drop(index=zeroImagesIndexes)
        combinedDF = combinedDF.reset_index(drop=True)
        print(f"Removed {len(zeroImages)} rows with all-zero features from the dataset.\n")
    else:
        print("No images with all-zero features found (PASS)\n")


    """
    Check for missing and invalid class labels.
    """
    # Check for missing class labels
    print(f"Checking for missing class labels...")
    missingLabels = combinedDF.loc[combinedDF['classLabel'].isnull()]

    if len(missingLabels) > 0:
        print(f"Images with missing class labels: {missingLabels['imageName'].tolist()} (FAIL)")
        combinedDF = combinedDF.dropna(subset=['classLabel']) # Remove rows with missing class labels
        combinedDF = combinedDF.reset_index(drop=True)
        print(f"Removed {len(missingLabels)} images with missing class labels from the dataset.\n")
    else:
        print("No images with missing class labels found (PASS)\n")

    # Check for invalid class labels (not A-Z)
    print(f"Checking for invalid class labels...")
    invalidLabels = combinedDF.loc[~combinedDF['classLabel'].isin(alphabet)]

    if len(invalidLabels) > 0:
        print(f"Images with invalid class labels: {invalidLabels['imageName'].tolist()} (FAIL)")
        combinedDF = combinedDF.loc[combinedDF['classLabel'].isin(alphabet)] # Remove invalid class labels
        combinedDF = combinedDF.reset_index(drop=True)
        print(f"Removed {len(invalidLabels)} images with invalid class labels from the dataset.\n")
    else:
        print("No images with invalid class labels found (PASS)\n")

    return combinedDF

if __name__ == "__main__":
    landmarkDirs = [LANDMARK_DIR_1, LANDMARK_DIR_2, LANDMARK_DIR_3]
    featureColumns = [f"x{i}" for i in range(21)] + [f"y{i}" for i in range(21)] + [f"z{i}" for i in range(21)]
    dataframes =[]

    for landmarkDir in landmarkDirs:
        df = pd.read_csv(landmarkDir)
        dataframes.append(df)

    # Combine all dataframes into a single dataframe
    combinedDF = pd.concat(dataframes, ignore_index=True)

    # Sort by class label
    combinedDF = combinedDF.sort_values(by="classLabel", ascending=True)
    combinedDF = combinedDF.reset_index(drop=True)

    # Clean the combined dataframe
    cleanedDF = clean(combinedDF)
