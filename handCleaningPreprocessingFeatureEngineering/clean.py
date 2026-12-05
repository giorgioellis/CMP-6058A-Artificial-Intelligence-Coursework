#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a Hand Landmark data cleaner for Task 2 Q6

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   1/12/2026

@contributions:
- 100434892: Created the full functionality of the clean.py script, including implementing functions to clean the dataset by identifying and removing noise, outliers, duplicates, and invalid class labels.
- 100477992: Simply modified the clean function to work on a single landmarked photo

"""

alphabet = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

def clean(combinedDF, landmarkDirs, featureColumns):
    """
    Cleans dataset, indicating the problems and removing rows if viable.
    Deals with identifying and removing noise, outliers, and duplicates.
    Returns None if not viable to clean dataset (e.g. unbalanced or missing classes), and cleaned dataframe if viable.
    """

    cleanedDF = combinedDF.copy()

    """
    Image name check (duplicates)
    """
    # Check for duplicate image names in the combined dataframe
    print(f"Checking for duplicate image names...")
    duplicateImages = cleanedDF.loc[cleanedDF["imageName"].duplicated(), "imageName"].unique().tolist()

    if len(duplicateImages) > 0:
        print(f"Duplicate image names found: {duplicateImages} (FAIL)")
        cleanedDF = cleanedDF.drop_duplicates(subset="imageName", keep="first") # Remove duplicates, keeping the first occurrence
        cleanedDF = cleanedDF.reset_index(drop=True)
        print(f"Removed {len(duplicateImages)} duplicate image names from the dataset.\n")
    else:
        print("No duplicate image names found (PASS)\n")


    """
    Feature value checks (null, all-zero (noise), invalid values (outliers))
    """
    # Check and remove columns with null feature values
    print(f"Checking for null feature values...")
    nullImages = []
    for _, row in cleanedDF.iterrows():
        if row[featureColumns].isnull().any(): # Check if any feature value is null
            nullImages.append(row["imageName"])
    if len(nullImages) > 0:
        print(f"Images with null feature values: {nullImages} (FAIL)")
        cleanedDF = cleanedDF.dropna(subset=featureColumns) # Remove rows with null feature values
        cleanedDF = cleanedDF.reset_index(drop=True)
        print(f"Removed {len(nullImages)} rows with null feature values from the dataset.\n")
    else:
        print("No images with null feature values found (PASS)\n")

    # Check for all-feature zero rows (indicating noise)
    print(f"Checking for all-zero feature rows...")
    zeroImages = []
    zeroImagesIndexes = []
    for index, row in cleanedDF.iterrows():
        if (row[featureColumns] == 0.0).all(): # Check if all feature values are zero
            zeroImages.append(row["imageName"])
            zeroImagesIndexes.append(index)
    if len(zeroImages) > 0:
        print(f"Images with all-zero features: {zeroImages} (FAIL)")
        cleanedDF = cleanedDF.drop(index=zeroImagesIndexes)
        cleanedDF = cleanedDF.reset_index(drop=True)
        print(f"Removed {len(zeroImages)} rows with all-zero features from the dataset.\n")
    else:
        print("No images with all-zero features found (PASS)\n")

    # Check for invalid feature values (x and y not in range [0, 1], indicating outlier) - x and y should be normalised already by MediaPipe
    print(f"Checking for invalid x and y feature values (not in range [0, 1])...")
    invalidImages = []
    xColumns = [f"x{i}" for i in range(21)]
    yColumns = [f"y{i}" for i in range(21)]
    xyColumns = xColumns + yColumns
    for index, row in cleanedDF.iterrows():
        if not ((row[xyColumns] >= 0.0) & (row[xyColumns] <= 1.0)).all(): # Check if all x and y feature values are in range [0, 1]
            invalidImages.append(row["imageName"])
    if len(invalidImages) > 0:
        print(f"Images with invalid feature values: {invalidImages} (FAIL)")
        cleanedDF = cleanedDF.loc[(cleanedDF[xyColumns] >= 0.0).all(axis=1) & (cleanedDF[xyColumns] <= 1.0).all(axis=1)] # Remove rows with invalid feature values
        cleanedDF = cleanedDF.reset_index(drop=True)
        print(f"Removed {len(invalidImages)} rows with invalid feature values from the dataset.\n")
    else:
        print("No images with invalid feature values found (PASS)\n")


    """
    Check for missing and invalid class labels.
    """
    # Check for missing class labels
    print(f"Checking for missing class labels...")
    missingLabels = cleanedDF.loc[cleanedDF['classLabel'].isnull()]

    if len(missingLabels) > 0:
        print(f"Images with missing class labels: {missingLabels['imageName'].tolist()} (FAIL)")
        cleanedDF = cleanedDF.dropna(subset=['classLabel']) # Remove rows with missing class labels
        cleanedDF = cleanedDF.reset_index(drop=True)
        print(f"Removed {len(missingLabels)} images with missing class labels from the dataset.\n")
    else:
        print("No images with missing class labels found (PASS)\n")

    # Check for invalid class labels (not A-Z)
    print(f"Checking for invalid class labels...")
    invalidLabels = cleanedDF.loc[~cleanedDF['classLabel'].isin(alphabet)]

    if len(invalidLabels) > 0:
        print(f"Images with invalid class labels: {invalidLabels['imageName'].tolist()} (FAIL)")
        cleanedDF = cleanedDF.loc[cleanedDF['classLabel'].isin(alphabet)] # Remove invalid class labels
        cleanedDF = cleanedDF.reset_index(drop=True)
        print(f"Removed {len(invalidLabels)} images with invalid class labels from the dataset.\n")
    else:
        print("No images with invalid class labels found (PASS)\n")

    """
    Class balance and class count check (immediate fail if unbalanced and not 26 classes)
    """
    # Check if number of images per class matches the expected, as well as there being 1 class per letter (26)
    print(f"Checking dataset balance...")
    expectedClassCounts = 10 * len(landmarkDirs) # 10 images expected per class per directory
    actualClassCounts = cleanedDF['classLabel'].value_counts()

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

    return cleanedDF

def cleanOne(df, landmarkDir, featureColumns):
    """
    Modification of 'clean' function for a single photo's dataframe.
    """

    cleanedDF = df.copy()
    """
    Image name check (duplicates)
    """
    # Check for duplicate image names in the combined dataframe
    print(f"Checking for duplicate image names...")
    duplicateImages = cleanedDF.loc[cleanedDF["imageName"].duplicated(), "imageName"].unique().tolist()

    if len(duplicateImages) > 0:
        print(f"Duplicate image names found: {duplicateImages} (FAIL)")
        cleanedDF = cleanedDF.drop_duplicates(subset="imageName", keep="first") # Remove duplicates, keeping the first occurrence
        cleanedDF = cleanedDF.reset_index(drop=True)
        print(f"Removed {len(duplicateImages)} duplicate image names from the dataset.\n")
    else:
        print("No duplicate image names found (PASS)\n")

    """
    Feature value checks (null, all-zero (noise), invalid values (outliers))
    """
    # Check and remove columns with null feature values
    print(f"Checking for null feature values...")
    nullImages = []
    for _, row in cleanedDF.iterrows():
        if row[featureColumns].isnull().any(): # Check if any feature value is null
            nullImages.append(row["imageName"])
    if len(nullImages) > 0:
        print(f"Images with null feature values: {nullImages} (FAIL)")
        cleanedDF = cleanedDF.dropna(subset=featureColumns) # Remove rows with null feature values
        cleanedDF = cleanedDF.reset_index(drop=True)
        print(f"Removed {len(nullImages)} rows with null feature values from the dataset.\n")
    else:
        print("No images with null feature values found (PASS)\n")

    # Check for all-feature zero rows (indicating noise)
    print(f"Checking for all-zero feature rows...")
    zeroImages = []
    zeroImagesIndexes = []
    for index, row in cleanedDF.iterrows():
        if (row[featureColumns] == 0.0).all(): # Check if all feature values are zero
            zeroImages.append(row["imageName"])
            zeroImagesIndexes.append(index)
    if len(zeroImages) > 0:
        print(f"Images with all-zero features: {zeroImages} (FAIL)")
        cleanedDF = cleanedDF.drop(index=zeroImagesIndexes)
        cleanedDF = cleanedDF.reset_index(drop=True)
        print(f"Removed {len(zeroImages)} rows with all-zero features from the dataset.\n")
    else:
        print("No images with all-zero features found (PASS)\n")

    # Check for invalid feature values (x and y not in range [0, 1], indicating outlier) - x and y should be normalised already by MediaPipe
    print(f"Checking for invalid x and y feature values (not in range [0, 1])...")
    invalidImages = []
    xColumns = [f"x{i}" for i in range(21)]
    yColumns = [f"y{i}" for i in range(21)]
    xyColumns = xColumns + yColumns
    for index, row in cleanedDF.iterrows():
        if not ((row[xyColumns] >= 0.0) & (row[xyColumns] <= 1.0)).all(): # Check if all x and y feature values are in range [0, 1]
            invalidImages.append(row["imageName"])
    if len(invalidImages) > 0:
        print(f"Images with invalid feature values: {invalidImages} (FAIL)")
        cleanedDF = cleanedDF.loc[(cleanedDF[xyColumns] >= 0.0).all(axis=1) & (cleanedDF[xyColumns] <= 1.0).all(axis=1)] # Remove rows with invalid feature values
        cleanedDF = cleanedDF.reset_index(drop=True)
        print(f"Removed {len(invalidImages)} rows with invalid feature values from the dataset.\n")
    else:
        print("No images with invalid feature values found (PASS)\n")

    return cleanedDF