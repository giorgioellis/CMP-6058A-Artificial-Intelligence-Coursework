#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a Hand Landmarker for Task 2 Q6

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   09/11/2026

"""

import pandas as pd
import os

LANDMARK_DIR_1 = "Hands/Connor_Hand_Images/Landmark_Data/handLandmarks_connor.csv"
LANDMARK_DIR_2 = "Hands/Giorgio_Hand_Images/Landmark_Data/handLandmarks_giorgio.csv"
LANDMARK_DIR_3 = "Hands/Jade_Hand_Images/Landmark_Data/handLandmarks_jade.csv"

landmarkDirs = [LANDMARK_DIR_1, LANDMARK_DIR_2, LANDMARK_DIR_3]
dataframes =[]

for landmarkDir in landmarkDirs:
    df = pd.read_csv(landmarkDir)
    dataframes.append(df)

# Combine all dataframes into a single dataframe
combinedDF = pd.concat(dataframes, ignore_index=True)

# Sort by class label
combinedDF = combinedDF.sort_values(by="classLabel", ascending=True)
combinedDF = combinedDF.reset_index(drop=True)

# Check if number of images per class matches the expected, as well as there being 1 class per letter (26)
expectedClassCounts = 10 * len(landmarkDirs) # 10 images per class per directory
actualClassCounts = combinedDF['classLabel'].value_counts()

if (actualClassCounts == expectedClassCounts).all(): # Dataset balance check: all classes should have the same number of images
    print("Dataset balanced (PASS)")
else:
    print("Dataset unbalanced (FAIL)")

if len(actualClassCounts) == 26:
    print("Dataset has 26 classes (PASS)")
else:
    print("Dataset does not have 26 classes (FAIL)")

# Check for duplicate image names in the combined dataframe
if combinedDF["imageName"].duplicated().sum() > 0:
    print("Duplicate image names found (FAIL)")
else:
    print("No duplicate image names found (PASS)")
