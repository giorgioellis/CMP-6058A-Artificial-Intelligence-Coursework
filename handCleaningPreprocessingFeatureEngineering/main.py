#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a Hand Landmark data cleaner, preprocessor and feature engineer for Task 2 Q6

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   18/11/2026

@contributions:
- 100434892: Created the full functionality of the main.py script, including implementing functions to combine landmark data, clean, preprocess, and engineer features, as well as performing analysis on the data at each stage.

"""

import pandas as pd
from .clean import clean
from .analysis import (plotClassDistribution, plotFeatureRangeOfValues, analyseFeatureStatistics)
from .preprocess import preprocess
from .featureEngineer import featureEngineer

LANDMARK_DIR_1 = "Hands/Connor_Hand_Images/Landmark_Data/handLandmarks_connor.csv"
LANDMARK_DIR_2 = "Hands/Giorgio_Hand_Images/Landmark_Data/handLandmarks_giorgio.csv"
LANDMARK_DIR_3 = "Hands/Jade_Hand_Images/Landmark_Data/handLandmarks_jade.csv"
LANDMARK_DIR_4 = "Hands/Jay_Hand_Images/Landmark_Data/handLandmarks_jay.csv"
landmarkDirs = [LANDMARK_DIR_1, LANDMARK_DIR_2, LANDMARK_DIR_3, LANDMARK_DIR_4]

originalFeatureColumns = ([f"x{i}" for i in range(21)] + 
    [f"y{i}" for i in range(21)] + 
    [f"z{i}" for i in range(21)])
engineeredFeatureColumns = ["distancethumbToIndex", 
    "distancethumbToMiddle", 
    "distancethumbToRing", 
    "distancethumbToPinky", 
    "distanceThumbBaseToTip", 
    "distanceIndexBaseToTip", 
    "distanceMiddleBaseToTip", 
    "distanceRingBaseToTip", 
    "distancePinkyBaseToTip"]
featureColumns = originalFeatureColumns + engineeredFeatureColumns

def combineLandmarkData(landmarkDirs):
    """
    Combines multiple landmark data CSV files into a single dataframe.
    """
    dataframes =[]
    
    for landmarkDir in landmarkDirs:
        df = pd.read_csv(landmarkDir)
        dataframes.append(df)

    # Combine all dataframes into a single dataframe
    combinedDF = pd.concat(dataframes, ignore_index=True)

    # Sort by class label
    combinedDF = combinedDF.sort_values(by="classLabel", ascending=True)
    combinedDF = combinedDF.reset_index(drop=True)

    return combinedDF

if __name__ == "__main__":
    # Combine landmark data from multiple sources
    combinedDF = combineLandmarkData(landmarkDirs)

    """
    Perform initial analysis on the combined landmark data.
    """
    # Analyse the class distribution
    plotClassDistribution(combinedDF)

    # Analyse the range of values for original features
    plotFeatureRangeOfValues(combinedDF, originalFeatureColumns)

    # Analyse feature statistics
    analyseFeatureStatistics(combinedDF)

    """
    Clean the combined landmark data.
    """
    cleanedDF = clean(combinedDF, landmarkDirs, originalFeatureColumns)

    if cleanedDF is None:
        exit("Failed to clean the dataset.")

    """
    Preprocess the cleaned landmark data.
    """
    preprocessedDF = preprocess(cleanedDF)

    """
    Engineer features from the preprocessed landmark data.
    """
    engineeredDF = featureEngineer(preprocessedDF)

    """
    Save the engineered dataframe to a CSV file.
    """
    engineeredDF.to_csv("EngineeredData.csv", index=False)

    """
    Analyse the range of values for original (preprocessed) + engineered features
    """
    plotFeatureRangeOfValues(engineeredDF, featureColumns)
