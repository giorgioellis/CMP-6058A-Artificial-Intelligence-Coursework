#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a Hand Landmark data preprocessor for Task 2 Q6

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   19/11/2026

@contributions:
- 100434892: Created the full functionality of the preprocess.py script, including implementing functions to translate and normalise hand landmark coordinates, making hand pose recognition independent of hand position and size.

"""

import numpy as np

def translateLandmarks(cleanedDF):
    """
    Translates landmarks (transformation) relative to common reference point (WRIST - landmark 0), so hand pose recognition is independent of hand position or size.
    Returns transformed dataframe containing translated coordinates.
    """

    transformedDF = cleanedDF.copy()

    for index, row in transformedDF.iterrows():
        wristX = row["x0"]
        wristY = row["y0"]
        wristZ = row["z0"]

        for i in range(21):
            transformedDF.at[index, f"x{i}"] = row[f"x{i}"] - wristX
            transformedDF.at[index, f"y{i}"] = row[f"y{i}"] - wristY
            transformedDF.at[index, f"z{i}"] = row[f"z{i}"] - wristZ

    return transformedDF


def normaliseScale(transformedDF):
    """
    Normalise hand landmark coordinates relative to distance between the wrist (WRIST - landmark 0) and the middle finger knuckle (MIDDLE_FINGER_MCP - landmark 9) as a central point.
    Purpose is to make hand representation independent of hand size, by using distance between the two points as a scaling factor.
    Returns normalised dataframe containing normalised coordinates.
    """

    normalisedDF = transformedDF.copy()

    for index, row in normalisedDF.iterrows():
        wristX = row["x0"]
        wristY = row["y0"]
        wristZ = row["z0"]

        middleFingerKnuckleX = row["x9"]
        middleFingerKnuckleY = row["y9"]
        middleFingerKnuckleZ = row["z9"]

        distance = np.sqrt((middleFingerKnuckleX - wristX) ** 2 + (middleFingerKnuckleY - wristY) ** 2 + (middleFingerKnuckleZ - wristZ) ** 2) # Euclidean distance 3D

        for i in range(21):
            normalisedDF.at[index, f"x{i}"] = row[f"x{i}"] / distance
            normalisedDF.at[index, f"y{i}"] = row[f"y{i}"] / distance
            normalisedDF.at[index, f"z{i}"] = row[f"z{i}"] / distance

    return normalisedDF


def preprocess(cleanedDF):
    transformedDF = translateLandmarks(cleanedDF)

    normalisedDF = normaliseScale(transformedDF)

    return normalisedDF
