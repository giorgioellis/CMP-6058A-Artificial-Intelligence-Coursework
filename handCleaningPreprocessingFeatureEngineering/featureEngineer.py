#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a Hand Landmark feature engineer for Task 2 Q6

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   19/11/2026

"""

import numpy as np

def engineerThumbFingertipDistances(preprocessedDF):
    """
    Creates 4 new features per hand image based on straight-line distances between thumb tip and each fingertip.
    Helps distinguish between different thumb positions, like pinching (fingertips closer to thumb tip) vs extended fingers (fingertips further from thumb tip).
    Returns a new dataframe adding the new thumb-fingertip distance features.
    """

    engineeredThumbFingertipDistancesDF = preprocessedDF.copy()

    distancePairs = { # Define the landmark pairs for which to calculate distances (thumb tip to fingertips of other fingers)
        "thumbToIndex": (4, 8),
        "thumbToMiddle": (4, 12),
        "thumbToRing": (4, 16),
        "thumbToPinky": (4, 20)
    }

    for featureName, (pointA, pointB) in distancePairs.items(): # Point A is the thumb tip (landmark 4), Point B is the fingertip of the other fingers (landmarks 8, 12, 16, 20)
        engineeredThumbFingertipDistancesDF[f"distance{featureName}"] = np.sqrt(
            (engineeredThumbFingertipDistancesDF[f"x{pointA}"] - engineeredThumbFingertipDistancesDF[f"x{pointB}"]) ** 2 +
            (engineeredThumbFingertipDistancesDF[f"y{pointA}"] - engineeredThumbFingertipDistancesDF[f"y{pointB}"]) ** 2 +
            (engineeredThumbFingertipDistancesDF[f"z{pointA}"] - engineeredThumbFingertipDistancesDF[f"z{pointB}"]) ** 2
        ) # Calculate Euclidean distance in 3D space between the two landmarks, and store as a new feature in the dataframe (vectorised calculation).

    return engineeredThumbFingertipDistancesDF


def engineerFingerExtensionDistances(engineeredDistancesDF):
    """
    Creates 5 new features per hand image based on straight-line distances between base of fingers (MCP) and corresponding fingertips (TIP).
    Helps distinguish between folded or extended fingers, as folded fingertips will have shorter distances to the finger base compared to extended fingers.
    Returns a new dataframe adding the new finger extension features.
    """

    engineeredFingerExtensionDistancesDF = engineeredDistancesDF.copy()

    # Define the landmark pairs for which to calculate distances (fingertips to palm)
    distancePairs = {
        "ThumbBaseToTip": (2, 4),
        "IndexBaseToTip": (5, 8),
        "MiddleBaseToTip": (9, 12),
        "RingBaseToTip": (13, 16),
        "PinkyBaseToTip": (17, 20)
    }

    for featureName, (pointA, pointB) in distancePairs.items():
        engineeredFingerExtensionDistancesDF[f"distance{featureName}"] = np.sqrt(
            (engineeredFingerExtensionDistancesDF[f"x{pointA}"] - engineeredFingerExtensionDistancesDF[f"x{pointB}"]) ** 2 +
            (engineeredFingerExtensionDistancesDF[f"y{pointA}"] - engineeredFingerExtensionDistancesDF[f"y{pointB}"]) ** 2 +
            (engineeredFingerExtensionDistancesDF[f"z{pointA}"] - engineeredFingerExtensionDistancesDF[f"z{pointB}"]) ** 2
        )

    return engineeredFingerExtensionDistancesDF



def featureEngineer(preprocessedDF):
    engineeredDistancesDF = engineerThumbFingertipDistances(preprocessedDF)

    engineeredFingerExtensionDistancesDF = engineerFingerExtensionDistances(engineeredDistancesDF)

    return engineeredFingerExtensionDistancesDF
