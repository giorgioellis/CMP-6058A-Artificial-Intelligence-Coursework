#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a Hand Landmark feature engineer for Task 2 Q6

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   19/11/2026

@contributions:
- 100434892: Created the full functionality of the featureEngineer.py script, including implementing functions to engineer thumb-fingertip distances, finger extension distances, and joint angles (later made redundant).

"""

import numpy as np

def engineerThumbFingertipDistances(preprocessedDF):
    """
    Creates 4 new features per hand image based on straight-line distances between thumb tip and each fingertip.
    Helps distinguish between different thumb positions, like pinching (fingertips closer to thumb tip) vs thumb and fingers spread apart (fingertips further from thumb tip).
    Returns a new dataframe adding the new thumb-fingertip distance features.
    """

    engineeredThumbFingertipDistancesDF = preprocessedDF.copy()

    distancePairs = { # Define the landmark pairs for which to calculate distances (thumb tip to fingertips of other fingers)
        "thumbToIndex": (4, 8), # THUMB_TIP (4), INDEX_FINGER_TIP (8)
        "thumbToMiddle": (4, 12), # THUMB_TIP (4), MIDDLE_FINGER_TIP (12)
        "thumbToRing": (4, 16), # THUMB_TIP (4), RING_FINGER_TIP (16)
        "thumbToPinky": (4, 20) # THUMB_TIP (4), PINKY_TIP (20)
    }

    for featureName, (pointA, pointB) in distancePairs.items(): # Point A is the thumb tip (landmark 4), Point B is the fingertip of the other fingers (landmarks 8, 12, 16, 20)
        engineeredThumbFingertipDistancesDF[f"distance{featureName}"] = np.sqrt(
            (engineeredThumbFingertipDistancesDF[f"x{pointA}"] - engineeredThumbFingertipDistancesDF[f"x{pointB}"]) ** 2 +
            (engineeredThumbFingertipDistancesDF[f"y{pointA}"] - engineeredThumbFingertipDistancesDF[f"y{pointB}"]) ** 2 +
            (engineeredThumbFingertipDistancesDF[f"z{pointA}"] - engineeredThumbFingertipDistancesDF[f"z{pointB}"]) ** 2
        ) # Calculate Euclidean distance in 3D space between the two landmarks, and store as a new feature in the dataframe (vectorised calculation).

    return engineeredThumbFingertipDistancesDF


def engineerFingerExtensionDistances(engineeredThumbFingertipDistancesDF):
    """
    Creates 5 new features per hand image based on straight-line distances between base of fingers (MCP) and corresponding fingertips (TIP).
    Helps distinguish between folded or extended fingers, as folded fingertips will have shorter distances to the finger base compared to extended fingers.
    Returns a new dataframe adding the new finger extension features.
    """

    engineeredFingerExtensionDistancesDF = engineeredThumbFingertipDistancesDF.copy()

    # Define the landmark pairs for which to calculate distances (fingertips to palm)
    distancePairs = {
        "ThumbBaseToTip": (2, 4), # THUMB_MCP (2), THUMB_TIP (4)
        "IndexBaseToTip": (5, 8), # INDEX_FINGER_MCP (5), INDEX_FINGER_TIP (8)
        "MiddleBaseToTip": (9, 12), # MIDDLE_FINGER_MCP (9), MIDDLE_FINGER_TIP (12)
        "RingBaseToTip": (13, 16), # RING_FINGER_MCP (13), RING_FINGER_TIP (16)
        "PinkyBaseToTip": (17, 20) # PINKY_MCP (17), PINKY_TIP (20)
    }

    for featureName, (pointA, pointB) in distancePairs.items():
        engineeredFingerExtensionDistancesDF[f"distance{featureName}"] = np.sqrt(
            (engineeredFingerExtensionDistancesDF[f"x{pointA}"] - engineeredFingerExtensionDistancesDF[f"x{pointB}"]) ** 2 +
            (engineeredFingerExtensionDistancesDF[f"y{pointA}"] - engineeredFingerExtensionDistancesDF[f"y{pointB}"]) ** 2 +
            (engineeredFingerExtensionDistancesDF[f"z{pointA}"] - engineeredFingerExtensionDistancesDF[f"z{pointB}"]) ** 2
        )

    return engineeredFingerExtensionDistancesDF


def engineerJointAngles(engineeredFingerExtensionDistancesDF): # Now redundant
    """
    Creates 5 new features per hand image based on angles at the finger joints (MCP, PIP, TIP) using the dot product formula for angle calculation.
    Helps distinguish between different finger positions, as folded fingers will have smaller angles at the joints compared to extended fingers.
    Returns a new dataframe adding the new joint angle features.
    """
    engineeredJointAnglesDF = engineeredFingerExtensionDistancesDF.copy()

    fingerJoints = {
        "Thumb": (2, 3, 4), # THUMB_MCP (2), THUMB_IP (3), THUMB_TIP (4)
        "Index": (5, 6, 8), # INDEX_FINGER_MCP (5), INDEX_FINGER_PIP (6), INDEX_FINGER_TIP (8)
        "Middle": (9, 10, 12), # MIDDLE_FINGER_MCP (9), MIDDLE_FINGER_PIP (10), MIDDLE_FINGER_TIP (12)
        "Ring": (13, 14, 16), # RING_FINGER_MCP (13), RING_FINGER_PIP (14), RING_FINGER_TIP (16)
        "Pinky": (17, 18, 20) # PINKY_MCP (17), PINKY_PIP (18), PINKY_TIP (20)
    }

    for finger, (pointA, pointB, pointC) in fingerJoints.items():
        # Gather the 3D coordinates of the three points for each finger for all images
        pointAPoints = engineeredJointAnglesDF[[f"x{pointA}", f"y{pointA}", f"z{pointA}"]].to_numpy()
        pointBPoints = engineeredJointAnglesDF[[f"x{pointB}", f"y{pointB}", f"z{pointB}"]].to_numpy()
        pointCPoints = engineeredJointAnglesDF[[f"x{pointC}", f"y{pointC}", f"z{pointC}"]].to_numpy()

        """
        Calculate angle between two 3D vectors using the dot product formula:

        theta = arccos((BA . BC) / (|BA| * |BC|))

        BA . BC is the dot product of the two vectors.
        |BA| is the magnitude (length) of vector BA.
        |BC| is the magnitude (length) of vector BC.
        arccos is the inverse cosine function used to return the angle in radians.
        theta is the angle between the two vectors in radians.
        """
        # Calculate vectors from middle point to other two points
        pointBToAVector = pointAPoints - pointBPoints # Direction from point B to point A
        pointBToCVector = pointCPoints - pointBPoints # Direction from point B to point C

        # Calculate dot product of the two point vectors (numerator of cosine formula)
        dotProduct = np.sum(pointBToAVector * pointBToCVector, axis=1) # Use axis=1 to calculate across rows (axis=0 would be down columns), to get dot product for each image.

        # Calculate magnitude (length) of each vector (denominator of cosine formula is both of these multiplied together)
        pointBToAMagnitude = np.linalg.norm(pointBToAVector, axis=1)
        pointBToCMagnitude = np.linalg.norm(pointBToCVector, axis=1)
        denominator = pointBToAMagnitude * pointBToCMagnitude

        # Calculate angle in radians
        cosRadians = np.arccos(dotProduct / denominator) # Brackets shows the numerator over denominator for formula, and arccos is cos^-1 (inverse cosine).

        # Get degrees from radians
        cosAngle = np.degrees(cosRadians)

        # Store angle feature in the dataframe
        engineeredJointAnglesDF[f"jointAngle{finger}"] = cosAngle

    return engineeredJointAnglesDF


def featureEngineer(preprocessedDF):
    engineeredThumbFingertipDistancesDF = engineerThumbFingertipDistances(preprocessedDF)

    engineeredFingerExtensionDistancesDF = engineerFingerExtensionDistances(engineeredThumbFingertipDistancesDF)

    # Made redundant (as was damaging performance), but kept as an example as a tested feature engineering function that was found to be ineffective.
    # engineeredJointAnglesDF = engineerJointAngles(engineeredFingerExtensionDistancesDF)

    return engineeredFingerExtensionDistancesDF
