#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a K-Nearest Neighbors (KNN) classifier for Task 2 Q7

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   22/11/2026

@contributions:
- 100434892: Created the full functionality of the knn.py script, including implementing the KNN algorithm and distance metrics.

"""

import math

def euclidean(x1, x2):
    """
    Computes the Euclidean distance between two numerical feature arrays x1 and x2.
    """
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(x1, x2)))

def manhattan(x1, x2):
    """
    Computes the Manhattan distance between two numerical feature arrays x1 and x2.
    """
    return sum(abs(a - b) for a, b in zip(x1, x2))

def cosineDistance(x1, x2):
    """
    Computes the Cosine distance between two numerical feature arrays x1 and x2.
    Formula: cosine distance = 1 - (A . B) / (||A|| * ||B||), where A is x1 and B is x2.
    Returns the cosine distance, being 1 minus the cosine similarity between the two vectors.
    """
    # Calculate dot product of the two point vectors (numerator of cosine formula)
    dot_product = sum(a * b for a, b in zip(x1, x2))

    # Calculate magnitude (length) of each vector (denominator of cosine formula is both of these multiplied together)
    x1Magnitude = math.sqrt(sum(a ** 2 for a in x1))
    x2Magnitude = math.sqrt(sum(b ** 2 for b in x2))
    denominator = x1Magnitude * x2Magnitude

    if denominator == 0:
        return 1.0

    cosineSimilarity = dot_product / denominator

    cosineDistance = 1 - cosineSimilarity
    
    return cosineDistance


def getKNN(query, trainingDataset, trainingClassLabels, k, distanceMetric="Euclidean"):
    """
    Computes the k-nearest neighbours of a query point based on a specified distance function (default is Euclidean distance).
    Uses the training dataset and corresponding class labels to determine the k-nearest neighbours of the query point.
    Hyperparameters: k (number of neighbours to consider), distanceMetric (function to compute distance between points).
    Returns the class labels of the k-nearest neighbours.
    """
    # Determine the distance metric function to use based on the provided distanceMetric string.
    if distanceMetric == "Euclidean":
        distanceMetric = euclidean
    elif distanceMetric == "Manhattan":
        distanceMetric = manhattan
    elif distanceMetric == "CosineDistance":
        distanceMetric = cosineDistance
    else:
        raise ValueError(f"Invalid distance metric: {distanceMetric}. Supported metrics are 'Euclidean', 'Manhattan', and 'CosineDistance'.")

    distances = []

    # Iterate through each pair of training dataset item and corresponding class label, and compute distance between query point and training dataset item, appending the distance and class label together.
    for datasetItem, classLabel in zip(trainingDataset, trainingClassLabels):
        distance = distanceMetric(query, datasetItem)
        distances.append((distance, classLabel))

    # Sort the distance and class label pairs in ascending order and return the class labels of the k nearest neighbours.
    sortedDistances = sorted(distances, key=lambda distanceTuple: distanceTuple[0])

    # Truncate the sorted list to only include the k nearest neighbours.
    nearestNeighbours = [distanceTuple[1] for distanceTuple in sortedDistances[:k]]

    # Return the most frequently occurring class label among the k nearest neighbours.
    votes = {}
    for neighbour in nearestNeighbours:
        if neighbour in votes:
            votes[neighbour] += 1
        else:
            votes[neighbour] = 1
    return max(votes, key=votes.get)
