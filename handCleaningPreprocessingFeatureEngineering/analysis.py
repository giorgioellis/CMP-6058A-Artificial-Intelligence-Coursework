#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a Hand Landmark data analyser for Task 2 Q6

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   18/11/2026

@contributions:
- 100434892: Created the full functionality of the analysis.py script, including implementing functions to plot class distribution, feature range of values, and analyse feature statistics.

"""

import matplotlib.pyplot as plt
import pandas as pd
import math

def plotClassDistribution(dataframe):
    """
    Generates a bar chart of the class distribution in the given dataframe.
    """
    classCounts = dataframe["classLabel"].value_counts().sort_index()

    print("\nClass distribution:")
    print(classCounts)

    plt.figure(figsize=(12, 5))

    classCounts.plot(kind="bar")

    plt.title("Number of Images per Hand Sign")
    plt.xlabel("Hand Sign")
    plt.ylabel("Number of Images")

    plt.tight_layout()
    plt.show()


def plotFeatureRangeOfValues(dataframe, featureColumns):
    """
    Generates histograms of the distribution of all features in the dataframe.
    """
    numFeatures = len(featureColumns)
    cols = 9
    rows = math.ceil(numFeatures / cols)
    dataframe[featureColumns].hist(bins=20, figsize=(20, 15), layout=(rows, cols))

    plt.suptitle(f"Distribution of all Hand Landmark Features")
    plt.tight_layout()
    plt.show()


def analyseFeatureStatistics(dataframe):
    """
    Generates a summary of statistics for all features in the dataframe.
    """
    featureStats = dataframe.describe().transpose()

    pd.set_option('display.max_rows', None)

    print("\nFeature statistics:")
    print(featureStats)
