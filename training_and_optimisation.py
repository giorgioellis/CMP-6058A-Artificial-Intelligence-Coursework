#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes the methods needed, including training and improving classifiers, and producing plots for Task 2 Q7

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   22/11/2026

"""

from sklearn.model_selection import train_test_split, StratifiedKFold
import pandas as pd
from knn import getKNN, euclidean, manhattan, cosineDistance
import numpy as np
import matplotlib.pyplot as plt
import pickle

engineeredDFPath = "draftEngineeredData.csv"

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


def doKNNFold(xTrainFold, yTrainFold, xValidationFold, yValidationFold, k, distanceMetric):
    """
    Performs KNN classification on a single fold of the training dataset, using the specified number of neighbours (k) and distance metric.
    Returns the confusion matrix for the fold.
    """
    def letterToIndex(letter):
        return ord(letter) - 65

    confusionMatrix = np.zeros((26, 26)) # blank confusion matrix, 26x26 for letters A-Z

    # Loop through each pair of feature values and corresponding class label in validation set, and use KNN classifier to predict class label based on training dataset, updating confusion matrix
    for (featureValueTest, classLabelTest) in zip(xValidationFold, yValidationFold):
        predicted = getKNN(featureValueTest, xTrainFold, yTrainFold, k, distanceMetric)
        actual = classLabelTest

        confusionMatrix[letterToIndex(actual)][letterToIndex(predicted)] += 1

    return confusionMatrix


def calculateMetrics(confusionMatrix):
    """
    Calculates accuracy, sensitivity, specificity and precision for a given confusion matrix result.
    Returns a tuple of the metrics: (accuracy, sensitivity, specificity, precision)
    """

    totalSamples = np.sum(confusionMatrix)
    numberOfClasses = 26

    totalCorrect = 0
    classSensitivies = []
    classSpecificities = []
    classPrecisions = []

    for i in range(numberOfClasses):
        TP = (confusionMatrix[i, i])
        FN = np.sum(confusionMatrix[i, :]) - TP
        FP = np.sum(confusionMatrix[:, i]) - TP
        TN = totalSamples - (TP + FN + FP)

        totalCorrect += TP

        # Sensitivity (recall)
        if (TP + FN) > 0: # Zero-division check
            sensitivty = TP / (TP + FN)
            classSensitivies.append(sensitivty)

        # Specificity
        if (TN + FP) > 0: # Zero-division check
            specificity = TN / (TN + FP)
            classSpecificities.append(specificity)

        # Precision
        if (TP + FP) > 0: # Zero-division check
            precision = TP / (TP + FP)
            classPrecisions.append(precision)

    accuracy = totalCorrect / totalSamples # Overall accuracy across all classes
    sensitivity = np.mean(classSensitivies) # Average the sensitivities across all classes to get overall sensitivity
    specificity = np.mean(classSpecificities) # Average the specificities across all classes to get overall specificity
    precision = np.mean(classPrecisions) # Average the precisions across all classes to get overall precision
    
    return accuracy, sensitivity, specificity, precision


def doKNNCrossValidation(xTrain, yTrain, k, distanceMetric):
    """
    Uses 5-fold cross-validation to evaluate the performance of the KNN classifier on the training dataset.
    Returns the final confusion matrix after aggregating results from all folds.
    """
    # Split original dataset into 5 folds, while maintaining same proportion of each class in each fold. Shuffle to avoid bias.
    # Visualisation:
    # Fold 1: Test Train Train Train Train
    # Fold 2: Train Test Train Train Train
    # Fold 3: Train Train Test Train Train
    # Fold 4: Train Train Train Test Train
    # Fold 5: Train Train Train Train Test
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=45)
    dataSplits = skf.split(xTrain, yTrain) # Iterator to produce different index arrays of train/validation splits using the training data. xTrain is feature data, yTrain is the corresponding labels.

    finalConfusionMatrix = np.zeros((26, 26)) # blank confusion matrix, 26x26 for letters A-Z

    # Iterate through each fold, training and testing the KNN classifier on the respective training and testing sets, and updating the final confusion matrix with the results from each fold
    for fold, (trainingIndexes, testingIndexes) in enumerate(dataSplits):
        # Extract training features and corresponding labels (using advanced NumPy indexing).
        xTrainFold = xTrain[trainingIndexes]
        yTrainFold = yTrain[trainingIndexes]

        # Extract validation features and corresponding labels (using advanced NumPy indexing).
        xValidationFold = xTrain[testingIndexes]
        yValidationFold = yTrain[testingIndexes]

        # Perform the fold
        confusionMatrix = doKNNFold(xTrainFold, yTrainFold, xValidationFold, yValidationFold, k, distanceMetric)
        finalConfusionMatrix += confusionMatrix

    accuracy, sensitivity, specificity, precision = calculateMetrics(finalConfusionMatrix)
    # print(f"Accuracy: {accuracy:.3f}, Sensitivity: {sensitivity:.3f}, Specificity: {specificity:.3f}, Precision: {precision:.3f}")

    return accuracy, sensitivity, specificity, precision, finalConfusionMatrix


def plotConfusionMatrix(confusionMatrix, title):
    """
    Plot the confusion matrix as a heatmap, with x-axis representing predicted labels and y-axis representing actual labels.
    Should be a diagonal matrix if the classifier is performing well, with outliers indicating misclassifications.
    """
    plt.figure(figsize=(12, 10))
    plt.imshow(confusionMatrix, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar(label="Number of Predictions")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    letters = [chr(i + 65) for i in range(26)]
    plt.xticks(range(26), letters)
    plt.yticks(range(26), letters)

    # Move x-axis to the top and set label position to top for better readability
    plt.gca().xaxis.tick_top()
    plt.gca().xaxis.set_label_position("top")

    for i in range(26):
        for j in range(26):
            plt.text(j, i, int(confusionMatrix[i, j]), ha="center", va="center", color="red")
    plt.tight_layout()
    plt.show()


def optimiseKNN(xTrain, yTrain):
    """
    Attempts combinations of hyperparameters (k and distance metric) to find the best performing KNN classifier on the training dataset.
    """
    kValues = range(1, 16) # Test k values from 1 to 15
    distanceMetrics = {"Euclidean": euclidean, "Manhattan": manhattan, "Cosine": cosineDistance} # Test Euclidean, Manhattan, and Cosine distance metrics

    results = []

    # Iterate through each combination of hyperparameters, performing 5-fold cross-validation and storing the results
    for k in kValues:
        for metricName, distanceMetric in distanceMetrics.items():
            # print(f"Evaluating KNN with k={k} and distance metric={distanceMetric.__name__}")
            accuracy, sensitivity, specificity, precision, _ = doKNNCrossValidation(xTrain, yTrain, k, distanceMetric)
            results.append({
                "k": k,
                "distanceMetric": metricName,
                "accuracy": accuracy,
                "sensitivity": sensitivity,
                "specificity": specificity,
                "precision": precision
            })

    # Find the best configuration based on the highest accuracy
    bestConfiguration = max(results, key=lambda x: x["accuracy"])

    return results, bestConfiguration


def plotKNNHeatmap(results):
    """
    Plots a heatmap of the KNN performance metrics (accuracy, sensitivity, specificity, precision) for different combinations of hyperparameters (k and distance metric).
    """
    resultsDF = pd.DataFrame(results)

    # Reshape results into matrix format for heatmap plotting, with distance metrics as rows and k values as columns
    heatmapData = resultsDF.pivot(index="distanceMetricName", columns="k", values="accuracy")

    # Plot the heatmap
    plt.figure(figsize=(10, 6))
    plt.imshow(heatmapData, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("kNN Hyperparameter Optimisation (5-Fold Cross-Validation) Accuracy")
    plt.xlabel("k (Number of Neighbours)")
    plt.ylabel("Distance Metric")
    plt.xticks(range(len(heatmapData.columns)), heatmapData.columns)
    plt.yticks(range(len(heatmapData.index)), heatmapData.index)
    plt.colorbar(label="Accuracy")

    # Add text annotation of accuracy to each cell
    for i in range(len(heatmapData)):
            for j in range(len(heatmapData.columns)):
                accuracy = heatmapData.iloc[i, j]
                plt.text(j, i, f"{accuracy:.3f}", ha="center", va="center", color="black")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    engineeredDF = pd.read_csv(engineeredDFPath)

    # Make input and output lists from the engineered dataframe, with input being the feature columns and output being the class labels
    input = engineeredDF[featureColumns].values.tolist()
    output = engineeredDF["classLabel"].tolist()

    # Split the data into training/cross-validation and testing sets, and stratifying the split based on the output labels to ensure balanced representation. Random state is the seed for reproducibility.
    # xTrain: 80% of original dataset (features)
    # yTrain: Corresponding labels for xTrain
    # xTest: 20% of original dataset (features)
    # yTest: Corresponding labels for xTest
    # Initial 80% for training and cross-validation, 20% for final testing after optimisation.
    xTrain, xTest, yTrain, yTest = train_test_split(input, output, test_size=0.2, random_state=45, stratify=output)

    # Convert to NumPy arrays for ability to use advanced indexing for splitting into folds.
    xTrain = np.array(xTrain)
    yTrain = np.array(yTrain)
    xTest = np.array(xTest)
    yTest = np.array(yTest)

    # Test the KNN classifier with 5-fold cross-validation and baseline hyperparameters (k=5, Euclidean distance metric).
    baselineAccuracy, baselineSensitivity, baselineSpecificity, baselinePrecision, baselineConfusionMatrix = doKNNCrossValidation(xTrain, yTrain, k=5, distanceMetric="Euclidean")
    printTitle = "Baseline Hyperparameters Cross-Validation Performance: k=5, Euclidean Distance Metric"
    print(f"{printTitle}\n"
          f"{"=" * len(printTitle)}\n"
          f"Accuracy: {baselineAccuracy:.3f}\n"
          f"Sensitivity: {baselineSensitivity:.3f}\n"
          f"Specificity: {baselineSpecificity:.3f}\n"
          f"Precision: {baselinePrecision:.3f}\n")
    plotConfusionMatrix(baselineConfusionMatrix, "5-Fold Cross-Validation Confusion Matrix (Using baseline Hyperparameters: k=5, Euclidean Distance Metric)")

    # Find the best hyperparameters for the KNN classifier.
    results, bestConfiguration = optimiseKNN(xTrain, yTrain)

    plotKNNHeatmap(results)

    bestK = bestConfiguration["k"]
    bestDistanceMetric = bestConfiguration["distanceMetric"]

    # Save the kNN model with the best hyperparameters to a file for later use.
    knnModel = {
        "xTrain": xTrain,
        "yTrain": yTrain,
        "bestK": bestK,
        "distanceMetric": bestDistanceMetric
    }

    with open("knnModel.pkl", "wb") as f:
        pickle.dump(knnModel, f)

    # Test the KNN classifier with 5-fold cross-validation and newly found best hyperparameters.
    bestAccuracy, bestSensitivity, bestSpecificity, bestPrecision, bestConfusionMatrix = doKNNCrossValidation(xTrain, yTrain, k=bestK, distanceMetric=bestDistanceMetric)
    printTitle = f"Best Hyperparameters Cross-Validation Performance: k={bestK}, {bestDistanceMetric} Distance Metric"
    print(f"{printTitle}\n"
                  f"{"=" * len(printTitle)}\n"
                  f"Accuracy: {bestAccuracy:.3f}\n"
                  f"Sensitivity: {bestSensitivity:.3f}\n"
                  f"Specificity: {bestSpecificity:.3f}\n"
                  f"Precision: {bestPrecision:.3f}\n")
    plotConfusionMatrix(bestConfusionMatrix, f"5-Fold Cross-Validation Confusion Matrix (Using best Hyperparameters: k={bestK}, {bestDistanceMetric} Distance Metric)")

    # Test the KNN classifier on the testing set using the best hyperparameters.
    finalConfusionMatrix = doKNNFold(xTrain, yTrain, xTest, yTest, k=bestK, distanceMetric=bestDistanceMetric)
    finalAccuracy, finalSensitivity, finalSpecificity, finalPrecision = calculateMetrics(finalConfusionMatrix)
    printTitle = f"Final Test Set Results: k={bestK}, {bestDistanceMetric} Distance Metric"
    print(f"{printTitle}\n"
        f"{"=" * len(printTitle)}\n"
        f"Accuracy: {finalAccuracy:.3f}\n"
        f"Sensitivity: {finalSensitivity:.3f}\n"
        f"Specificity: {finalSpecificity:.3f}\n"
        f"Precision: {finalPrecision:.3f}\n")
    plotConfusionMatrix(finalConfusionMatrix, f"Final Test Set Confusion Matrix (Using best Hyperparameters: k={bestK}, {bestDistanceMetric} Distance Metric)")
