#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes the methods needed, including training and improving classifiers, and producing plots for Task 2 Q7

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   22/11/2026

@contributions:
- 100434892: Created the full functionality of the training_and_optimisation.py script, including implementing the training and optimisation of KNN, Decision Tree, and Random Forest classifiers, as well as generating heatmaps and confusion matrices for performance evaluation.

"""

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from knn import getKNN
from handCleaningPreprocessingFeatureEngineering.main import featureColumns
import numpy as np
import matplotlib.pyplot as plt
import pickle


# Path to the engineered landmark data CSV file
engineeredDFPath = "EngineeredData.csv"


"""
kNN Specific Functions
"""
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


def doKNNCrossValidation(xTrain, yTrain, k, distanceMetric):
    """
    Uses 5-fold cross-validation to evaluate the performance of the KNN classifier on the training dataset.
    Returns the final confusion matrix after aggregating results from all folds.
    """
    # Split original dataset into 5 folds, while maintaining same proportion of each class in each fold. Shuffle to avoid bias.
    # Visualisation:
    # Fold 1: Validation Train Train Train Train
    # Fold 2: Train Validation Train Train Train
    # Fold 3: Train Train Validation Train Train
    # Fold 4: Train Train Train Validation Train
    # Fold 5: Train Train Train Train Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=45)
    dataSplits = skf.split(xTrain, yTrain) # Iterator to produce different index arrays of train/validation splits using the training data. xTrain is feature data, yTrain is the corresponding labels.

    finalConfusionMatrix = np.zeros((26, 26)) # blank confusion matrix, 26x26 for letters A-Z

    # Iterate through each fold, training and testing the KNN classifier on the respective training and testing sets, and updating the final confusion matrix with the results from each fold
    for fold, (trainingIndexes, validationIndexes) in enumerate(dataSplits):
        # Extract training features and corresponding labels (using advanced NumPy indexing).
        xTrainFold = xTrain[trainingIndexes]
        yTrainFold = yTrain[trainingIndexes]

        # Extract validation features and corresponding labels (using advanced NumPy indexing).
        xValidationFold = xTrain[validationIndexes]
        yValidationFold = yTrain[validationIndexes]

        # Perform the fold
        confusionMatrix = doKNNFold(xTrainFold, yTrainFold, xValidationFold, yValidationFold, k, distanceMetric)
        finalConfusionMatrix += confusionMatrix

    accuracy, sensitivity, specificity, precision = calculateMetrics(finalConfusionMatrix)
    # print(f"Accuracy: {accuracy:.3f}, Sensitivity: {sensitivity:.3f}, Specificity: {specificity:.3f}, Precision: {precision:.3f}")

    return accuracy, sensitivity, specificity, precision, finalConfusionMatrix


def optimiseKNN(xTrain, yTrain):
    """
    Attempts combinations of hyperparameters (k and distance metric) to find the best performing KNN classifier on the training dataset.
    """
    kValues = range(1, 16) # Test k values from 1 to 15
    distanceMetrics = ["Euclidean", "Manhattan", "CosineDistance"]

    results = []

    # Iterate through each combination of hyperparameters, performing 5-fold cross-validation and storing the results
    for k in kValues:
        for distanceMetric in distanceMetrics:
            # print(f"Evaluating KNN with k={k} and distance metric={distanceMetric.__name__}")
            accuracy, sensitivity, specificity, precision, _ = doKNNCrossValidation(xTrain, yTrain, k, distanceMetric)
            results.append({
                "k": k,
                "distanceMetric": distanceMetric,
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
    heatmapData = resultsDF.pivot(index="distanceMetric", columns="k", values="accuracy")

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


"""
Shared functions for Decision Tree and Random Forest Classifiers
"""
def doClassifierFold(xValidationFold, yValidationFold, classifier):
    """
    Performs Decision Tree or Random Forest classification on a single fold of the training dataset, using the specified number of neighbours (k) and distance metric.
    Returns the confusion matrix for the fold.
    """
    def letterToIndex(letter):
        return ord(letter) - 65

    confusionMatrix = np.zeros((26, 26)) # blank confusion matrix, 26x26 for letters A-Z

    # Predict class labels for the validation dataset
    predictions = classifier.predict(xValidationFold)

    # Loop through each pair of feature values and corresponding class label in validation set, and use Decision Tree classifier to predict class label based on training dataset, updating confusion matrix
    for (actual, predicted) in zip(yValidationFold, predictions):
        confusionMatrix[letterToIndex(actual)][letterToIndex(predicted)] += 1

    return confusionMatrix


def doClassifierCrossValidation(xTrain, yTrain, classifier):
    """
    Uses 5-fold cross-validation to evaluate the performance of the Decision Tree or Random Forest classifier on the training dataset.
    Returns the final confusion matrix after aggregating results from all folds.
    """

    # Split original dataset into 5 folds, while maintaining same proportion of each class in each fold. Shuffle to avoid bias.
    # Visualisation:
    # Fold 1: Validation Train Train Train Train
    # Fold 2: Train Validation Train Train Train
    # Fold 3: Train Train Validation Train Train
    # Fold 4: Train Train Train Validation Train
    # Fold 5: Train Train Train Train Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=45)
    dataSplits = skf.split(xTrain, yTrain) # Iterator to produce different index arrays of train/validation splits using the training data. xTrain is feature data, yTrain is the corresponding labels.

    finalConfusionMatrix = np.zeros((26, 26)) # blank confusion matrix, 26x26 for letters A-Z

    # Iterate through each fold, training and testing the Decision Tree classifier on the respective training and testing sets, and updating the final confusion matrix with the results from each fold
    for fold, (trainingIndexes, validationIndexes) in enumerate(dataSplits):
        # Extract training features and corresponding labels (using advanced NumPy indexing).
        xTrainFold = xTrain[trainingIndexes]
        yTrainFold = yTrain[trainingIndexes]

        # Extract validation features and corresponding labels (using advanced NumPy indexing).
        xValidationFold = xTrain[validationIndexes]
        yValidationFold = yTrain[validationIndexes]

        # Perform the fold
        classifier.fit(xTrainFold, yTrainFold) # Train classifier on training dataset (reinitialises the model for each fold)
        confusionMatrix = doClassifierFold(xValidationFold, yValidationFold, classifier)
        finalConfusionMatrix += confusionMatrix

    accuracy, sensitivity, specificity, precision = calculateMetrics(finalConfusionMatrix)
    # print(f"Accuracy: {accuracy:.3f}, Sensitivity: {sensitivity:.3f}, Specificity: {specificity:.3f}, Precision: {precision:.3f}")

    return accuracy, sensitivity, specificity, precision, finalConfusionMatrix


"""
Decision Tree Classifier Functions
"""
def optimiseDecisionTree(xTrain, yTrain):
    """
    Attempts combinations of hyperparameters (k and distance metric) to find the best performing Decision Tree classifier on the training dataset.
    """
    maxDepthOptions = range(1, 31) # Test max depth values from 1 to 30
    maxFeaturesOptions = [None, "sqrt", "log2"] # None means all features are considered for splitting
    criterionOptions = ["gini", "entropy"]

    results = []

    # Iterate through each combination of hyperparameters, performing 5-fold cross-validation and storing the results
    for depthOption in maxDepthOptions:
        for featuresOption in maxFeaturesOptions:
            for criterionOption in criterionOptions:
                # print(f"Evaluating Decision Tree with max depth={depthOption}, features={featuresOption}, and criterion={criterionOption}")
                decisionTree = DecisionTreeClassifier(max_depth=depthOption, max_features=featuresOption, criterion=criterionOption, random_state=45)
                accuracy, sensitivity, specificity, precision, _ = doClassifierCrossValidation(xTrain, yTrain, decisionTree)
                results.append({
                    "maxDepth": depthOption,
                    "maxFeatures": featuresOption,
                    "criterion": criterionOption,
                    "accuracy": accuracy,
                    "sensitivity": sensitivity,
                    "specificity": specificity,
                    "precision": precision
                })

    # Find the best configuration based on the highest accuracy
    bestConfiguration = max(results, key=lambda x: x["accuracy"])

    return results, bestConfiguration


def plotDecisionTreeHeatmap(results):
    """
    Plots a heatmap of the Decision Tree performance metrics (accuracy, sensitivity, specificity, precision) for different combinations of hyperparameters (maxDepth, maxFeatures, criterion).
    """
    resultsDF = pd.DataFrame(results)
    resultsDF["maxFeatures"] = resultsDF["maxFeatures"].fillna("None") # Replace nan with "None" for better readability

    criterionOptions = resultsDF["criterion"].unique()

    plt.figure(figsize=(14, 12))

    for criterion in criterionOptions:
        # Filter the results for the current criterion
        filteredResults = resultsDF[resultsDF["criterion"] == criterion]

        # Reshape the filtered results into matrix format for heatmap plotting, with maxDepth as rows and maxFeatures as columns
        heatmapData = filteredResults.pivot(index="maxDepth", columns="maxFeatures", values="accuracy")

        # Plot the heatmap
        plt.subplot(1, len(criterionOptions), criterionOptions.tolist().index(criterion) + 1)
        plt.imshow(heatmapData, interpolation="nearest", cmap=plt.cm.Blues)
        plt.title(f"Decision Tree - {criterion} Criterion")
        plt.xlabel("Max Features")
        plt.ylabel("Max Depth")
        plt.xticks(range(len(heatmapData.columns)), heatmapData.columns)
        plt.yticks(range(len(heatmapData.index)), heatmapData.index)
        plt.colorbar(label="Accuracy")

        for i in range(len(heatmapData)):
            for j in range(len(heatmapData.columns)):
                accuracy = heatmapData.iloc[i, j]
                plt.text(j, i, f"{accuracy:.3f}", ha="center", va="center", color="black", fontsize=7)

    plt.tight_layout()
    plt.show()



def optimiseRandomForest(xTrain, yTrain):
    """
    Attempts combinations of hyperparameters (k and distance metric) to find the best performing Random Forest classifier on the training dataset.
    """
    nEstimatorsOptions = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500] # Test n_estimators values from 50 to 500 in increments of 50
    maxDepthOptions = range(1, 31) # Test max depth values from 1 to 30
    maxFeaturesOptions = [None, "sqrt", "log2"] # None means all features are considered for splitting
    criterionOptions = ["gini", "entropy"]

    results = []

    # Iterate through each combination of hyperparameters, performing 5-fold cross-validation and storing the results
    for nEstimatorsOption in nEstimatorsOptions:
        for depthOption in maxDepthOptions:
            for featuresOption in maxFeaturesOptions:
                for criterionOption in criterionOptions:
                    # print(f"Evaluating Random Forest with n_estimators={nEstimatorsOption}, max depth={depthOption}, features={featuresOption}, and criterion={criterionOption}")
                    randomForest = RandomForestClassifier(n_estimators=nEstimatorsOption, max_depth=depthOption, max_features=featuresOption, criterion=criterionOption, random_state=45, n_jobs=-1)
                    accuracy, sensitivity, specificity, precision, _ = doClassifierCrossValidation(xTrain, yTrain, randomForest)
                    results.append({
                        "nEstimators": nEstimatorsOption,
                        "maxDepth": depthOption,
                        "maxFeatures": featuresOption,
                        "criterion": criterionOption,
                        "accuracy": accuracy,
                        "sensitivity": sensitivity,
                        "specificity": specificity,
                        "precision": precision
                    })

    # Find the best configuration based on the highest accuracy
    bestConfiguration = max(results, key=lambda x: x["accuracy"])

    return results, bestConfiguration


def plotRandomForestHeatmap(results):
    """
    Plots a heatmap of the Random Forest performance metrics (accuracy, sensitivity, specificity, precision) for different combinations of hyperparameters (n_estimators, maxDepth, maxFeatures, criterion).
    """
    resultsDF = pd.DataFrame(results)
    resultsDF["maxFeatures"] = resultsDF["maxFeatures"].fillna("None") # Replace nan with "None" for better readability

    criterionOptions = resultsDF["criterion"].unique()
    nEstimatorsOptions = resultsDF["nEstimators"].unique()

    for nEstimators in nEstimatorsOptions:
        plt.figure(figsize=(14, 12))
        for criterion in criterionOptions:
            # Filter the results for the current criterion
            filteredResults = resultsDF[(resultsDF["criterion"] == criterion) & (resultsDF["nEstimators"] == nEstimators)]

            # Reshape the filtered results into matrix format for heatmap plotting, with maxDepth as rows and maxFeatures as columns
            heatmapData = filteredResults.pivot(index="maxDepth", columns="maxFeatures", values="accuracy")

            # Plot the heatmap
            plt.subplot(1, len(criterionOptions), criterionOptions.tolist().index(criterion) + 1)
            plt.imshow(heatmapData, interpolation="nearest", cmap=plt.cm.Blues)
            plt.title(f"Random Forest - {criterion} Criterion")
            plt.xlabel("Max Features")
            plt.ylabel("Max Depth")
            plt.xticks(range(len(heatmapData.columns)), heatmapData.columns)
            plt.yticks(range(len(heatmapData.index)), heatmapData.index)
            plt.colorbar(label="Accuracy")

            for i in range(len(heatmapData)):
                for j in range(len(heatmapData.columns)):
                    accuracy = heatmapData.iloc[i, j]
                    plt.text(j, i, f"{accuracy:.3f}", ha="center", va="center", color="black", fontsize=7)

        plt.suptitle(f"Random Forest Hyperparameter Optimisation (5-Fold Cross-Validation) Accuracy - n_estimators={nEstimators}")

        plt.tight_layout()
        plt.show()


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


if __name__ == "__main__":
    """
    Initialise the training and testing datasets
    """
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


    """
    KNN Classifier Training and Optimisation
    """
    # Test the KNN classifier with 5-fold cross-validation and baseline hyperparameters (k=5, Euclidean distance metric).
    baselineAccuracy, baselineSensitivity, baselineSpecificity, baselinePrecision, baselineConfusionMatrix = doKNNCrossValidation(xTrain, yTrain, k=5, distanceMetric="Euclidean")
    printTitle = "kNN Baseline Hyperparameters Cross-Validation Performance: k=5, Euclidean Distance Metric"
    print(f"{printTitle}\n"
          f"{"=" * len(printTitle)}\n"
          f"Accuracy: {baselineAccuracy:.3f}\n"
          f"Sensitivity: {baselineSensitivity:.3f}\n"
          f"Specificity: {baselineSpecificity:.3f}\n"
          f"Precision: {baselinePrecision:.3f}\n")
    plotConfusionMatrix(baselineConfusionMatrix, "kNN 5-Fold Cross-Validation Confusion Matrix (Using baseline Hyperparameters: k=5, Euclidean Distance Metric)")

    # Find the best hyperparameters for the KNN classifier.
    results, bestConfiguration = optimiseKNN(xTrain, yTrain)
    bestK = bestConfiguration["k"]
    bestDistanceMetric = bestConfiguration["distanceMetric"]

    # Plot heatmap showing kNN performance (accuracy) metric for different combinations of hyperparameters.
    plotKNNHeatmap(results)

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
    printTitle = f"kNN Best Hyperparameters 5-Fold Cross-Validation Performance: k={bestK}, {bestDistanceMetric} Distance Metric"
    print(f"{printTitle}\n"
                  f"{"=" * len(printTitle)}\n"
                  f"Accuracy: {bestAccuracy:.3f}\n"
                  f"Sensitivity: {bestSensitivity:.3f}\n"
                  f"Specificity: {bestSpecificity:.3f}\n"
                  f"Precision: {bestPrecision:.3f}\n")
    plotConfusionMatrix(bestConfusionMatrix, f"kNN 5-Fold Cross-Validation Confusion Matrix (Using best Hyperparameters: k={bestK}, {bestDistanceMetric} Distance Metric)")

    # Test the KNN classifier on the testing set using the best hyperparameters.
    finalConfusionMatrix = doKNNFold(xTrain, yTrain, xTest, yTest, k=bestK, distanceMetric=bestDistanceMetric)
    finalAccuracy, finalSensitivity, finalSpecificity, finalPrecision = calculateMetrics(finalConfusionMatrix)
    printTitle = f"Final kNN Test Set Results: k={bestK}, {bestDistanceMetric} Distance Metric"
    print(f"{printTitle}\n"
        f"{"=" * len(printTitle)}\n"
        f"Accuracy: {finalAccuracy:.3f}\n"
        f"Sensitivity: {finalSensitivity:.3f}\n"
        f"Specificity: {finalSpecificity:.3f}\n"
        f"Precision: {finalPrecision:.3f}\n")
    plotConfusionMatrix(finalConfusionMatrix, f"Final kNN Test Set Confusion Matrix (Using best Hyperparameters: k={bestK}, {bestDistanceMetric} Distance Metric)")


    """
    Decision Tree Classifier Training and Optimisation
    """
    # Test the Decision Tree classifier with 5-fold cross-validation and baseline hyperparameters (max depth=5, max features=None, gini criterion).
    decisionTree = DecisionTreeClassifier(max_depth=5, max_features=None, criterion="gini", random_state=45)
    baselineAccuracy, baselineSensitivity, baselineSpecificity, baselinePrecision, baselineConfusionMatrix = doClassifierCrossValidation(xTrain, yTrain, decisionTree)
    printTitle = f"Decision Tree Baseline Hyperparameters Cross-Validation Performance: maxDepth=5, maxFeatures=None, gini Criterion"
    print(f"{printTitle}\n"
        f"{"=" * len(printTitle)}\n"
        f"Accuracy: {baselineAccuracy:.3f}\n"
        f"Sensitivity: {baselineSensitivity:.3f}\n"
        f"Specificity: {baselineSpecificity:.3f}\n"
        f"Precision: {baselinePrecision:.3f}\n")
    plotConfusionMatrix(baselineConfusionMatrix, f"Decision Tree 5-Fold Cross-Validation Confusion Matrix (Using baseline Hyperparameters: maxDepth=5, gini Criterion)")

    # Find the best hyperparameters for the Decision Tree classifier.
    results, bestConfiguration = optimiseDecisionTree(xTrain, yTrain)
    bestMaxDepth = bestConfiguration["maxDepth"]
    bestCriterion = bestConfiguration["criterion"]
    bestMaxFeatures = bestConfiguration["maxFeatures"]

    # Plot heatmap showing Decision Tree performance (accuracy) metric for different combinations of hyperparameters.
    plotDecisionTreeHeatmap(results)

    # Test the Decision Tree classifier with 5-fold cross-validation and newly found best hyperparameters.
    bestDecisionTree = DecisionTreeClassifier(max_depth=bestMaxDepth, max_features=bestMaxFeatures, criterion=bestCriterion, random_state=45)
    bestAccuracy, bestSensitivity, bestSpecificity, bestPrecision, bestConfusionMatrix = doClassifierCrossValidation(xTrain, yTrain, bestDecisionTree)
    printTitle = f"Decision Tree Best Hyperparameters 5-Fold Cross-Validation Performance: maxDepth={bestMaxDepth}, maxFeatures={bestMaxFeatures}, {bestCriterion} Criterion"
    print(f"{printTitle}\n"
        f"{"=" * len(printTitle)}\n"
        f"Accuracy: {bestAccuracy:.3f}\n"
        f"Sensitivity: {bestSensitivity:.3f}\n"
        f"Specificity: {bestSpecificity:.3f}\n"
        f"Precision: {bestPrecision:.3f}\n")
    plotConfusionMatrix(bestConfusionMatrix, f"Decision Tree 5-Fold Cross-Validation Confusion Matrix (Using best Hyperparameters: maxDepth={bestMaxDepth}, maxFeatures={bestMaxFeatures}, {bestCriterion} Criterion)")

    # Test the Decision Tree classifier on the testing set using the best hyperparameters.
    bestDecisionTree.fit(xTrain, yTrain)
    finalConfusionMatrix = doClassifierFold(xTest, yTest, bestDecisionTree)
    finalAccuracy, finalSensitivity, finalSpecificity, finalPrecision = calculateMetrics(finalConfusionMatrix)
    printTitle = f"Final Decision Tree Test Set Results: maxDepth={bestMaxDepth}, maxFeatures={bestMaxFeatures}, {bestCriterion} Criterion"
    print(f"{printTitle}\n"
        f"{"=" * len(printTitle)}\n"
        f"Accuracy: {finalAccuracy:.3f}\n"
        f"Sensitivity: {finalSensitivity:.3f}\n"
        f"Specificity: {finalSpecificity:.3f}\n"
        f"Precision: {finalPrecision:.3f}\n")
    plotConfusionMatrix(finalConfusionMatrix, f"Final Decision Tree Test Set Confusion Matrix (Using best Hyperparameters: maxDepth={bestMaxDepth}, maxFeatures={bestMaxFeatures}, {bestCriterion} Criterion)")

    # Save the pre-trained Decision Tree model with the best hyperparameters to a pkl file for later use.
    with open("decisionTreeModel.pkl", "wb") as f:
        pickle.dump(bestDecisionTree, f)


    """
    Random Forest Classifier Training and Optimisation
    """
    # Test the Random Forest classifier with 5-fold cross-validation and baseline hyperparameters (n_estimators=100, max depth=5, max features=None, gini criterion).
    randomForest = RandomForestClassifier(n_estimators=100, max_depth=5, max_features=None, criterion="gini", random_state=45, n_jobs=-1)
    baselineAccuracy, baselineSensitivity, baselineSpecificity, baselinePrecision, baselineConfusionMatrix = doClassifierCrossValidation(xTrain, yTrain, randomForest)
    printTitle = f"Random Forest Baseline Hyperparameters Cross-Validation Performance: n_estimators=100, maxDepth=5, maxFeatures=None, gini Criterion"
    print(f"{printTitle}\n"
        f"{"=" * len(printTitle)}\n"
        f"Accuracy: {baselineAccuracy:.3f}\n"
        f"Sensitivity: {baselineSensitivity:.3f}\n"
        f"Specificity: {baselineSpecificity:.3f}\n"
        f"Precision: {baselinePrecision:.3f}\n")
    plotConfusionMatrix(baselineConfusionMatrix, f"Random Forest 5-Fold Cross-Validation Confusion Matrix (Using baseline Hyperparameters: n_estimators=100, maxDepth=5, gini Criterion)")

    # Find the best hyperparameters for the Random Forest classifier.
    results, bestConfiguration = optimiseRandomForest(xTrain, yTrain)
    bestMaxDepth = bestConfiguration["maxDepth"]
    bestCriterion = bestConfiguration["criterion"]
    bestMaxFeatures = bestConfiguration["maxFeatures"]
    bestNEstimators = bestConfiguration["nEstimators"]

    # Plot heatmap showing Random Forest performance (accuracy) metric for different combinations of hyperparameters.
    plotRandomForestHeatmap(results)

    # Test the Random Forest classifier with 5-fold cross-validation and newly found best hyperparameters.
    bestRandomForest = RandomForestClassifier(n_estimators=bestNEstimators, max_depth=bestMaxDepth, max_features=bestMaxFeatures, criterion=bestCriterion, random_state=45, n_jobs=-1)
    bestAccuracy, bestSensitivity, bestSpecificity, bestPrecision, bestConfusionMatrix = doClassifierCrossValidation(xTrain, yTrain, bestRandomForest)
    printTitle = f"Random Forest Best Hyperparameters 5-Fold Cross-Validation Performance: n_estimators={bestNEstimators}, maxDepth={bestMaxDepth}, maxFeatures={bestMaxFeatures}, {bestCriterion} Criterion"
    print(f"{printTitle}\n"
        f"{"=" * len(printTitle)}\n"
        f"Accuracy: {bestAccuracy:.3f}\n"
        f"Sensitivity: {bestSensitivity:.3f}\n"
        f"Specificity: {bestSpecificity:.3f}\n"
        f"Precision: {bestPrecision:.3f}\n")
    plotConfusionMatrix(bestConfusionMatrix, f"Random Forest 5-Fold Cross-Validation Confusion Matrix (Using best Hyperparameters: n_estimators={bestNEstimators}, maxDepth={bestMaxDepth}, maxFeatures={bestMaxFeatures}, {bestCriterion} Criterion)")

    # Test the Random Forest classifier on the testing set using the best hyperparameters.
    bestRandomForest.fit(xTrain, yTrain)
    finalConfusionMatrix = doClassifierFold(xTest, yTest, bestRandomForest)
    finalAccuracy, finalSensitivity, finalSpecificity, finalPrecision = calculateMetrics(finalConfusionMatrix)
    printTitle = f"Final Random Forest Test Set Results: n_estimators={bestNEstimators}, maxDepth={bestMaxDepth}, maxFeatures={bestMaxFeatures}, {bestCriterion} Criterion"
    print(f"{printTitle}\n"
        f"{"=" * len(printTitle)}\n"
        f"Accuracy: {finalAccuracy:.3f}\n"
        f"Sensitivity: {finalSensitivity:.3f}\n"
        f"Specificity: {finalSpecificity:.3f}\n"
        f"Precision: {finalPrecision:.3f}\n")
    plotConfusionMatrix(finalConfusionMatrix, f"Final Random Forest Test Set Confusion Matrix (Using best Hyperparameters: n_estimators={bestNEstimators}, maxDepth={bestMaxDepth}, maxFeatures={bestMaxFeatures}, {bestCriterion} Criterion)")

    # Save the pre-trained Random Forest model with the best hyperparameters to a pkl file for later use.
    with open("randomForestModel.pkl", "wb") as f:
        pickle.dump(bestRandomForest, f)
