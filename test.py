from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import pandas as pd
from knn import getKNN
from handCleaningPreprocessingFeatureEngineering.main import featureColumns
import numpy as np
import matplotlib.pyplot as plt
import pickle
import os

filepath = "models/"
with open(filepath + "knnModel.pkl", "rb") as f:
    model = pickle.load(f)
print(model)
# print(model.values())
values = list(model.values())
# print(values[0])
keys = list(model.keys())
for k in keys: print(k)