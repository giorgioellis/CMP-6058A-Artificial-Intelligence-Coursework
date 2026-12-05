#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a Hand Landmarker for Task 2 Q5

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   09/11/2026

@contributions:
- 100434892: Created the full functionality of the original handLandmarker.py script, including reading the files, processing the images, and saving the results to a CSV file.
- 100477992: Split the functionality into two functions, one for the original dataset structure, and another for a single image.

"""

from PIL import Image, ImageOps, ImageDraw
from hands_connections import HAND_CONNECTIONS
import pandas as pd
import mediapipe as mp
import numpy as np
import os

# --- FUNCTIONS ---
def landmarkFormattedFiles(landmarker, subfolders, datasetDir, failedImages, rows):
    """
    The original function to landmark all images in the dataset directory, expecting a set subfolder 
    structure ranging from A-Z, with each folder containing images of the corresponding letter.
    Processes each image, detecting hand landmarks using the MediaPipe model .task file, and saves annotated 
    images in a new directory alongside the original dataset, and compiles the landmark coordinates into a CSV file 
    for later use.
    """
    with landmarker: #HandLandmarker.create_from_options(options) as:
        for subfolder in subfolders:
            imagePath = f"{datasetDir}/{subfolder}"
            for imageName in sorted(os.listdir(imagePath), key=lambda x: int(os.path.splitext(x)[0].split('_')[-1])):
                imagePath = f"{datasetDir}/{subfolder}/{imageName}"
                print(f"Processing {imagePath}...")

                features = [0.0] * 63

                try:
                    with Image.open(imagePath) as img:
                        img = ImageOps.exif_transpose(img).convert("RGB")
                        rgb_image = np.array(img)

                    mpImage = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

                    result = landmarker.detect(mpImage)

                    if result.hand_landmarks:
                        landmarks = result.hand_landmarks[0]

                        for i, landmark in enumerate(landmarks):
                            features[i * 3] = landmark.x
                            features[i * 3 + 1] = landmark.y
                            features[i * 3 + 2] = landmark.z

                        annotatedImage = Image.fromarray(rgb_image)
                        draw = ImageDraw.Draw(annotatedImage)
                        height, width, _ = rgb_image.shape

                        for connection in HAND_CONNECTIONS:
                            start = connection[0]
                            end = connection[1]
                            startX = int(landmarks[start].x * width)
                            startY = int(landmarks[start].y * height)
                            endX = int(landmarks[end].x * width)
                            endY = int(landmarks[end].y * height)
                            draw.line((startX, startY, endX, endY), fill="blue", width=2)

                        for i, landmark in enumerate(landmarks):
                            x = int(landmark.x * width)
                            y = int(landmark.y * height)
                            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="red")
                            draw.text((x + 5, y - 10), str(i), fill="red")

                        os.makedirs(f"{datasetDir.rstrip('/')} Landmarked/{subfolder}", exist_ok=True)
                        annotatedImage.save(f"{datasetDir.rstrip('/')} Landmarked/{subfolder}/annotated_{imageName}")
                    else:
                        # If no hand detected in the image
                        noHandCount += 1

                except Exception as e: # If image file corrupted or cannot be processed
                    failedImages.append((str(imagePath), str(e)))

                rows.append([imageName] + features + [subfolder])

def landmarkOne(landmarker, datasetDir, failedImages, rows):
    dirContents = os.listdir(datasetDir)
    if (len(dirContents) == 1 and (dirContents[0].lower().endswith(".png")) 
    or (dirContents[0].lower().endswith(".jpg"))):
        with landmarker: #HandLandmarker.create_from_options(options) as
            imageName = dirContents[0]
            imagePath = f"{datasetDir}{imageName}"
            print(f"Processing {imagePath}...")
            features = [0.0] * 63

            try:
                with Image.open(imagePath) as img:
                    img = ImageOps.exif_transpose(img).convert("RGB")
                    rgb_image = np.array(img)

                mpImage = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)

                result = landmarker.detect(mpImage)

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]

                    for i, landmark in enumerate(landmarks):
                        features[i * 3] = landmark.x
                        features[i * 3 + 1] = landmark.y
                        features[i * 3 + 2] = landmark.z

                    annotatedImage = Image.fromarray(rgb_image)
                    draw = ImageDraw.Draw(annotatedImage)
                    height, width, _ = rgb_image.shape

                    for connection in HAND_CONNECTIONS:
                        start = connection[0]
                        end = connection[1]
                        startX = int(landmarks[start].x * width)
                        startY = int(landmarks[start].y * height)
                        endX = int(landmarks[end].x * width)
                        endY = int(landmarks[end].y * height)
                        draw.line((startX, startY, endX, endY), fill="blue", width=2)

                    for i, landmark in enumerate(landmarks):
                        x = int(landmark.x * width)
                        y = int(landmark.y * height)
                        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="red")
                        draw.text((x + 5, y - 10), str(i), fill="red")

                    annotatedImage.save(f"{datasetDir}annotated_{imageName}")
                else:
                    # If no hand detected in the image
                    noHandCount += 1

            except Exception as e: # If image file corrupted or cannot be processed
                failedImages.append((str(imagePath), str(e)))

            rows.append([imageName] + features)
            print(rows)

def isCorrectSubfolders(subfolders, datasetDir):
    for sf in subfolders:
        if not os.path.isdir(datasetDir + sf):
            return False
    return True
# ---

def main():
    datasetDir = "ASL_Uploads/"
    modelDir = "hand_landmarker.task"
    outputDir = "handLandmarks_uploadedFile.csv"

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    featureNames = []
    for i in range(21):
        featureNames.append(f"x{i}")
        featureNames.append(f"y{i}")
        featureNames.append(f"z{i}")

    # columns = ["imageName"] + featureNames + ["classLabel"]

    subfolders = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z"]    

    rows = []
    failedImages = []
    noHandCount = 0

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=modelDir),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=1)
                
    if isCorrectSubfolders(subfolders, datasetDir):
        columns = ["imageName"] + featureNames + ["classLabel"]
        landmarkFormattedFiles(HandLandmarker.create_from_options(options), subfolders, datasetDir, failedImages, rows)
    else:
        columns = ["imageName"] + featureNames
        landmarkOne(HandLandmarker.create_from_options(options), datasetDir, failedImages, rows)

    try:
        df = pd.DataFrame(rows, columns=columns)
    except Exception as e:
        for img in os.listdir(datasetDir):
            os.remove(f"{datasetDir}/{img}")
        raise(f"Exception occurred building the dataframe: {e}")
    df.to_csv(outputDir, index=False)

    print(f"Processing complete. Results saved to {outputDir}.")
    print(f"Dataset shape: {df.shape}")

    print(f"Failed images: {len(failedImages)}")
    for failedImage in failedImages:
        print(f"Failed to process {failedImage[0]}: {failedImage[1]}")

    print(f"Rows with all-zero features: ")
    for index, row in df.iterrows():
        if (row[featureNames] == 0.0).all():
            print(f"Row {index+1} ({row['imageName']}) has all-zero features.")

    print(f"Number of images with no hand detected: {noHandCount}")

if __name__ == "__main__":
    main()