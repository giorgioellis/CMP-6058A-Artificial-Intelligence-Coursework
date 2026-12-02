# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes the advanced game class for Task 2 Q9

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   24/11/2026

@contributions:
- 100432669: Created the functionality of the a3_advGame.py script based on the inital work done by 100476304, this includes
             Extra Features: Turn timer, Turn tracker, Noise map feature for randomly generated maps, Logging games into JSON file, Uploading JSON files of HINGER games and base replay system, sound effects using winsound
             Implemented the foundations for ASL hand image input including adding the button to upload hand images from file explorer, error and confirmation popups and handling/processing the move after successful hand input.
- 100476304: Extended the replay system to include clock recording, display move log inside replay screen and step through feature to go turn by turn through a replay.
- 100477992: Updated ASL hand input initially created by 100432669 to load the best hand detection model to predict a letter input to the game.

"""

# %% Setup ====================================================================
#general and GUI-related imports
import tkinter as tk
from tkinter import ttk
from tkinter.filedialog import askopenfilename
from tkinter import messagebox 
import os
import shutil
import random
import json
import datetime
from copy import copy
import time
#from handLandmarker import subfolders
import handLandmarker
#model-related imports
# from sklearn.model_selection import train_test_split, StratifiedKFold
# from sklearn.tree import DecisionTreeClassifier
# from sklearn.ensemble import RandomForestClassifier
from knn import getKNN
from handCleaningPreprocessingFeatureEngineering.main import (featureColumns, originalFeatureColumns)
from handCleaningPreprocessingFeatureEngineering.clean import cleanOne
# from handCleaningPreprocessingFeatureEngineering.analysis import (plotClassDistribution, plotFeatureRangeOfValues, analyseFeatureStatistics)
from handCleaningPreprocessingFeatureEngineering.preprocess import preprocess
from handCleaningPreprocessingFeatureEngineering.featureEngineer import featureEngineer
# import numpy as np
# import matplotlib.pyplot as plt
import pandas as pd

import pickle
from copy import copy
import time  #!!! can likely make redundant though using tkinter

#### LEAVE COMMENTED IF NOT ON WINDOWS
#import winsound

from a1_state import State
from a2_agent import Agent

"""
TODO:
- check subdir "models" contains a pickle file and unserialise it
- recheck for the loaded/unserialised file each go of the gameplay loop
- store recorded unseen set of demo alphabet imgs
- 
- get_move() modified to process a stored test image
- leave space for a function to process a live camera stream

"""

#Global variables, mostly tkinter related
root = None
buttons = []
moveVar = None
playerALabel = None
playerBLabel = None
resultLabel = None
turnLabel = None
game = None
setupCancelled = False
gameCancelled = False
isReplay = False
moveTimer = None
outOfTime = False
timerID = None
countdown = "30"  # option to change this in setup
moveUi = None
moveCount = "0"
replayLogFrame = None  #!!! this is scuffed

#AI classifier model loaded in
model = None
filepath = "models/"
try:
    with open(filepath + "knnModel.pkl", "rb") as f:
        model = pickle.load(f)
except FileNotFoundError:
    raise Exception("Failed to locate pickle file.")
except EOFError:
    raise Exception("No readable input from file provided.")
except:
    raise Exception("Couldn't load in classifier model.")

# %% GUI SETUP ================================================================

def stateGUI(state):
    global buttons, moveVar, replayLogFrame

    moveVar = tk.StringVar(root)
    buttons = []

    if isReplay:
        #Main container
        mainFrame = tk.Frame(root)
        mainFrame.pack(pady=(5, 10), padx=10, fill="both", expand=True)

        #Left Container
        boardFrame = tk.Frame(mainFrame)
        boardFrame.pack(side="left", padx=10)

        #Right Container
        replayFrame = tk.Frame(mainFrame)
        replayFrame.pack(side="right", padx=10, fill="both", expand=True)

        #Title for move log
        tk.Label(replayFrame, text="Move Log", font=("Arial", 16, "bold")
                 ).pack(pady=(0, 5))

        #Scrolling and canvas (for the log/table) initialisation
        logContainer = tk.Frame(replayFrame, bg="#f0f0f0")
        logContainer.pack(fill="both", expand=True)
        logCanvas = tk.Canvas(logContainer, bg="#f0f0f0")
        logScrollbar = ttk.Scrollbar(logContainer)
        replayLogFrame = tk.Frame(logCanvas, bg="#f0f0f0")

        #Makes the table fill the canvas
        logWindow = logCanvas.create_window((0, 0), window=replayLogFrame, 
                                            anchor="nw")

        #Update handleing
        def updateLogSize(event):
            logCanvas.configure(scrollregion=logCanvas.bbox("all"))

        def updateLogWidth(event):
            logCanvas.itemconfigure(logWindow, width=event.width)

        replayLogFrame.bind("<Configure>", updateLogSize)
        logCanvas.bind("<Configure>", updateLogWidth)

        #Canvas and scroll setup x2
        logCanvas.configure(yscrollcommand=logScrollbar.set)
        logCanvas.pack(side="left", fill="both", expand=True)
        logScrollbar.pack(side="right", fill="y")

        #Controls (previous, play/pause, next)
        controlsFrame = tk.Frame(replayFrame, bg="#f0f0f0")
        controlsFrame.pack(fill="x", pady=10)

        tk.Button(controlsFrame, text="|< Previous", 
                  command=game.replayPreviousMove, width=12,).pack(side="left",
                                                                   padx=5)
        
        game.replayPlayButton = tk.Button(controlsFrame, text="Play", 
                                          command=game.replayToggle, width=10)
        game.replayPlayButton.pack(side="left", padx=5)

        tk.Button(controlsFrame, text="Next >|", command=game.replayNextEvent, 
                  width=12,).pack(side="left", padx=5)

        #Scroll wheel event handleing
        def scrollLog(event): logCanvas.yview_scroll(int(-1 * (event.delta / 120)), "units")
        logCanvas.bind("<Enter>", lambda e: logCanvas.bind_all("<MouseWheel>", scrollLog))
        logCanvas.bind("<Leave>", lambda e: logCanvas.unbind_all("<MouseWheel>"))
    
    else: #If not a replay (its a normal game)
        boardFrame = tk.Frame(root)
        boardFrame.pack(pady=20)
        
        #ASL input button
        fileButton = tk.Button(root, text="Input Move Via ASL", width=15,
        height=2, font=("Arial", 12, "bold"), relief="flat", bd=0,
            bg="light grey", activebackground="blue", command=handleASLInput)
        fileButton.pack(pady=10)

    #Creates the board
    for i in range(25):
        button = tk.Button(boardFrame, text=chr(i + 65), width=8, height=3,
                           font=("Arial", 12, "bold"), relief="flat", bd=0,
                           activebackground="blue",command=lambda x=i: detectPress(x))
        button.grid(row=i // 5, column=i % 5, padx=2, pady=2)
        buttons.append(button)

    updateBoard(state)

# %% ASL Input Handling =======================================================

def handleASLInput():
    #check for destination dir, make if not there
    uploadPath = ("ASL_Uploads")
    if not os.path.isdir(uploadPath):
        os.mkdir(uploadPath)

    #delete files in ASL_Uploads if any leftover from a prev move or game
    for img in os.listdir(uploadPath):
        os.remove(f"{uploadPath}/{img}")
    if os.path.exists("handLandmarks_uploadedFile.csv"): os.remove("handLandmarks_uploadedFile.csv")
    else: print("Uploaded image CSV doesn't exist.")
    if os.path.exists("upload_engineered.csv"): os.remove("upload_engineered.csv")
    else: print("Engineered CSV for uploaded image doesn't exist.")
    
    #get source file path from user
    filePath = askopenfilename()
    if not filePath:
        return
    if not (filePath.lower().endswith(".jpg") or filePath.lower().endswith(".png")):
        messagebox.showerror(title="Wrong File Format", message="Error: The file you uploaded is not a png or jpg.")
    
    #source file copied into ASL_Uploads folder
    try:
        # shutil.copy(filePath, f"{uploadPath}/{os.path.basename(filePath)}")
        shutil.copyfile(filePath, f"{uploadPath}/{os.path.basename(filePath)}")
        print("File upload successful.")
    except shutil.SameFileError:
        print("Source and destination are same file.")
    except PermissionError:
        print("Permission denied.")
    except Exception as e:
        print(f"Unknown exception has occurred: {e}")

    if not processASLInput(uploadPath):
        messagebox.showerror(title="Failed To Process", message="Error: Processing of uploaded file failed. Try again.")
        return
    letter = processASLInput(uploadPath) #calls functions to run landmarker then model classifier on the image in this folder
    
    confirmInput = messagebox.askquestion(title="Confirm Input", message="MediaPipe has detected your ASL input as: " + letter + " Do you wish to submit " + letter + " as your move?")
    if confirmInput == "yes":
        moveVar.set(letter)

def aslModelPrediction():
    #KNN model vars
    params = list(model.values())
    xTrain = params[0]
    yTrain = params[1]
    bestK = params[2]
    distanceMetric = params[3]

    #retrieve csv of uploaded img
    landmarkDir = "handLandmarks_uploadedFile.csv"
    df = pd.read_csv(landmarkDir)
    
    #df cleaning
    cleaned = cleanOne(df, landmarkDir, originalFeatureColumns)
    if cleaned is None:
        print("Failed to clean the dataset.")
        return None
    
    #preprocessing and appending extra features
    preprocessed = preprocess(cleaned)
    engineered = featureEngineer(preprocessed)
    
    #save new df csv
    engineered.to_csv("upload_engineered.csv", index=False)
    for index, row in engineered.iterrows():
        featureValues = row[featureColumns].values.tolist()
    
    predicted = getKNN(featureValues, xTrain, yTrain, bestK, distanceMetric)
    return predicted

def processASLInput(dirPath):
    try:
        # with open("handLandmarker.py") as f:
        #     exec(f.read())
        handLandmarker.main()
    except Exception as e:
        print(f"Failed to execute landmarker script: {e}")

    # for img in os.listdir(dirPath):
    #     if "annotated_" in img:
    #         letter = str(aslModelPrediction())
    
    for img in os.listdir(dirPath):
        if "annotated_" in img:
            try:
                letter = str(aslModelPrediction())
            except Exception as e:
                print(f"Failed to return a valid letter using the recogniser model: {e}")
            finally:
                if os.path.exists("handLandmarks_uploadedFile.csv"): os.remove("handLandmarks_uploadedFile.csv")
                else: print("Uploaded image CSV doesn't exist.")
                if os.path.exists("upload_engineered.csv"): os.remove("upload_engineered.csv")
                else: print("Engineered CSV for uploaded image doesn't exist.")
                if os.path.exists(f"{dirPath}/{img}"): os.remove(f"{dirPath}/{img}")

    if letter is not None:
        return letter
    return None
    # PROCESS FILE INPUT HERE USING MEDIAPIPE
    # The current solution is temporary and only grabs the name of the letter from file name just to test functionality of popup/move input
    # marker = "advGame_ASL_Input/"
    # letter = file[file.find(marker) + len(marker)]
    # return letter
        
def detectPress(move):
    moveVar.set(chr(move + 65))

#flashes the given grid position the given color, can reset board after 0.4s
def flashGrid(move, color="blue", reset=True):
    index = ord(move.upper()) - 65
    
    #Z Exception
    if index == 25:
        return

    buttons[index].config(bg=color, fg="white")
    root.update_idletasks()
    if reset:
        root.after(400, lambda: updateBoard(game.state))

#updates the board state
def updateBoard(state):
    for i in range(25):
        if state.grid[i] == 1:
            buttons[i].config(state="normal", bg="#4CAF50", fg="white")
        else:
            buttons[i].config(state="normal", bg="#777777", fg="white")
    root.update_idletasks()

#updates the scores
def updateScores(game):
    playerALabel.config(text=f"{game.playerA.name}: {game.playerA.score}")
    playerBLabel.config(text=f"{game.playerB.name}: {game.playerB.score}")
    root.update()

#updates the current players turn
def updateTurn(player):
    turnLabel.config(text=f"{player.name}'s turn")

#!!!!!
def updateMoveCount():
    global moveCount, moveUi
    moveCount = int(moveUi.get()) + 1
    moveUi.set(moveCount)
    
#updates the timer using the global variables
def updateTimer():
    global moveTimer, outOfTime, moveVar, timerID

    currentTime = int(moveTimer.get())

    if currentTime > 0:
        moveTimer.set(currentTime - 1)
        timerID = root.after(1000, updateTimer)
    else:
        outOfTime = True
        moveVar.set("Z")

#resets the timer for per turn times
def resetTimer():
    global timerID, moveTimer, outOfTime

    if timerID is not None:
        root.after_cancel(timerID)

    outOfTime = False
    moveTimer.set(countdown)
    timerID = root.after(1000, updateTimer)
    
#resets the timer for per player times
#!!! needs implimentation

#Stops the timer after a move is made while the gui updates
def stopTimer():
    global timerID

    if timerID is not None:
        root.after_cancel(timerID)
        timerID = None

# %% Replay Functions =========================================================

#saves the match history to a json file for future replay and move eval
def saveReplay(playerA, playerB, winner, moveHistory, map):
    dateTime = datetime.datetime.now()
    title = f"{playerA.name} vs {playerB.name} {dateTime.strftime('%Y-%m-%d_%H-%M-%S')}"
    replayData = {
        "Date": dateTime.isoformat(),
        "PlayerA": {"Name": playerA.name, "Type": playerA.type, 
                    "Algorithm": playerA.mode, "Score": playerA.score},
        "PlayerB": {"Name": playerB.name, "Type": playerB.type,
                    "Algorithm": playerB.mode, "Score": playerB.score},
                    "Winner": winner, "Map": map, "Moves": []}
        #!!! Clock type or something like that here, [P ,30], permove 30s, [A, 60], absolute 1m
    
    #saves each turn using the move history list
    for turn, move in enumerate(moveHistory):
        playerMove = {"TurnNumber": turn, "Player": move["Name"], "Move": move["Move"],
                      "Score": move["Score"], "Clock": move["Clock"]}
        replayData["Moves"].append(playerMove)

    # Getting folder path debugged with AI
    folder = os.path.dirname(os.path.abspath(__file__))
    replaysFolder = os.path.join(folder, "Replays")
    os.makedirs(replaysFolder, exist_ok=True)
    filePath = os.path.join(replaysFolder, title + ".json")
    with open(filePath, "w") as f:
        json.dump(replayData, f, indent=4)

#validates the json at least has the required fields
def validateReplay(data):
    requiredFields = ["Date", "PlayerA", "PlayerB", "Map", "Winner", "Moves"]
    if not all(field in data for field in requiredFields):
        return False
    playerFields = ["Name", "Type", "Algorithm"]
    for player in ["PlayerA", "PlayerB"]:
        if not isinstance(data[player], dict):
            return False
        if not all(field in data[player] for field in playerFields):
            return False
    if not isinstance(data["Date"], str):
        return False
    if not isinstance(data["Winner"], str):
        return False
    if not isinstance(data["Moves"], list):
        return False
    return True

#handles the clicking of the upload replay button
def handleReplayInput(retrieveSetup):
    global isReplay
    filePath = askopenfilename()
    if not filePath:
        return
    if not filePath.endswith(".json"):
        messagebox.showerror(title="Wrong File Format",
                message="Error: The file you uploaded is not in JSON format.")
        return

    #Open the file and validates
    with open(filePath, "r") as f:
        data = json.load(f)
    if not validateReplay(data):
        messagebox.showerror(title="Wrong JSON Format",
            message="Error: The file you uploaded is not in the correct JSON" +
            "format for a Hinger replay.")
        return
    
    #setup for conformation message
    nameA = data["PlayerA"]["Name"]
    nameB = data["PlayerB"]["Name"]
    date = data["Date"]
    
    #confirmation message
    confirmInput = messagebox.askquestion(title="Confirm Input",
        message="Replay detected for: " + nameA + " vs " + nameB + " on: " + 
        date + ". Do you wish to watch this replay?")
    if confirmInput == "yes":
        isReplay = True
        retrieveSetup(data)


def updateReplayLog(replayLogFrame, moveHistory, currentMove):
    for widget in replayLogFrame.winfo_children(): #clears the existing log
        widget.destroy()

    #creates headers
    headers = ["Turn", "Player", "Move", "Clock", "Score", "Rating"]
    for col, header in enumerate(headers):
        tk.Label(replayLogFrame, text=header, font=("Arial", 10, "bold"),
            bg="#333333", fg="white", padx=5, pady=5).grid(
                                                row=0, column=col, sticky="ew")
                                        #sticky East West streches horizontally

    #displays the info from moveHistory
    for index, move in enumerate(moveHistory):
        moveValue = move["Move"]
        # !!!!! determine the move's rating/eval, this could be done with ab/minimax
        if moveValue == "TIMEOUT":
            Rating = "Timeout"
        elif "INVALID" in moveValue:
            Rating = "Invalid"
        else:
            Rating = "Valid"

        clock = f"{move['Clock']:.2f}s"
        values = [move["TurnNumber"] + 1, move["Player"], moveValue, clock,
            move["Score"], Rating]

        #!!!!! Hilights the current move  Could adjust flash grid for this...
        if "INVALID" in moveValue:
            bg = "#FADBD8"
        elif moveValue == "TIMEOUT":
            bg = "#E5E5E5"
        elif index == currentMove:
            bg = "#D6EAF8"
        elif index % 2 == 0:
            bg = "#FFFFFF"
        else:
            bg = "#F2F2F2"
        for col, value in enumerate(values):
            tk.Label(replayLogFrame, text=str(value), bg=bg, padx=5, pady=4
                     ).grid(row=index + 1, column=col, sticky="ew")

    #Fixes the columns horizontal display issue
    for col in range(len(headers)):
        replayLogFrame.grid_columnconfigure(col, weight=1)


# %% Player Class =============================================================

#stores each players score, type, coulds tore time when applicable
class Player:
    def __init__(self, name="unknownHuman", agent=None, mode="alphabeta"):
        self.score = 100
        self.agent = agent
        self.mode = mode
        if agent is None:
            self.type = "human"
            self.name = name
        else:
            self.type = "agent"
            self.name = name if name != "unknownHuman" else agent.name

    #used to get the move from the Player, method changes based on agent & mode
    def getMove(self, state):
        updateMoveCount()
        if self.type == "human":
            moveVar.set("")
            resetTimer()
            root.wait_variable(moveVar)
            stopTimer()
            if gameCancelled:
                return None
            return moveVar.get()

        #delay before displaying the agents move
        print("Agent is thinking")
        move = self.agent.next_move(state, self.mode)
        delay = tk.IntVar(root)
        root.after(1000, lambda: delay.set(1)) #!!! may want to toggle off batch agent v agent testing
        root.wait_variable(delay)
        return move


# %% Game Class ===============================================================

#Sores info about the game and handles logic
class Game:
    def __init__(self, state, nameA, nameB, agentA, agentB, modeA="alphabeta",
        modeB="alphabeta", replayMoves=None, replayWinner=None):
        self.state = state
        self.playerA = Player(nameA, agentA, modeA)
        self.playerB = Player(nameB, agentB, modeB)
        self.moveHistory = []
        self.startGrid = copy(state.grid)
        self.replayMoves = replayMoves
        self.replayWinner = replayWinner
        self.replayIndex = -1
        self.replayPlaying = False
        self.replayAfterId = None
        self.replayPlayButton = None

    # %% Game Match Functions =================================================
    #Logic behind actually makeing a move that affects the board and gets saved to moveHistory
    def makeMove(self, currPlayer, move, turnTime):
        #### LEAVE COMMENTED IF NOT ON WINDOWS
        #playSound("move")
        moveInt = ord(move) - 65  #captial letter as input; converted A=65
        cost = len(self.state.checkActiveNeighbours(moveInt))
        regionsBefore = self.state.numRegions()
        self.state.move(move)

        #score calculation
        currPlayer.score -= cost
        if self.state.numRegions() > regionsBefore:
            currPlayer.score += 100
        
        #appends to the moveHistory at time the move is made, for saving
        #!!! could add clock settings for per turn and absolute player timers like chess
        self.moveHistory.append({"Name": currPlayer.name,
                                 "Move": move,
                                 "Score": currPlayer.score,
                                 "Clock": turnTime})
        #check for avalible moves left, returns if no valid moves left (game over)
        if self.state.checkGameOver():
            return True
        return False

#Logic for handeling a whole match
    def match(self):
        global outOfTime
        currPlayer = self.playerA
        gameOver = False
        winner = None
        winnerScore = None

        #function used for invalid moves and timeout to assign winner as not current player, returns their score aswell
        def reverseWinner(currPlayer):
            if currPlayer == self.playerA and self.playerA.type == "human":
                winner = self.playerB.name
                winnerScore = self.playerB.score
            elif currPlayer == self.playerB and self.playerB.type == "human":
                winner = self.playerA.name
                winnerScore = self.playerA.score
            return winner, winnerScore

        #loop while game is running
        while not gameOver:  #Might want to check while not outoftime aswell
            #gets the move the agent wants to make
            turnTime = time.time()
            move = currPlayer.getMove(self.state)
            turnTime = time.time() - turnTime

            #Forfeits the game if either conditions are met and current player is a human
            if gameCancelled:
                winner, winnerScore = reverseWinner(currPlayer)
                break

            if outOfTime:
                self.moveHistory.append({"Name": currPlayer.name,
                                         "Move": "TIMEOUT",
                                         "Score": currPlayer.score,
                                         "Clock": turnTime,})
                winner, winnerScore = reverseWinner(currPlayer)
                #gameOver = True
                break

            #attempts to make the move
            try:
                gameOver = self.makeMove(currPlayer, move, turnTime)
                updateBoard(self.state)
                updateScores(self)
                flashGrid(move)
               
            
            except Exception: #nolonger need the e for debugging
                print("Invalid move; the current player losses\n")
                self.moveHistory.append({"Name": currPlayer.name,
                                         "Move": str(move) + " INVALID",
                                         "Score": currPlayer.score,
                                         "Clock": turnTime})
                flashGrid(move, "red")  #flashes the illegal move
                if (currPlayer == self.playerA):  #could replace with reverseWinner()
                    winner = self.playerB.name
                else:
                    winner = self.playerA.name
                gameOver = True
                break

            #exits if game over
            if gameOver:
                break

            #updates the current player for the start of the next turn
            if currPlayer == self.playerA:
                currPlayer = self.playerB
            else:
                currPlayer = self.playerA
            updateTurn(currPlayer)
        #Game loop has terminated

        #determines the winner, if not already set ie by an invalid move/forfit
        if winner == None:
            if self.playerA.score > self.playerB.score:
                winner = self.playerA.name
                winnerScore = self.playerA.score    
            elif self.playerB.score > self.playerA.score:
                winner = self.playerB.name
                winnerScore = self.playerB.score
            else:
                winnerScore = None
        else:
            winnerScore = None

        #displays the winner
        if winner == None:
            resultLabel.config(text="It's a draw!")
        else:
            resultLabel.config(text=f"The winner is {winner}!")
            #### LEAVE COMMENTED IF NOT ON WINDOWS
            #playSound("victory")
        turnLabel.config(text="GAME OVER")
    
        #disable board after game over but dont delete
        for button in buttons:
            button.config(state="disabled")
        updateScores(self)
        saveReplay(self.playerA, self.playerB, winner, self.moveHistory, self.startGrid)
        return winner, winnerScore

    # %% Game Replay Functions ================================================
    
    def replayInit(self): #setups the replay
        self.replayIndex = -1
        self.replayPlaying = False #start paused
        self.playerA.score = 100 #initial seeding score, will update on play
        self.playerB.score = 100
        self.state = State(copy(self.startGrid)) #create a copy of the state object

        updateBoard(self.state)
        updateScores(self)
        moveUi.set(0)
        updateTurn(self.playerA)
        updateReplayLog(replayLogFrame, self.replayMoves, self.replayIndex)
    
    # Play and pause functions ================================================
    
    #starts/continues automatic playback
    def replayResumePlayback(self):
        if not self.replayPlaying:
            return
        nextIndex = self.replayIndex + 1 #finds said next move
        if nextIndex >= len(self.replayMoves):#returns if no next move
            self.replayPause()
            return
        #delays converting the seconds in json to miliseconds for tkinter
        clock = self.replayMoves[nextIndex]["Clock"]
        delayLength = max(250, int(float(clock) * 1000)) #!!! could change this to be flat
        self.replayAfterId = root.after(delayLength, self.replayExecuteScheduled)        

    #pauses automatic playback
    def replayPause(self):
        self.replayPlaying = False #stops automatic playback
        if self.replayAfterId is not None: #cancels the next move if needed
            root.after_cancel(self.replayAfterId)
            self.replayAfterId = None
        self.replayPlayButton.config(text="Play") #updates button name

    #toggles between play and paused, used whe pressing the button
    def replayToggle(self):
        if self.replayPlaying: #if playing it pauses and returns
            self.replayPause()
            return
        self.replayPlaying = True #else resumes automatic playback
        self.replayPlayButton.config(text="Pause")
        self.replayResumePlayback()
        
    #pauses playback and advances one move, used when hitting next
    def replayNextEvent(self):
        self.replayPause()
        self.replayAdvanceMove()

    #updating state and playback ==============================================
    
    #Displays the end of replay screen
    def replayEndEvent(self):
        self.replayPlaying = False
        if self.replayAfterId is not None:
            root.after_cancel(self.replayAfterId)
            self.replayAfterId = None
        if self.replayWinner is None:
            resultLabel.config(text="It's a draw!")
        else:
            resultLabel.config(text=f"The winner is {self.replayWinner}!")
        turnLabel.config(text="REPLAY FINISHED")
    
    #exeutes the scheduled move for automatic playback
    def replayExecuteScheduled(self):
        self.replayAfterId = None #resets the id
        if not self.replayPlaying:return
        self.replayAdvanceMove() #executes the move
        if self.replayPlaying: #schedules the next one if playing
            self.replayResumePlayback()

    #executes a single replay move without updating the GUI
    def replayExecuteMove(self, index):
        moveData = self.replayMoves[index]
        move = moveData["Move"]
        #identify the player making the move
        if moveData["Player"] == self.playerA.name: currPlayer = self.playerA
        else: currPlayer = self.playerB
        #executes valid moves and skips non executable moves
        if move != "TIMEOUT" and "INVALID" not in move:
            try: self.state.move(move)
            except Exception as e:
                print(f"\nreplay error\nIndex: {index}\nMove: {move}")
                print(f"Player: {moveData['Player']}\nboard: {self.state.grid}")
                print(f"Error: {e}")
                raise
        currPlayer.score = moveData["Score"] #updates to correct score
        return move, currPlayer
    
    #executes the next move with the correct gui updates for automatic play
    def replayAdvanceMove(self):
        nextIndex = self.replayIndex + 1
        if nextIndex >= len(self.replayMoves):
            self.replayEndEvent()
            return
        #finds and updates the players
        move, currPlayer = self.replayExecuteMove(nextIndex)
        updateTurn(currPlayer)
        updateBoard(self.state) #updates the board to reset the prior flash
        if "INVALID" in move: #flashes current move
            flashGrid(move.replace(" INVALID", ""), "red", reset=False)
        elif move != "TIMEOUT":
            flashGrid(move, reset=False)
        self.replayIndex = nextIndex #updates teh index, moveUi, log and scores
        moveUi.set(nextIndex + 1)
        updateScores(self)
        updateReplayLog(replayLogFrame, self.replayMoves, self.replayIndex)
        #triggers the end screen/event when replay is over
        if self.replayIndex == len(self.replayMoves) - 1:
            if self.replayPlaying:
                self.replayPause()
            self.replayEndEvent()
    
    #Fakes going back a move by reloading the state and moving forwards
    def replayPreviousMove(self): # !!! does not show correct grid flahs and have to hit prev twice
        self.replayPause()
        #finds prior move without trying to find move -2,
        targetIndex = max(-1, self.replayIndex - 1)
        #reset the board and scores
        self.state = State(copy(self.startGrid))
        self.playerA.score = 100
        self.playerB.score = 100
        #replays up to target position
        for index in range(targetIndex):
            self.replayExecuteMove(index)
        #set index to the move before the target
        self.replayIndex = targetIndex - 1
        resultLabel.config(text="") #clear previous result
        #execute the final move to target normally, including GUI updates
        if targetIndex >=0: self.replayAdvanceMove()
        else: #allows resetting boardstate after hitting play/prev/next
            self.replayIndex = -1 #else it attempts to execute last value in list
            updateTurn(self.playerA)
            updateBoard(self.state)
            updateScores(self)
            updateReplayLog(replayLogFrame, self.replayMoves, -1)


# %% Gameplay Setup ===========================================================

# board generation
def initState(method="Map A"):
    state = State([1,1,0,0,1, #!!! Tmp, impliment better board options 
                   1,1,0,0,0,
                   0,0,1,1,1,
                   0,0,0,1,1,
                   0,0,0,0,1])

    if method =="Map B":
        state = State([1,1,0,1,1,
                       1,1,0,0,0,
                       1,0,1,1,1,
                       0,1,0,1,0,
                       1,1,0,1,1])

    if method =="Full Map":
        state = State([1,1,1,1,1,
                       1,1,1,1,1,
                       1,1,1,1,1,
                       1,1,1,1,1,
                       1,1,1,1,1])
        
    if method == "Noise":
        noiseMap = []
        cells = 25
        minimumActiveCells = random.randint(8, 25)
        for i in range(minimumActiveCells):
            noiseMap.append(1)
        for x in range(cells - minimumActiveCells):
            noiseMap.append(0)
        random.shuffle(noiseMap)
        state = State(noiseMap)
    return state


#has built in setup screen
def playSetup(root):
    setupData = None  #tkinter needs this accessable
    players = {}

    tk.Label(root, text="HINGER", font=("Arial", 28, "bold")).pack(pady=10)

    def retrieveSetup(replayData=None):
        global isReplay
        nonlocal setupData  #uses this to bypass tinkter restrictions

        agentA = None  #Human
        agentB = None
        if players[1]["type"].get() == "Agent":
            agentA = Agent(["minimax", "alphabeta", "montecarlo"])
        if players[2]["type"].get() == "Agent":
            agentB = Agent(["minimax", "alphabeta", "montecarlo"])

        modeA = players[1]["algorithm"].get()
        modeB = players[2]["algorithm"].get()

        nameA = players[1]["name"].get()
        nameB = players[2]["name"].get()

        generationMethod = generation.get()
        state = initState(generationMethod)

        if not isReplay:
            setupData = (state, nameA, nameB, agentA, agentB, 
                                    modeA, modeB, None, None)
        else:
            state = State(replayData["Map"])
            setupData = (state, replayData["PlayerA"]["Name"], 
                        replayData["PlayerB"]["Name"], None, None, 
                        replayData["PlayerA"]["Algorithm"],
                        replayData["PlayerB"]["Algorithm"], replayData["Moves"],
                        replayData["Winner"])
        root.quit()

    for eachPlayer in range(2):
        playerNum = eachPlayer + 1

        #player 1/2 header
        tk.Label(root, text=f"Player {playerNum}", font=("Arial", 12, "bold")).pack(pady=(10, 5))

        #name input field
        playerName = tk.Entry(root)
        playerName.insert(0, f"Name{playerNum}")
        playerName.pack(pady=5)

        #Type dropdown
        playerType = ttk.Combobox(root, values=["Human", "Agent"], state="readonly")
        playerType.set("Human")
        playerType.pack(pady=5)

        #algo dropdown
        #algorithm = ttk.Combobox(root, values=["alphabeta", "minimax", "montecarlo"], state="readonly")
        #algorithm.set("alphabeta")
        #algorithm.pack(pady=5)

        if playerType != "Human":
            algorithm = ttk.Combobox(root, values=["alphabeta", "minimax", "montecarlo"], state="readonly")
            algorithm.set("alphabeta")
            algorithm.pack(pady=5)
            #stores widget data to be got later
            players[playerNum] = { "type": playerType, "name": playerName, "algorithm": algorithm} 
        else:
            #stores widget data to be got later
            players[playerNum] = {"type": playerType, "name": playerName, "algorithm": None}

    tk.Label(root, text="Board Generation", font=("Arial", 12, "bold")).pack(pady=(10, 5))

    #map dropdown
    generation = ttk.Combobox(root, values=["Map A", "Map B", "Full Map", "Noise"], state="readonly")
    generation.set("Map A")
    generation.pack(pady=5)
    tk.Button(root, text="Start Game", command=retrieveSetup).pack(pady=20)
    tk.Button(root, text="Upload Replay", command=lambda: handleReplayInput(retrieveSetup)).pack(pady=10)

    root.mainloop()
    return setupData


# %% ==========================================================================
# def play(state, agentA, agentB):
#     game = Game(state, agentA, agentB)
#     return game.match()
# %% ==========================================================================


# !!!!! TEST THIS #play function as defined in spec using GUI
def play(state, agentA, agentB):
    global root, game, playerALabel, playerBLabel, turnLabel, resultLabel, moveTimer

    root = tk.Tk()
    root.title("Hinger")
    if isReplay:
        root.geometry("1100x700")
    else:
        root.geometry("600x700")
    #gui settings
    tk.Label(root, text="HINGER", font=("Arial", 28, "bold")).pack(pady=10)

    playerALabel = tk.Label(root, font=("Arial", 14, "bold"))
    playerALabel.pack()

    playerBLabel = tk.Label(root, font=("Arial", 14, "bold"))
    playerBLabel.pack()

    turnLabel = tk.Label(root, font=("Arial", 14))
    turnLabel.pack(pady=10)

    resultLabel = tk.Label(root, font=("Arial", 18, "bold"), fg="green")
    resultLabel.pack(pady=10)

    #create game
    game = Game(state, "Player A", "Player B", agentA, agentB)

    #create board
    stateGUI(state)

    updateScores(game)
    updateTurn(game.playerA)

    #start game and store result
    result = game.match()

    root.mainloop()

    return result


def destroyWindow(event=None, closeWindow=False):
    global setupCancelled, gameCancelled

    setupCancelled = True
    gameCancelled = True

    if closeWindow:
        root.destroy()
        os._exit(0)

    if moveVar is not None:
        moveVar.set("Z")
    else:
        root.quit()


def setupAndPlay():
    global root, playerALabel, playerBLabel, resultLabel, turnLabel, game, setupCancelled, moveTimer, moveUi
    #main
    if __name__ == "__main__":

        setupCancelled = False

        root = tk.Tk()
        root.title("Hinger")
        root.geometry("600x700")
        moveTimer = tk.StringVar(root, value=countdown)
        moveUi = tk.StringVar(root, value=moveCount)
        root.bind("<Escape>", destroyWindow)
        #ends whole process if x button pressed
        root.protocol("WM_DELETE_WINDOW", lambda: destroyWindow(closeWindow=True))
        setupData = playSetup(root)

        if setupCancelled:
            return

        if setupData is not None:
            state, nameA, nameB, agentA, agentB, modeA, modeB, moves, winner = setupData

            #remove setup screen
            for widget in root.winfo_children():
                widget.destroy()

            #Configure replay/game window
            if isReplay:
                root.geometry("1200x750")
            else:
                root.geometry("600x700")

            root.update_idletasks()

            root.title("Hinger")

            #player information
            tk.Label(root, text="HINGER", font=("Arial", 24, "bold")).pack(pady=(5, 2))

            timer = tk.Label(root, textvariable=moveTimer, font=("Arial", 28, "bold"))
            headerFrame = tk.Frame(root)
            headerFrame.pack(fill="x", padx=20, pady=10)

            totalMoves = tk.Label(headerFrame, text="Turn:", font=("Arial", 18, "bold"))
            totalMoves.pack(side="left")

            moveCounter = tk.Label(headerFrame, textvariable=moveUi, font=("Arial", 18, "bold"))
            moveCounter.pack(side="left", padx=5)

            timer = tk.Label(headerFrame, textvariable=moveTimer, font=("Arial", 18, "bold"))
            timer.pack(side="right")

            playerALabel = tk.Label(root, font=("Arial", 14, "bold"))
            playerALabel.pack(pady=1)

            playerBLabel = tk.Label(root, font=("Arial", 14, "bold"))
            playerBLabel.pack(pady=1)

            turnLabel = tk.Label(root, font=("Arial", 14))
            turnLabel.pack(pady=(3, 5))

            resultLabel = tk.Label(root, font=("Arial", 18, "bold"), fg="green")
            resultLabel.pack(pady=(3, 5))

            #create game
            game = Game(state, nameA, nameB, agentA, agentB, modeA, modeB, moves, winner)

            #create board once
            stateGUI(state)

            updateScores(game)
            updateTurn(game.playerA)

            if moves is not None:
                game.replayInit()
            else:
                game.match()

            #keeps window open
            root.mainloop()

        else:
            root.destroy()


# %% ==========================================================================

#!!! pressing esc on setup crashes

# test cases #!!! Add more test cases

def test1():
    state = State([1,1,0,0,1,
                   1,0,0,0,0,
                   0,0,1,0,1,
                   0,0,0,1,0,
                   0,0,0,0,1])
    agentA = Agent(["minimax", "alphabeta", "montecarlo"])
    agentB = Agent(["minimax", "alphabeta", "montecarlo"])
    print(f"\n\n\nThis is the result of test1: \n{play(state, agentA, agentB)}\n\n\n")


def test2():
      state = State([1,1,0,1,1,
                     1,1,0,1,0,
                     0,1,0,1,1,
                     0,0,0,1,1,
                     1,1,1,0,1])
      agentA = None
      agentB = None
      print(f"\n\n\nThis is the result of test2: \n{play(state, agentA, agentB)}\n\n\n")
      
def testing():
    test1()
    test2()

if __name__ == "__main__":
    setupAndPlay()
    #testing()
