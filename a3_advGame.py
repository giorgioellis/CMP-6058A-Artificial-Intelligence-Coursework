# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes the advanced game class for Task 2 Q9

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   24/11/2026

"""

# =============================================================================
#general and GUI-related imports
import tkinter as tk
from tkinter import ttk
from tkinter.filedialog import askopenfilename
from tkinter import messagebox
import os
import shutil
import random
import winsound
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
#project file-related imports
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

#GUI variables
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
countdown = "30"
moveUi = None
moveCount = "0"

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

# =============================================================================

#GUI functions
def stateGUI(state):
    global buttons, moveVar
    
    moveVar = tk.StringVar(root)
    buttons = []

    boardFrame = tk.Frame(root)
    boardFrame.pack(pady=20)
    fileButton = tk.Button(root, text="Input Move Via ASL", width=15, height=2, font=("Arial", 12, "bold"), relief="flat", bd=0, bg="light grey", activebackground="blue", command=handleASLInput)
    fileButton.place(x=225, y=625)
    for i in range(25):
        button = tk.Button(boardFrame, text=chr(i + 65), width=8, height=3,
            font=("Arial", 12, "bold"), relief="flat", bd=0, 
            activebackground="blue", command=lambda x=i: detectPress(x))

        button.grid(row=i // 5,column=i % 5, padx=2,pady=2)
        buttons.append(button)

    updateBoard(state)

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
    #detects a button press and returns its letter through moveVar
    moveVar.set(chr(move + 65))


def flashGrid(move, color="blue"): #flashes the given frid position the color
    index = ord(move.upper()) - 65

    #Exits function if move Z is called (through exiting the game)
    if (index == 25):
        return
    
    buttons[index].config(bg=color, fg="white")
    root.update_idletasks()
    root.after(400, lambda: updateBoard(game.state))

def playSound(sound):
    if sound == "move":
        winsound.PlaySound("Sound_Effects/Move.wav", winsound.SND_FILENAME | winsound.SND_ASYNC)
    if sound == "victory":
        winsound.PlaySound("Sound_Effects/Victory.wav", winsound.SND_FILENAME | winsound.SND_ASYNC)

def updateBoard(state):
    for i in range(25):
        if state.grid[i] == 1:
            buttons[i].config(state="normal", bg="#4CAF50", fg="white")
        else:
            buttons[i].config(state="normal", bg="#777777", fg="white")
    root.update_idletasks()

def updateScores(game):
    playerALabel.config(text=f"{game.playerA.name}: {game.playerA.score}")
    playerBLabel.config(text=f"{game.playerB.name}: {game.playerB.score}")
    root.update()


def updateTurn(player):
    #displays whose turn it is
    turnLabel.config(text=f"{player.name}'s turn")

def updateTimer():
        global moveTimer, outOfTime, moveVar, timerID

        currentTime = int(moveTimer.get())

        if currentTime > 0:
            moveTimer.set(currentTime - 1)
            timerID = root.after(1000, updateTimer)
        else:
            outOfTime = True
            moveVar.set("Z")

def updateMoveCount():
    global moveCount, moveUi
    moveCount = int(moveUi.get()) + 1
    moveUi.set(moveCount)

def resetTimer():
    global timerID, moveTimer, outOfTime

    if timerID is not None:
        root.after_cancel(timerID)

    outOfTime = False
    moveTimer.set(countdown)
    timerID = root.after(1000, updateTimer) 

def stopTimer():
    global timerID

    if timerID is not None:
        root.after_cancel(timerID)
        timerID = None

def saveReplay(playerA, playerB, winner, moveHistory, map):
    dateTime = datetime.datetime.now()
    title = f"{playerA.name} vs {playerB.name} {dateTime.strftime('%Y-%m-%d_%H-%M-%S')}"
    replayData = { 
        "Date": dateTime.isoformat(),
        "PlayerA": {
            "Name": playerA.name,
            "Type": playerA.type,
            "Algorithm": playerA.mode,
            "Score": playerA.score
        },
        "PlayerB": {
            "Name": playerB.name,
            "Type": playerB.type,
            "Algorithm": playerB.mode,
            "Score": playerB.score
        },
        "Winner": winner,
        "Map": map,
        "Moves": []
    }
    for turn, move in enumerate(moveHistory):
        playerMove = {
            "TurnNumber": turn,
            "Player": move["Name"],
            "Move": move["Move"],
            "Score": move["Score"]
        }
        replayData["Moves"].append(playerMove)
    # Getting folder path debugged with AI    
    folder = os.path.dirname(os.path.abspath(__file__))
    replaysFolder = os.path.join(folder, "Replays")
    os.makedirs(replaysFolder, exist_ok=True)
    filePath = os.path.join(replaysFolder, title + ".json")
    with open(filePath, "w") as f:
        json.dump(replayData, f, indent=4)

def handleReplayInput(retrieveSetup):
    global isReplay
    filePath = askopenfilename()
    if not filePath:
        return
    if not filePath.endswith(".json"):
        messagebox.showerror(title="Wrong File Format", message="Error: The file you uploaded is not in JSON format.")
        return
    with open(filePath, "r") as f:
        data = json.load(f)
    if not validateReplay(data):
        messagebox.showerror(title="Wrong JSON Format", message="Error: The file you uploaded is not in the correct JSON format for a Hinger replay.")
        return
    nameA = data["PlayerA"]["Name"]
    nameB = data["PlayerB"]["Name"]
    date = data["Date"]
    confirmInput = messagebox.askquestion(title="Confirm Input", message="Replay detected for: " + nameA + " vs " + nameB + " on: " + date + ". Do you wish to watch this replay?")
    if confirmInput == "yes":
        isReplay = True
        retrieveSetup(data)

def validateReplay(data):
    requiredKeys = ["Date", "PlayerA", "PlayerB", "Map", "Winner", "Moves"]
    if not all(key in data for key in requiredKeys):
        return False
    playerKeys = ["Name", "Type", "Algorithm"]
    for player in ["PlayerA", "PlayerB"]:
        if not isinstance(data[player], dict):
            return False
        if not all(key in data[player] for key in playerKeys):
            return False
    if not isinstance(data["Date"], str):
        return False
    if not isinstance(data["Winner"], str):
        return False
    if not isinstance(data["Moves"], list):
        return False

    return True

# =============================================================================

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

    #!!!Impliment modes? make model use specific algorithm(s), current implimentation in agent is scuffed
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
    
        #delay befro displaying the agents move
        print("Agent is thinking")
        move = self.agent.next_move(state, self.mode)
        delay = tk.IntVar(root)
        root.after(1000, lambda: delay.set(1))
        root.wait_variable(delay)
        
        return move

# =============================================================================

class Game:
    def __init__(self, state, nameA, nameB, agentA, agentB, modeA="alphabeta", modeB="alphabeta", replayMoves=None, replayWinner=None):
        self.state = state
        self.playerA = Player(nameA, agentA, modeA)
        self.playerB = Player(nameB, agentB, modeB)
        self.moveHistory = []
        self.map = copy(state.grid)
        self.replayMoves = replayMoves
        self.replayWinner = replayWinner
    
    #Logic behind calling state.move
    def makeMove(self, currPlayer, move):
        playSound("move")
        moveInt = ord(move) - 65 #captial letter as input; converted A=65
        cost = len(self.state.checkActiveNeighbours(moveInt))
        regionsBefore = self.state.numRegions()

        self.state.move(move)
        
        #score calculation
        currPlayer.score -= cost
        if self.state.numRegions() > regionsBefore:
            currPlayer.score += 100

        self.moveHistory.append({ "Name" : currPlayer.name,
                                  "Move" : move,
                                  "Score": currPlayer.score})

        #check for avalible moves left
        if self.state.checkGameOver():
            return True
        return False

    def match(self):
        global outOfTime
        currPlayer = self.playerA
        gameOver = False
        winner = None
        winnerScore = None

        def assignWinner(currPlayer):
            if currPlayer == self.playerA and self.playerA.type == "human":
                winner = self.playerB.name
                winnerScore = self.playerB.score
            elif currPlayer == self.playerB and self.playerB.type == "human":
                winner = self.playerA.name
                winnerScore = self.playerA.score
            return winner, winnerScore

                

        while not gameOver:
            #gets the move the agent wants to make
            move = currPlayer.getMove(self.state)

            # Forfeits the game if escape key pressed and current player is a human
            if gameCancelled or outOfTime:
                winner, winnerScore = assignWinner(currPlayer)
                break

            try: #trys to make a move, if invalid will raise exception
                gameOver = self.makeMove(currPlayer, move)
                updateBoard(self.state)
                updateScores(self)
                flashGrid(move)
               
            
            except Exception: #if an invalid move is made
                print("Invalid move; the current player losses\n")
                flashGrid(move, "red") #flash the illegal move
                if currPlayer == self.playerA: #sets non current player to winner
                    winner = self.playerB.name
                else:
                    winner = self.playerA.name
                gameOver = True
                break

            #exits if game over
            if gameOver:
                break

            #update current player
            if currPlayer == self.playerA:
                currPlayer = self.playerB
            else:
                currPlayer = self.playerA
            updateTurn(currPlayer)

        #determines the winner
        if winner == None:
            if self.playerA.score > self.playerB.score:
                winner = self.playerA.name
                winnerScore = self.playerA.score
    
            elif self.playerB.score > self.playerA.score:
                winner = self.playerB.name
                winnerScore = self.playerB.score
    
            else: winnerScore = None
        else: winnerScore = None
    
        #display the winner
        if winner == None: resultLabel.config(text="It's a draw!")
        else: 
            resultLabel.config(text=f"The winner is {winner}!")
            playSound("victory")
        turnLabel.config(text="GAME OVER")
    
        #disable board after game over
        for button in buttons:
            button.config(state="disabled")
        updateScores(self)
        root.after(2000, root.destroy)
        saveReplay(self.playerA, self.playerB, winner, self.moveHistory, self.map)
        return winner, winnerScore

    def playReplay(self):
        for moveData in self.replayMoves:
            move = moveData["Move"]

            if moveData["Player"] == self.playerA.name:
                currPlayer = self.playerA
            else:
                currPlayer = self.playerB
            updateTurn(currPlayer)

            delay = tk.BooleanVar(root)
            root.after(1000, delay.set, True)
            root.wait_variable(delay)

            self.state.move(move)
            currPlayer.score = moveData["Score"]

            moveUi.set(moveData["TurnNumber"] + 1)
            playSound("move")
            updateBoard(self.state)
            updateScores(self)
            flashGrid(move)

        winner = self.replayWinner
        playSound("victory")
        if winner is None:
            resultLabel.config(text="It's a draw!")
        else:
            resultLabel.config(text=f"The winner is {winner}!")
        turnLabel.config(text="REPLAY FINISHED")
        for button in buttons:
            button.config(state="disabled")
        root.after(2000, root.destroy)

# =============================================================================

#board generation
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
        
    if method =="Noise":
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
    setupData = None #trap card
    players = {}
    
    tk.Label(root, text="HINGER", font=("Arial", 28, "bold")).pack(pady=15)
    
    def retrieveSetup(replayData=None):
        global isReplay
        nonlocal setupData #trap card - uses the shared variable to bypass tinkter
        
        agentA = None #Human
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
            setupData = state, nameA, nameB, agentA, agentB, modeA, modeB, None, None
        else:
            state = State(replayData["Map"])
            setupData = state, replayData["PlayerA"]["Name"], replayData["PlayerB"]["Name"], None, None, replayData["PlayerA"]["Algorithm"], replayData["PlayerB"]["Algorithm"], replayData["Moves"], replayData["Winner"]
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
        # algorithm = ttk.Combobox(root, values=["alphabeta", "minimax", "montecarlo"], state="readonly")
        # algorithm.set("alphabeta")
        # algorithm.pack(pady=5)

        if playerType != "Human":
            algorithm = ttk.Combobox(root, values=["alphabeta", "minimax", "montecarlo"], state="readonly")
            algorithm.set("alphabeta")
            algorithm.pack(pady=5)
            #stores widget data to be got later
            players[playerNum] = { "type": playerType, "name": playerName, "algorithm": algorithm}   
        else:
            #stores widget data to be got later
            players[playerNum] = { "type": playerType, "name": playerName, "algorithm": None} 
        
    tk.Label(root, text="Board Generation", font=("Arial", 12, "bold")).pack(pady=(10, 5))
    
    #map dropdown
    generation = ttk.Combobox(root, values=["Map A", "Map B", "Full Map", "Noise"], state="readonly")
    generation.set("Map A")
    generation.pack(pady=5)
    
    tk.Button(root, text="Start Game", command=retrieveSetup).pack(pady=20)

    tk.Button(root, text="Upload Replay", command=lambda: handleReplayInput(retrieveSetup)).pack(pady=10)
        
    root.mainloop()
    return setupData


# =============================================================================
# def play(state, agentA, agentB):
#     game = Game(state, agentA, agentB)
#     return game.match()
# =============================================================================

# #play function as defined in spec using GUI
def play(state, agentA, agentB):
    global root, game, playerALabel, playerBLabel, turnLabel, resultLabel, moveTimer

    root = tk.Tk()
    root.title("Hinger")
    root.geometry("600x700")
    #gui settings
    tk.Label(root, text="HINGER", font=("Arial", 28, "bold")).pack(pady=10) #!!!standardise settings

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
        # Ends whole process if x button pressed
        root.protocol("WM_DELETE_WINDOW", lambda: destroyWindow(closeWindow=True))
        setupData = playSetup(root)

        if setupCancelled:
            return
    
        if setupData is not None:
            state, nameA, nameB, agentA, agentB, modeA, modeB, moves, winner = setupData
    
            #remove setup screen
            for widget in root.winfo_children():
                widget.destroy()
    
            root.title("Hinger")
    
            #player information
            tk.Label(root, text="HINGER", font=("Arial", 28, "bold")).pack(pady=10) #!!!standardise settings

            timer = tk.Label(root, textvariable=moveTimer, font=("Arial", 28, "bold"))
            timer.place(x=500, y=70)

            totalMoves = tk.Label(root, text="Turn:", font=("Arial", 28, "bold"))
            totalMoves.place(x=40, y=70)
            moveCounter = tk.Label(root, textvariable=moveUi, font=("Arial", 28, "bold"))
            moveCounter.place(x=140, y=70)

            playerALabel = tk.Label(root, font=("Arial", 14, "bold"))
            playerALabel.pack()
    
            playerBLabel = tk.Label(root, font=("Arial", 14, "bold"))
            playerBLabel.pack()
    
            turnLabel = tk.Label(root, font=("Arial", 14))
            turnLabel.pack(pady=10)
    
            resultLabel = tk.Label(root, font=("Arial", 18, "bold"), fg="green")
            resultLabel.pack(pady=10)
    
            #create game
            game = Game(state, nameA, nameB, agentA, agentB, modeA, modeB, moves, winner)
    
            #create board once
            stateGUI(state)
    
            updateScores(game)
            updateTurn(game.playerA)
    
            if moves is not None:
                game.playReplay()
            else:
                game.match()

            #keeps window open 
            root.mainloop()
    
        else:
            root.destroy()





# =============================================================================

# =============================================================================
# #single game
# if __name__ == "__main__":
#     setupAndPlay()
# =============================================================================




#test cases #!!! Add more test cases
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
  


if __name__ == "__main__":
    setupAndPlay()
    #test1()
    #test2()
