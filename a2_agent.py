#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes an Agent class for Task 1

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   02/11/2026

"""

from copy import copy
from a1_state import State

class Agent:
    def __init__(self, modes, name="B08"):
        self.name = name
        self.modes = modes

        if (len(modes) == 0):
            raise Exception("Invalid input: Agent must have at least one mode")

        if not("minimax" in modes and "alphabeta" in modes):
            raise Exception("Invalid input: Agent must at least have the two following modes: minimax, alphabeta")

    def __str__(self):
        return "Agent: " + self.name + "\nModes: " + str(self.modes)

    def evaluate(self, maxScore, minScore):
        """
        Return a score for how many points MAX is ahead of MIN.
        """
        return maxScore - minScore

    def minimax(self, state, maxScore, minScore, maximisingPlayer):
        """
        Implements the minimax algorithm to return the best achievable evaluation score, 
        by recursively exploring all possible moves until the game reaches a terminal state.
        MAX aims to maximise the final score difference, whilst MIN aims to minimise it, as 
        this reflects their advantage over one another.
        """

        def getDifference(originalGrid, newGrid):
            """
            Get the index of the cell that changed between the original and new grids.
            """
            diffs = []
            for a,b in zip(originalGrid, newGrid):
                diffs.append(a - b)

            return diffs.index(1) if 1 in diffs else None

        if state.checkGameOver():
            return self.evaluate(maxScore, minScore)

        # Maximising Player (AI)
        if maximisingPlayer:
            bestScore = float('-inf')

            for move in state.successors():
                # Calculate MAX's new score based on the move made and potential hinger bonus
                isHinger = move.numRegions() > state.numRegions()
                bonus = 100 if isHinger else 0 # Added score of 100 if the move is a hinger cell, defined by if the number of regions has increased after the move
                moveIndex = getDifference(state.grid, move.grid) # Get index of cell that was changed in the move
                newMaxScore = maxScore + bonus - len(state.checkActiveNeighbours(moveIndex)) # Subtract count of adjacent cells to current move made

                # Update MAX's score based on the move made
                score = self.minimax(move, newMaxScore, minScore, False)
                bestScore = max(score, bestScore)
            return bestScore
        # Minimising Player (Human)
        else:
            bestScore = float('inf')

            for move in state.successors():
                # Calculate MIN's move cost and hinger bonus
                isHinger = move.numRegions() > state.numRegions()
                bonus = 100 if isHinger else 0 # Added score of 100 if the move is a hinger cell, defined by if the number of regions has increased after the move
                moveIndex = getDifference(state.grid, move.grid) # Get index of cell that was changed in the move
                newMinScore = minScore + bonus - len(state.checkActiveNeighbours(moveIndex)) # Subtract count of adjacent cells to current move made

                # Update MIN's score based on the move made
                score = self.minimax(move, maxScore, newMinScore, True)
                bestScore = min(score, bestScore)
            return bestScore

    def getMoveMinimax(self, state, maxScore=0, minScore=0, maximisingPlayer=True):
        """
        Returns the best move for the current player using the minimax algorithm.
        Defaults of maxScore and minScore are set to 0, as it only matters what the difference between the two scores is, 
        and not their actual values. Scores prior to finding next best move not important, as the best move is targeting the hinger cell.
        """
        bestMove = None

        if maximisingPlayer:
            bestScore = float('-inf')
        else:
            bestScore = float('inf')

        for index, cellContent in enumerate(state.grid):
            if cellContent == 1:
                moveLetter = chr(index + 97)
                newState = State(copy(state.grid))
                newState.move(moveLetter)

                isHinger = newState.numRegions() > state.numRegions()
                bonus = 100 if isHinger else 0

                if maximisingPlayer:
                    newMaxScore = maxScore + bonus - len(state.checkActiveNeighbours(index))
                    score = self.minimax(newState, newMaxScore, minScore, False)
                    if score > bestScore:
                        bestScore = score
                        bestMove = moveLetter
                else:
                    newMinScore = minScore + bonus - len(state.checkActiveNeighbours(index))
                    score = self.minimax(newState, maxScore, newMinScore, True)
                    if score < bestScore:
                        bestScore = score
                        bestMove = moveLetter

        if bestMove is not None:
            return bestMove.upper()
        else:
            return None

    def next_move(self, state, mode="minimax"):
        """
        Returns the best move for the current player using the specified strategy 
        (default is minimax, better alternative should replace later, like alphabeta).
        """

        if mode not in self.modes:
            raise Exception("Invalid input: Agent does not have the specified mode")

        if mode == "minimax":
            return self.getMoveMinimax(state)

    @staticmethod
    def tester():
        # Test str method
        agent = Agent(["minimax", "alphabeta"])
        print(agent)


        # Test lack of modes (should raise exception)
        try:
            agent = Agent([])
        except Exception as e:
            print(e)

        # Test lack of modes (should raise exception)
        try:
            agent = Agent(["minimax"])
        except Exception as e:
            print(e)

        # Test lack of modes (should raise exception)
        try:
            agent = Agent(["alphabeta"])
        except Exception as e:
            print(e)


        """
        Test minimax function on last possible move scenarios, with only one active cell left in grid, and mixed starting players (MAX and MIN).
        Should return 0 (no advantage) for both players, as there is only one possible move left, and no adjacent cells to the last active cell to cause a cost.
        """
        testStateOneActiveCell = State([0,0,0,0,0,
                           0,0,0,0,0,
                           0,0,1,0,0,
                           0,0,0,0,0,
                           0,0,0,0,0])
        if agent.minimax(testStateOneActiveCell, 0, 0, True) == 0:
            print("Test passed: Minimax correctly returned 0 for a state with equal starting scores and one possible move left (last active cell), starting with MAX.")
        else:
            raise Exception("Test failed: Minimax did not return 0 for a state with equal starting scores and one possible move left (last active cell), starting with MAX.")

        if agent.minimax(testStateOneActiveCell, 0, 0, False) == 0:
            print("Test passed: Minimax correctly returned 0 for a state with equal starting scores and one possible move left (last active cell), starting with MIN.")
        else:
            raise Exception("Test failed: Minimax did not return 0 for a state with equal starting scores and one possible move left (last active cell), starting with MIN.")


        """
        A simple test case, with equal starting scores and 1 hinger cell present at position G, to test if minimax correctly 
        identifies and uses the hinger cell when starting with equal starting scores. Expected evaluation scores are 98 (as 2 adjacent 
        cells cost 2, and bonus is 100, 0+(100-2)=98) for MAX and -98 (as 2 adjacent cells cost 2, and bonus is 100, 0-(100-2)=-98) for MIN for 
        if the hinger cell is targeted, as the hinger cell is worth 100 points, and the move made is worth -1 point.
        Should also return letter 'G' when getMoveMinimax is called, as this is the hinger cell in the grid.
        """
        testStateHinger = State([0,0,0,0,0,
                                 1,1,1,0,0,
                                 0,0,0,0,0,
                                 0,0,0,0,0,
                                 0,0,0,0,0]) # Simple hinger test case, where hinger is at position G.
        if agent.minimax(testStateHinger, 0, 0, True) == 98:
            print("Test passed: Minimax correctly returned 98 for a state with equal starting scores, targeting the hinger (position G), starting with MAX.")
        else:
            raise Exception("Test failed: Minimax did not return 98 for a state with equal starting scores, targeting the hinger (position G), starting with MAX.")

        # Minimax should return an evaluation score of -98 (advantage for MIN) for a simple hinger game test state where MAX and MIN have equal starting scores, starting with MIN
        if agent.minimax(testStateHinger, 0, 0, False) == -98:
            print("Test passed: Minimax correctly returned -98 for a state with equal starting scores, targeting the hinger (position G), starting with MIN.")
        else:
            raise Exception("Test failed: Minimax did not return -98 for a state with equal starting scores, targeting the hinger (position G), starting with MIN.")

        # next_move should return letter "G" for a simple hinger game test state where MAX and MIN have equal starting scores, starting with MAX
        if agent.next_move(testStateHinger) == 'G':
            print("Test passed: getMove correctly returned 'G' for a state with equal starting scores, targeting the hinger (position G), starting with MAX.")
        else:
            raise Exception("Test failed: getMove did not return 'G' for a state with equal starting scores, targeting the hinger (position G), starting with MAX.")


        """
        Minimax should return an evaluation score of 0 for both MAX and MIN, as there is no hinger cell present in the grid, and both players have equal starting scores. 
        Both players would lose a point for making a move, so score difference would remain at 0.
        """
        testStateNoHinger = State([0,0,0,0,0,
                                    1,0,1,0,0,
                                    0,0,0,0,0,
                                    0,0,0,0,0,
                                    0,0,0,0,0]) # Simple test case.
        if agent.minimax(testStateNoHinger, 0, 0, True) != 0 or agent.minimax(testStateNoHinger, 0, 0, False) != 0:
            raise Exception("Test failed: Minimax did not return 0 for both players for a state with equal starting scores, where there is no hinger cell present.")
        else:
            print("Test passed: Minimax correctly returned 0 for both players for a state with equal starting scores, where there is no hinger cell present.")


# Ensures tester does not run on importing Agent        
if (__name__ == "__main__"):            
    Agent.tester()
