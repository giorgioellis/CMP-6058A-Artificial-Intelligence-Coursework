#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes an Agent class for Task 1

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   02/11/2026

"""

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
        if state.checkGameOver():
            return self.evaluate(maxScore, minScore)

        # Maximising Player (AI)
        if maximisingPlayer:
            bestScore = float('-inf')

            for move in state.successors():
                # Calculate MAX's new score based on the move made and potential hinger bonus
                isHinger = move.numRegions() > state.numRegions()
                bonus = 100 if isHinger else 0 # Added score of 100 if the move is a hinger cell, defined by if the number of regions has increased after the move
                newMaxScore = maxScore + bonus - 1 # Subtract 1 for the move made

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
                newMinScore = minScore + bonus - 1 # Subtract 1 for the move made

                # Update MIN's score based on the move made
                score = self.minimax(move, maxScore, newMinScore, True)
                bestScore = min(score, bestScore)
            return bestScore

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
        Test minimax function on last possible move scenarios, with only one active cell left in grid, and mixed scores for MAX and MIN and mixed starting players (MAX and MIN).
        """
        # Minimax should return an evaluation score of -1 (advantage for MIN) for a game over state with equal scores, where there is only one possible move, as starts with MAX
        testStateLastMove = State([0,0,0,0,0,
                           0,0,0,0,0,
                           0,0,1,0,0,
                           0,0,0,0,0,
                           0,0,0,0,0])
        if agent.minimax(testStateLastMove, 100, 100, True) == -1:
            print("Test passed: Minimax correctly returned -1 for a state with equal scores and one possible move left (last active cell), starting with MAX.")
        else:
            raise Exception("Test failed: Minimax did not return -1 for a state with equal scores and one possible move left (last active cell), starting with MAX.")

        # Minimax should return an evaluation score of 1 (advantage for MAX) for a game over state with equal scores, where there is only one possible move, as starts with MIN
        if agent.minimax(testStateLastMove, 100, 100, False) == 1:
            print("Test passed: Minimax correctly returned 1 for a state with equal scores and one possible move left (last active cell), starting with MIN.")
        else:
            raise Exception("Test failed: Minimax did not return 1 for a state with equal scores and one possible move left (last active cell), starting with MIN.")

        # Minimax should return an evaluation score of -51 (advantage for MIN) for a game where MIN is ahead by 50 points, where there is only one possible move, starting with MAX
        if agent.minimax(testStateLastMove, 50, 100, True) == -51:
            print("Test passed: Minimax correctly returned -51 for a state with unequal scores (MAX: 50, MIN: 100) and one possible move left (last active cell), starting with MAX.")
        else:
            raise Exception("Test failed: Minimax did not return -51 for a state with unequal scores (MAX: 50, MIN: 100) and one possible move left (last active cell), starting with MAX.")

        # Minimax should return an evaluation score of -49 (advantage for MIN) for a game where MIN is ahead by 50 points, where there is only one possible move, starting with MIN
        if agent.minimax(testStateLastMove, 50, 100, False) == -49:
            print("Test passed: Minimax correctly returned -49 for a state with unequal scores (MAX: 50, MIN: 100) and one possible move left (last active cell), starting with MIN.")
        else:
            raise Exception("Test failed: Minimax did not return -49 for a state with unequal scores (MAX: 50, MIN: 100) and one possible move left (last active cell), starting with MIN.")

        # Minimax should return an evaluation score of 74 (advantage for MAX) for a game where MAX is ahead by 75 points, where there is only one possible move, starting with MAX
        if agent.minimax(testStateLastMove, 125, 50, True) == 74:
            print("Test passed: Minimax correctly returned 74 for a state with unequal scores (MAX: 125, MIN: 50) and one possible move left (last active cell), starting with MAX.")
        else:
            raise Exception("Test failed: Minimax did not return 74 for a state with unequal scores (MAX: 125, MIN: 50) and one possible move left (last active cell), starting with MAX.")

        # Minimax should return an evaluation score of 76 (advantage for MAX) for a game where MAX is ahead by 75 points, where there is only one possible move, starting with MIN
        if agent.minimax(testStateLastMove, 125, 50, False) == 76:
            print("Test passed: Minimax correctly returned 76 for a state with unequal scores (MAX: 125, MIN: 50) and one possible move left (last active cell), starting with MIN.")
        else:
            raise Exception("Test failed: Minimax did not return 76 for a state with unequal scores (MAX: 125, MIN: 50) and one possible move left (last active cell), starting with MIN.")



        """
        A simple test case, with equal scores and 1 hinger cell present at position G, to test if minimax correctly 
        identifies and uses the hinger cell when starting with equal scores (100, 100). Expected evaluation scores are 99 for 
        MAX and -99 for MIN for if the hinger cell is targeted, as the hinger cell is worth 100 points, and the move made is worth -1 point.
        """
        # Minimax should return an evaluation score of 99 (advantage for MAX) for a simple hinger game test state where MAX and MIN have equal scores, starting with MAX
        testStateHinger = State([0,0,0,0,0,
                                 1,1,1,0,0,
                                 0,0,0,0,0,
                                 0,0,0,0,0,
                                 0,0,0,0,0]) # Simple hinger test case, where hinger is at position G.
        if agent.minimax(testStateHinger, 100, 100, True) == 99:
            print("Test passed: Minimax correctly returned 99 for a state with equal scores (MAX: 100, MIN: 100), targeting the hinger (position G), starting with MAX.")
        else:
            raise Exception("Test failed: Minimax did not return 99 for a state with equal scores (MAX: 100, MIN: 100), targeting the hinger (position G), starting with MAX.")

        # Minimax should return an evaluation score of -99 (advantage for MIN) for a simple hinger game test state where MAX and MIN have equal scores, starting with MIN
        if agent.minimax(testStateHinger, 100, 100, False) == -99:
            print("Test passed: Minimax correctly returned -99 for a state with equal scores (MAX: 100, MIN: 100), targeting the hinger (position G), starting with MIN.")
        else:
            raise Exception("Test failed: Minimax did not return -99 for a state with equal scores (MAX: 100, MIN: 100), targeting the hinger (position G), starting with MIN.")

        # Minimax should return an evaluation score of 0 for both MAX and MIN, as there is no hinger cell present in the grid, and both players have equal scores (100, 100).
        testStateNoHinger = State([0,0,0,0,0,
                                    1,0,1,0,0,
                                    0,0,0,0,0,
                                    0,0,0,0,0,
                                    0,0,0,0,0]) # Simple test case.
        if agent.minimax(testStateNoHinger, 100, 100, True) != 0 or agent.minimax(testStateNoHinger, 100, 100, False) != 0:
            raise Exception("Test failed: Minimax did not return 0 for both players for a state with equal scores (MAX: 100, MIN: 100), where there is no hinger cell present.")
        else:
            print("Test passed: Minimax correctly returned 0 for both players for a state with equal scores (MAX: 100, MIN: 100), where there is no hinger cell present.")



# Ensures tester does not run on importing Agent        
if (__name__ == "__main__"):            
    Agent.tester()
