#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes an Agent class for Task 1 Q2

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   17/11/2026

"""

import math
import random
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

    def alphabeta(self, state, maxScore, minScore, maximisingPlayer, alpha, beta):
        """
        Implements the alphabeta algorithm to optimise minimax,
        by pruning redundant subtree branches to leave only the ones with the highest
        MAX score and lowest MIN score at that game tree depth.
        """

        def getDifference(originalGrid, newGrid):
            """
            Get the index of the cell that changed between the original and new grids.
            """
            diffs = []
            for a,b in zip(originalGrid, newGrid):
                diffs.append(a - b)

            return diffs.index(1) if 1 in diffs else None

        #BASE CASE at terminal node
        if state.checkGameOver():
            return self.evaluate(maxScore, minScore)

        # Maximising Player (AI)
        if maximisingPlayer:
            #alpha = float('-inf')

            for move in state.successors():
                # Calculate MAX's new score based on the move made and potential hinger bonus
                isHinger = move.numRegions() > state.numRegions()
                bonus = 100 if isHinger else 0 # Added score of 100 if the move is a hinger cell, defined by if the number of regions has increased after the move
                moveIndex = getDifference(state.grid, move.grid) # Get index of cell that was changed in the move
                newMaxScore = maxScore + bonus - len(state.checkActiveNeighbours(moveIndex)) # Subtract count of adjacent cells to current move made

                # Update MAX's score based on the move made
                score = self.alphabeta(move, newMaxScore, minScore, False, alpha, beta)
                if score >= beta:
                    print("alpha: " + str(score) + " >= beta: " + str(beta) + ", so branch is pruned") #TEMP
                    return score
                alpha = max(score, alpha)
            return alpha
        # Minimising Player (Human)
        else:
            #beta = float('inf')

            for move in state.successors():
                # Calculate MIN's move cost and hinger bonus
                isHinger = move.numRegions() > state.numRegions()
                bonus = 100 if isHinger else 0 # Added score of 100 if the move is a hinger cell, defined by if the number of regions has increased after the move
                moveIndex = getDifference(state.grid, move.grid) # Get index of cell that was changed in the move
                newMinScore = minScore + bonus - len(state.checkActiveNeighbours(moveIndex)) # Subtract count of adjacent cells to current move made

                # Update MIN's score based on the move made
                score = self.alphabeta(move, maxScore, newMinScore, True, alpha, beta)
                if score <= alpha:
                    print("alpha: " + str(alpha) + " >= beta: " + str(score) + ", so branch is pruned") #TEMP
                    return score
                beta = min(score, beta)
            return beta
    
    def getMoveAlphabeta(self, state, maxScore=0, minScore=0, maximisingPlayer=True, alpha=float('-inf'), beta=float('inf')):
        """

        Returns the best move for the current player using the minimax algorithm.
        Defaults of maxScore and minScore are set to 0, as it only matters what the difference between the two scores is, 
        and not their actual values. Scores prior to finding next best move not important, as the best move is targeting the hinger cell.
        """
        bestMove = None

        if maximisingPlayer:
            bestScore = alpha
        else:
            bestScore = beta

        for index, cellContent in enumerate(state.grid):
            if cellContent == 1:
                moveLetter = chr(index + 97)
                newState = State(copy(state.grid))
                newState.move(moveLetter)

                isHinger = newState.numRegions() > state.numRegions()
                bonus = 100 if isHinger else 0

                if maximisingPlayer:
                    newMaxScore = maxScore + bonus - len(state.checkActiveNeighbours(index))
                    score = self.alphabeta(newState, newMaxScore, minScore, False, alpha, beta)
                    if score > bestScore: #score = alpha's up to date value
                        bestScore = score
                        bestMove = moveLetter
                else:
                    newMinScore = minScore + bonus - len(state.checkActiveNeighbours(index))
                    score = self.alphabeta(newState, maxScore, newMinScore, True, alpha, beta)
                    if score < bestScore: #score = beta's up to date value
                        bestScore = score
                        bestMove = moveLetter

        if bestMove is not None:
            return bestMove.upper()
        else:
            return None
    
    class MonteCarloNode:
        def __init__(self, state, currentPlayer, p1Score, p2Score, parent=None):
            self.state = state
            self.currentPlayer = currentPlayer
            self.p1Score = p1Score
            self.p2Score = p2Score
            self.parent = parent
            self.children = []
            self.visits = 0
            self.reward = 0
            self.unexploredMoves = list(state.successors())    
  
    def getMoveMonteCarlo(self, state, p1Score, p2Score, currentPlayer):
        simultaions = 1000
        nodes = []
        for i in range(simultaions):
            nodes = Agent.monteCarlo(state, p1Score, p2Score, currentPlayer, nodes)
        
        root = nodes[0]
        if not root.children:
            return None
        
        bestChild = max(root.children, key=lambda child: child.visits)

        bestState = bestChild.state
        bestMove = Agent.getDifference(state.grid, bestState.grid)

        return bestMove.upper()
        
            
    # p1 is AI      
    def monteCarlo(self, state, p1Score, p2Score, currentPlayer, nodes):
        
        nodeOfInterest = None
        
     
        if len(nodes) == 0:
            root = Agent.MonteCarloNode(state, currentPlayer, p1Score, p2Score, None)
            nodes.append(root)
        else:
            root = nodes[0]
            
        nodeOfInterest = Agent.monteCarloSelect(root)
        expansion = Agent.monteCarloExapand(nodeOfInterest)
        if expansion != nodeOfInterest:
            nodes.append(expansion)
            nodeOfInterest = expansion
        
        p1, p2 = Agent.monteCarloSimulate(nodeOfInterest.state,
                                          nodeOfInterest.p1Score, 
                                          nodeOfInterest.p2Score,
                                          nodeOfInterest.currentPlayer)
        reward = 0
        if p1 > p2:
            reward += 1
        elif p2 == p1:
            reward += 0.5
        
        Agent.monteCarloBackPropegation(nodeOfInterest, reward)
        
        return nodes
    
    def monteCarloSelect(self, root):
        node = root
        while (len(node.children) > 0 and len(node.unexploredMoves) == 0):
            bestUCT = float('-inf')
            bestChild = None
            
            for child in node.children:
                if child.visits == 0:
                    UCT = float('inf')
                else:
                    exploitation = (child.reward / child.visits)
                    
                    if node.currentPlayer == 2:
                        exploitation = -exploitation
                    
                    constant = math.sqrt(2)
                    exploration = constant * math.sqrt((math.log(node.visits) / child.visits))
                    
                    UCT = exploration + exploitation
                        
                if UCT > bestUCT:
                    bestUCT = UCT
                    bestChild = child
            
            node = bestChild
        return node
    
    def monteCarloExapand(self, node):
        if len(node.unexploredMoves) > 0:
            newState = node.unexploredMoves.pop()
            isHinger = newState.numRegions() > node.state.numRegions()
            bonus = 100 if isHinger else 0
            moveIndex = Agent.getDifference(node.state.grid, newState.grid)
            cost = len(newState.checkActiveNeighbours(moveIndex))
            result = bonus - cost
            
            nextPlayer = 0
            newP1Score = 0
            newP2Score = 0
            if node.currentPlayer == 1:
                nextPlayer = 2
                newP1Score = node.p1Score + result
                newP2Score = node.p2Score
            else:
                nextPlayer = 1
                newP2Score = node.p2Score + result
                newP1Score = node.p1Score
            
            child = Agent.MonteCarloNode(newState, nextPlayer, newP1Score, newP2Score, node)
            node.children.append(child)
            return child
        return node
    
    def monteCarloSimulate(self, state, p1Score, p2Score, currentPlayer):
        simulation = state
        p1 = p1Score
        p2 = p2Score
        
        while True:
            moves = list(simulation.successors())
            
            if not moves:
                break
            
            newState = random.choice(moves)
            isHinger = newState.numRegions() > simulation.numRegions()
            bonus = 100 if isHinger else 0
            moveIndex = Agent.getDifference(simulation.grid, newState.grid)
            cost = len(simulation.checkActiveNeighbours(moveIndex))
            
            if currentPlayer == 1:
                p1 += bonus - cost
                currentPlayer = 2
            else:
                p2 += bonus - cost
                currentPlayer = 1
            
            simulation = newState
        
        return p1, p2
    
    def monteCarloBackPropegation(self, node, reward):
        parent = node
        while parent:
            parent.visits += 1
            parent.reward += reward
            if parent.parent:
                parent = parent.parent
            else:
                return

    def next_move(self, state, mode="minimax"):
        """
        Returns the best move for the current player using the specified strategy 
        (default is minimax, better alternative should replace later, like alphabeta).
        """

        if mode not in self.modes:
            raise Exception("Invalid input: Agent does not have the specified mode")

        if mode == "minimax":
            return self.getMoveMinimax(state)

        if mode == "alphabeta":
            return self.getMoveAlphabeta(state)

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

        #--- MINIMAX TEST-CASE 1 --- 1 move left
        """
        Test minimax function on last possible move scenarios, with only one active cell left in grid, and mixed starting players (MAX and MIN).
        Should return 0 (no advantage) for both players, as there is only one possible move left, and no adjacent cells to the last active cell to cause a cost.
        """
        testStateOneActiveCell = State([0,0,0,0,0,
                           0,0,0,0,0,
                           0,0,1,0,0,
                           0,0,0,0,0,
                           0,0,0,0,0])
        if agent.minimax(testStateOneActiveCell, 0, 0, True) == 0: #1 move left, equal scores, MAX starts
            print("Test passed: Minimax correctly returned 0 for a state with equal starting scores and one possible move left (last active cell), starting with MAX.")
        else:
            raise Exception("Test failed: Minimax did not return 0 for a state with equal starting scores and one possible move left (last active cell), starting with MAX.")

        if agent.minimax(testStateOneActiveCell, 0, 0, False) == 0: #1 move left, equal scores, MIN starts
            print("Test passed: Minimax correctly returned 0 for a state with equal starting scores and one possible move left (last active cell), starting with MIN.")
        else:
            raise Exception("Test failed: Minimax did not return 0 for a state with equal starting scores and one possible move left (last active cell), starting with MIN.")

        #--- MINIMAX TEST-CASE 2 --- 3 moves left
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

        #--- MINIMAX TEST-CASE 3 --- 2 moves left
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

        #--- ALPHABETA TEST-CASE 1 --- 4 moves left
        """
        Test alphabeta function on move scenario four moves from game end, with four active cells left in grid (2 initial regions), and mixed starting players (MAX and MIN).
        Should return ___.
        """
        testStateFourMovesHinger = State([
                           0,0,0,0,0,
                           0,0,0,0,0,
                           0,1,1,0,0,
                           0,0,0,1,0,
                           0,1,0,0,0])
        
        result = agent.alphabeta(testStateFourMovesHinger, 20, 20, True, float('-inf'), float('inf'))
        if result == 0: #4 moves left, equal scores, MAX starts
            print("Test passed: Minimax correctly returned 0 for a state with equal starting scores and one possible move left (last active cell), starting with MAX.")
        else:
            print("SHOULD PRINT BEST SCORE FOR MAX: " + str(result))
            raise Exception("Test failed: Minimax did not return 0 for a state with equal starting scores and one possible move left (last active cell), starting with MAX.")

        #COMMENT TO DO - MIN starting
        result = agent.alphabeta(testStateFourMovesHinger, 20, 20, False, float('-inf'), float('inf'))
        if agent.alphabeta(testStateFourMovesHinger, 20, 20, False, float('-inf'), float('inf')) == 0: #4 moves left, equal scores, MIN starts
            print("Test passed: Minimax correctly returned 0 for a state with equal starting scores and one possible move left (last active cell), starting with MAX.")
        else:
            print("SHOULD PRINT BEST SCORE FOR MIN: " + str(result))
            raise Exception("Test failed: Minimax did not return 0 for a state with equal starting scores and one possible move left (last active cell), starting with MAX.")

        #COMMENT TO DO - next_move should return letter "" for a simple hinger game test state where MAX and MIN have equal starting scores, starting with MAX
        #if agent.next_move(testStateHinger, "alphabeta") == '':
        #    print("Test passed: getMove correctly returned '' for a state with equal starting scores, targeting the hinger (position G), starting with MAX.")
        #else:
        #    raise Exception("Test failed: getMove did not return '' for a state with equal starting scores, targeting the hinger (position G), starting with MAX.")

# Ensures tester does not run on importing Agent        
if (__name__ == "__main__"):            
    Agent.tester()
