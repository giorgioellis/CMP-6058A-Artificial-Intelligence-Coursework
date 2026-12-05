#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes an Agent class for Task 1 Q2

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   2/12/2026

@contributions:
- 100434892: Created the initial a2_agent.py script, implementing the minimax algorithm through the minimax and getMoveMinimax functions, as well as getDifference and relevant testing cases.
- 100432669: Implemented the Monte Carlo algorithm and all the functions inside of the MonteCarloNode class as well as Monte Carlo test cases.
- 100477992: Implemented the alphabeta algorithm through the alphabeta and getMoveAlphabeta functions with depth limiter functionality included, as well as relevant testing cases.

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

        if not("minimax" in modes and "alphabeta" in modes and "montecarlo" in modes):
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

        if state.checkGameOver():
            return self.evaluate(maxScore, minScore)

        # Maximising Player (AI)
        if maximisingPlayer:
            bestScore = float('-inf')

            for move in state.successors():
                # Calculate MAX's new score based on the move made and potential hinger bonus
                isHinger = move.numRegions() > state.numRegions()
                bonus = 100 if isHinger else 0 # Added score of 100 if the move is a hinger cell, defined by if the number of regions has increased after the move
                moveIndex = self.getDifference(state.grid, move.grid) # Get index of cell that was changed in the move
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
                moveIndex = self.getDifference(state.grid, move.grid) # Get index of cell that was changed in the move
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

    def getDifference(self, originalGrid, newGrid):
        """
        Get the index of the cell that changed between the original and new grids.
        """
        diffs = []
        for a,b in zip(originalGrid, newGrid):
            diffs.append(a - b)

        return diffs.index(1) if 1 in diffs else None

    def alphabeta(self, state, maxScore, minScore, maximisingPlayer, alpha, beta, depthLimit):
        """
        Implements the alphabeta algorithm to optimise minimax,
        by pruning redundant subtree branches to leave only the ones with the highest
        MAX score and lowest MIN score at that game tree depth.
        """

        #BASE CASE at terminal node
        if state.checkGameOver() or depthLimit == 0:
            return self.evaluate(maxScore, minScore)

        # Maximising Player (AI)
        if maximisingPlayer:
            for move in state.successors():
                # Calculate MAX's new score based on the move made and potential hinger bonus
                isHinger = move.numRegions() > state.numRegions()
                bonus = 100 if isHinger else 0 # Added score of 100 if the move is a hinger cell, defined by if the number of regions has increased after the move
                moveIndex = self.getDifference(state.grid, move.grid) # Get index of cell that was changed in the move
                newMaxScore = maxScore + bonus - len(state.checkActiveNeighbours(moveIndex)) # Subtract count of adjacent cells to current move made

                # Update MAX's score based on the move made
                score = self.alphabeta(move, newMaxScore, minScore, False, alpha, beta, depthLimit-1)
                if score >= beta:
                    #PRINT for testing
                    # print("alpha: " + str(score) + " >= beta: " + str(beta) + ", so branch is pruned")
                    return score
                alpha = max(score, alpha)
            return alpha
        # Minimising Player (Human)
        else:
            for move in state.successors():
                # Calculate MIN's move cost and hinger bonus
                isHinger = move.numRegions() > state.numRegions()
                bonus = 100 if isHinger else 0 # Added score of 100 if the move is a hinger cell, defined by if the number of regions has increased after the move
                moveIndex = self.getDifference(state.grid, move.grid) # Get index of cell that was changed in the move
                newMinScore = minScore + bonus - len(state.checkActiveNeighbours(moveIndex)) # Subtract count of adjacent cells to current move made

                # Update MIN's score based on the move made
                score = self.alphabeta(move, maxScore, newMinScore, True, alpha, beta, depthLimit-1)
                if score <= alpha:
                    #PRINT for testing
                    # print("alpha: " + str(alpha) + " >= beta: " + str(score) + ", so branch is pruned")
                    return score
                beta = min(score, beta)
            return beta
    
    def getMoveAlphabeta(self, state, maxScore=0, minScore=0, maximisingPlayer=True, alpha=float('-inf'), beta=float('inf'), depthLimit=5):
        """
        Returns the best move for the current player using the alphabeta algorithm.
        Pruning unoptimal branches massively speeds up exploring the game tree compared to minimax.
        On average, across games with the board starting in varying states of fullness,
        a default depth limit of 5 balanced the time taken per Agent's turn with accuracy in
        finding the best move from each current board state.
        The limit dynamically changes depending on how large the game tree is from this point
        in the game.
        """

        activeCells = 0
        moves = state.successors()
        for move in moves:
            activeCells += 1

        if (activeCells > 20 and activeCells <= 25): depthLimit = 3
        elif (activeCells > 15 and activeCells <= 20): depthLimit = 4
        elif (activeCells > 5 and activeCells <= 10): depthLimit = 6
        elif (activeCells > 0 and activeCells <= 5): depthLimit = 7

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
                    score = self.alphabeta(newState, newMaxScore, minScore, False, alpha, beta, depthLimit-1)
                    if score > bestScore: #score = alpha's up to date value
                        bestScore = score
                        bestMove = moveLetter
                else:
                    newMinScore = minScore + bonus - len(state.checkActiveNeighbours(index))
                    score = self.alphabeta(newState, maxScore, newMinScore, True, alpha, beta, depthLimit-1)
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
        """
        Returns the next best move using MCTS.
        Simulations var determines the number of passes the algorithm will perform to determine
        which move is best (minimum >= 1000).
        """
        simulations = 10000
        nodes = []
        for i in range(simulations):
            nodes = self.monteCarlo(state, p1Score, p2Score, currentPlayer, nodes)
        
        root = nodes[0]
        if not root.children:
            return None
        
        bestChild = max(root.children, key=lambda child: child.visits)

        bestState = bestChild.state
        bestMove = self.getDifference(state.grid, bestState.grid)

        return chr(bestMove + 97).upper()
            
    def monteCarlo(self, state, p1Score, p2Score, currentPlayer, nodes):
        """
        Uses the 4 stages of the Monte Carlo Tree Search algorithm to estimate
        the next best move from the given state.
        It uses the Upper Confidence Bound for Trees (UCT) formula to select
        which node is the most appropriate to investigate on each simulation.
        Random rollouts are used during simulation to estimate the outcome of
        the given move without needing to generate the entire tree for that path.
        Backpropegation is used to ensure the algorithm learns from the previous simulations and
        updates the amount of times it was visited along with it's reward value.
        """
        nodeOfInterest = None
        
        if len(nodes) == 0:
            root = Agent.MonteCarloNode(state, currentPlayer, p1Score, p2Score, None)
            nodes.append(root)
        else:
            root = nodes[0]
            
        nodeOfInterest = self.monteCarloSelect(root)
        expansion = self.monteCarloExpand(nodeOfInterest)
        if expansion != nodeOfInterest:
            nodes.append(expansion)
            nodeOfInterest = expansion
        
        p1, p2 = self.monteCarloSimulate(nodeOfInterest.state,
                                          nodeOfInterest.p1Score, 
                                          nodeOfInterest.p2Score,
                                          nodeOfInterest.currentPlayer)
       
        scoreDifference = (
            (p1 - root.p1Score) -
            (p2 - root.p2Score)
        )

        # Reward value based on total increase in points gained for p1 vs points gained for p2
        reward = 0.5 + (scoreDifference / 200)
        reward = max(0, min(1, reward))

        self.monteCarloBackPropegation(nodeOfInterest, reward)
        
        return nodes
    
    def monteCarloSelect(self, root):
        """
        Returns the most promising node in the existing search tree to explore further.
        The selection method starts at the root node (which represents the current game state)
        and works it's way down the tree based on the UCT value of the node.
        UCT is calculated based on 2 factors: 
            Exploitation: How well the node has performed across previous simulations (reward)
            Exploration: How often the node has been visited across previous simulations (higher weighting towards underexplored nodes)    
        """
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
                    exploration = constant * math.sqrt((math.log(max(node.visits, 1)) / child.visits))
                    
                    UCT = exploration + exploitation
                        
                if UCT > bestUCT:
                    bestUCT = UCT
                    bestChild = child
            
            node = bestChild
        return node
    
    def monteCarloExpand(self, node):
        """
        Returns an unexplored node to be added to the tree. After Selection finds a node with unexplored moves,
        Expansion will choose one of the unexplored nodes, creates a new child node for it and adds it
        to the tree structure.
        The new child node will have the opposite currentPlayer value to represent
        alternating moves in the simulation.
        """
        if len(node.unexploredMoves) > 0:
            newState = node.unexploredMoves.pop()
            isHinger = newState.numRegions() > node.state.numRegions()
            bonus = 100 if isHinger else 0
            moveIndex = self.getDifference(node.state.grid, newState.grid)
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
        """
        Returns the score value for both players using the node from selection/expansion
        to estimate how promising the move would be.
        From the given node a game is simulated until completion where each
        subsequent move is selected at random.
        The final scores from the simulation are returned to be used in
        updating the reward value of the given node.
        """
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
            moveIndex = self.getDifference(simulation.grid, newState.grid)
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
        """
        Updates the nodes in the search tree using the results of the simulation.
        Increases the number of visits and updates reward value for the specified node
        and each node above it in the tree.
        """
        parent = node
        while parent:
            parent.visits += 1
            parent.reward += reward
            if parent.parent:
                parent = parent.parent
            else:
                return

    def next_move(self, state, mode="minimax", p1Score=100, p2Score=100, currentPlayer=1):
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

        if mode == "montecarlo":
            return self.getMoveMonteCarlo(state, p1Score, p2Score, currentPlayer)

    @staticmethod
    def tester():
        # Test str method
        agent = Agent(["minimax", "alphabeta", "montecarlo"])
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

        # Test lack of modes (should raise exception)
        try:
            agent = Agent(["montecarlo"])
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
        Should return 98/-98 respectively.
        """
        testStateFourMovesHinger = State([
                           0,0,0,0,0,
                           0,0,0,0,0,
                           0,1,1,0,0,
                           0,0,0,1,0,
                           0,1,0,0,0])

        # Alphabeta should return an evaluation score of 98 (advantage for MAX) for a test state with equal starting scores, starting with MAX
        result = agent.alphabeta(testStateFourMovesHinger, 20, 20, True, float('-inf'), float('inf'), 3)
        if result == 98: #4 moves left, equal scores, MAX starts
            print("Test passed: Alphabeta correctly returned 98 for a state with equal starting scores and four possible moves left, starting with MAX.")
        else:
            print("SHOULD PRINT BEST SCORE FOR MAX: " + str(result))
            raise Exception("Test failed: Alphabeta did not return 98 for a state with equal starting scores and four possible moves left, starting with MAX.")

        # Alphabeta should return an evaluation score of -98 (advantage for MIN) for a test state with equal starting scores, starting with MIN
        result = agent.alphabeta(testStateFourMovesHinger, 20, 20, False, float('-inf'), float('inf'), 3)
        if result == -98: #4 moves left, equal scores, MIN starts
            print("Test passed: Alphabeta correctly returned -98 for a state with equal starting scores and four possible moves left, starting with MIN.")
        else:
            print("SHOULD PRINT BEST SCORE FOR MIN: " + str(result))
            raise Exception("Test failed: Alphabeta did not return -98 for a state with equal starting scores and four possible moves left, starting with MIN.")

        # next_move should return letter "M" for a test state with equal starting scores, starting with MAX
        if agent.next_move(testStateFourMovesHinger, "alphabeta", 20, 20) == 'M':
            print("Test passed: getMove correctly returned 'M' for a state with equal starting scores, targeting the hinger (position M), starting with MAX.")
        else:
            raise Exception("Test failed: getMove did not return 'M' for a state with equal starting scores, targeting the hinger (position M), starting with MAX.")

        # next_move should return letter "M" for a test state with equal starting scores, starting with MIN
        if agent.next_move(testStateFourMovesHinger, "alphabeta", 20, 20, 0) == 'M':
            print("Test passed: getMove correctly returned 'M' for a state with equal starting scores, starting with MIN.")
        else:
            raise Exception("Test failed: getMove did not return 'M' for a state with equal starting scores, starting with MIN.")


        #--- MCTS TESTS ---
        """
        Testing the individual functionality of monteCarloExpand to ensure child nodes are correctly genereated and assigned to root/parent
        """
        state = State([1,1,0,0,1,
                       1,1,0,0,0,
                       0,0,1,1,1,
                       0,0,0,1,1,
                       0,0,0,0,1])
        root = Agent.MonteCarloNode(state, 1, 100, 100)
        
        child = agent.monteCarloExpand(root)
        if (len(root.children) == 1):
            print("Test Passed: monteCarloExpand correctly expanded root by 1 child node")
        else:
            raise Exception("Test FAILED: monteCarloExpand did not expand root by 1 child node")
        if (child.parent == root):
            print("Test Passed: monteCarloExpand correctly expanded and assigned root by 1 child node")
        else:
            raise Exception("Test FAILED: monteCarloExpand did not expand and assign the child node")
        if (child.currentPlayer == 2):
            print("Test Passed: monteCarloExpand correctly expanded root by 1 child node and assigned current player to 2")
        else:
            raise Exception("Test FAILED: monteCarloExpand did not expand root by 1 child node and correctly assign the current player to 2")
        if (child.visits == 0):
            print("Test Passed: monteCarloExpand correctly expanded root by 1 child node and assigned number of visits to 0")
        else:
            raise Exception("Test FAILED: monteCarloExpand did not correctly expand root by 1 child node and assign number of visits to 0")

        """
        Testing the individual functionality of monteCarloBackPropegation to ensure number of visits and reward update accordingly through the chain
        """
        root = Agent.MonteCarloNode(state, 1, 100, 100)
        child = Agent.MonteCarloNode(state, 2, 100, 100, root)

        agent.monteCarloBackPropegation(child, 1)

        if(child.visits == 1):
            print("Test Passed: monteCarloBackPropegation correctly updated number of visits to child by 1")
        else:
            raise Exception("Test FAILED: monteCarloBackPropegation did not correctly update number of visits to child by 1")
        if(root.visits == 1):
            print("Test Passed: monteCarloBackPropegation correctly updated number of visits to root by 1")
        else:
            raise Exception("Test FAILED: monteCarloBackPropegation did not correctly update number of visits to root by 1")
        
        if(child.reward == 1):
            print("Test Passed: monteCarloBackPropegation correctly updated reward value to child by specified amount (1)")
        else:
            raise Exception("Test FAILED: monteCarloBackPropegation did not correctly update reward value to child by specified amount (1)")
        if(root.reward == 1):
            print("Test Passed: monteCarloBackPropegation correctly updated reward value to root by specified amount (1)")
        else:
            raise Exception("Test FAILED: monteCarloBackPropegation did not correctly update reward value to root by specified amount (1)")

        """
        Testing the individual functionality of monteCarloSimulate to ensure scores for both players are correctly returned
        """
        p1, p2 = agent.monteCarloSimulate(state, 100, 100, 1)

        if(isinstance(p1, (int, float))):
            print("Test Passed: monteCarloSimulate correctly returned p1's score")
        else:
            raise Exception("Test FAILED: monteCarloSimulate did not correctly return p1's score")
        if(isinstance(p2, (int, float))):
            print("Test Passed: monteCarloSimulate correctly returned p2's score")
        else:
            raise Exception("Test FAILED: monteCarloSimulate did not correctly return p2's score")

        """
        A simple test case where only 1 move is available, with equal starting scores and 1 cell present at position G, to test if Monte Carlo correctly 
        identifies and returns the cell "G".
        """
        monteState1 = State([0,0,0,0,0,
                             0,1,0,0,0,
                             0,0,0,0,0,
                             0,0,0,0,0,
                             0,0,0,0,0])
        monteCarloMove1 = agent.next_move(monteState1, "montecarlo", 100, 100, 1)
        if (monteCarloMove1 == "G"):
            print("Test Passed: getMoveMonteCarlo correctly returned move " + str(monteCarloMove1))
        else:
            raise Exception("Test FAILED: getMoveMonteCarlo did not correctly returned move G")

        """
        A simple test case where the best move is obvious, with equal starting scores and 1 hinger cell present at position G, to test if Monte Carlo correctly 
        identifies and returns the hinger cell "G".
        Note: Due to the nature of MCTS being probabilistic, it is possible to not return the obvious move if the number of simulations run is insufficient e.g 3. However with sufficient amount of simulations
        (>= 1000) the appropriate move should be obvious and return the hinger cell 
        """
        monteState2 = State([0,0,0,0,0,
                             1,1,1,0,0,
                             0,0,0,0,0,
                             0,0,0,0,0,
                             0,0,0,0,0])
        monteCarloMove2 = agent.next_move(monteState2, "montecarlo", 100, 100, 1)
        if (monteCarloMove2 == "G"):
            print("Test Passed: getMoveMonteCarlo correctly returned hinger move " + str(monteCarloMove2))
        else:
            raise Exception("Test FAILED: getMoveMonteCarlo did not correctly returned hinger move G")

        """
        A simple test case where multiple hinger moves exist, with equal starting scores and 2 hinger cells present at position G and X, to test if Monte Carlo correctly 
        identifies and returns one of the hinger cells "G" or "X".
        Note: Due to the nature of MCTS being probabilistic, it is possible to not return the obvious move if the number of simulations run is insufficient e.g 3. However with sufficient amount of simulations
        (>= 1000) the appropriate move should be obvious and return one of the hinger cells
        """
        monteState3 = State([0,0,0,0,0,
                             1,1,1,0,0,
                             0,0,0,0,0,
                             0,0,0,0,0,
                             0,0,1,1,1])
        monteCarloMove3 = agent.next_move(monteState3, "montecarlo", 100, 100, 1)
        if (monteCarloMove3 == "G" or monteCarloMove3 == "X"):
            print("Test Passed: getMoveMonteCarlo correctly returned hinger move " + str(monteCarloMove3))
        else:
            raise Exception("Test FAILED: getMoveMonteCarlo did not correctly returned hinger move G or X")

        """
        A simple test case where the best move is obvious but the AI is at a major disavdantage in points, 1 hinger cell present at position G, to test if Monte Carlo correctly 
        identifies and returns the hinger cell "G" which is the best move regardless of it's current score.
        Note: Due to the nature of MCTS being probabilistic, it is possible to not return the obvious move if the number of simulations run is insufficient e.g 3. However with sufficient amount of simulations
        (>= 1000) the appropriate move should be obvious and return the hinger cell 
        """
        monteState4 = State([0,0,0,0,0,
                             1,1,1,0,0,
                             0,0,0,0,0,
                             0,0,0,0,0,
                             0,0,0,0,0])
        monteCarloMove4 = agent.next_move(monteState4, "montecarlo", 100, 99999999999, 1)
        if (monteCarloMove4 == "G"):
            print("Test Passed: getMoveMonteCarlo correctly returned hinger move " + str(monteCarloMove4))
        else:
            raise Exception("Test FAILED: getMoveMonteCarlo did not correctly returned hinger move G")

        """
        A simple test case where the best move is obvious but the AI is at a major advantage in points, 1 hinger cell present at position G, to test if Monte Carlo correctly 
        identifies and returns the hinger cell "G" which is the best move regardless of it's current score.
        Note: Due to the nature of MCTS being probabilistic, it is possible to not return the obvious move if the number of simulations run is insufficient e.g 3. However with sufficient amount of simulations
        (>= 1000) the appropriate move should be obvious and return the hinger cell 
        """
        monteState5 = State([0,0,0,0,0,
                             1,1,1,0,0,
                             0,0,0,0,0,
                             0,0,0,0,0,
                             0,0,0,0,0])
        monteCarloMove5 = agent.next_move(monteState5, "montecarlo", 99999999999, 100, 1)
        if (monteCarloMove5 == "G"):
            print("Test Passed: getMoveMonteCarlo correctly returned hinger move " + str(monteCarloMove5))
        else:
            raise Exception("Test FAILED: getMoveMonteCarlo did not correctly returned hinger move G")

# Ensures tester does not run on importing Agent        
if (__name__ == "__main__"):            
    Agent.tester()
