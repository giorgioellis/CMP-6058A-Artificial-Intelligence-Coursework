#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a State class for Task 1 Q1

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   13/10/2026

@contributions:
- 100432669: Created the full functionality of the a1_state.py script.
- 100434892: Fixed bug in successors function which was yielding incorrect versions of the grid. Added documentation to each function.

"""

from copy import copy

class State:
    
    def __init__(self, grid):
        """
        Grid constructor, taking a list of 25 integers representing the state of the board. 
        1 represents an active space, 0 represents an inactive space.
        """
        self.grid = grid
        
    def __str__(self):
        """
        Returns a string representation of the state grid in a 5x5 format.
        """
        temp = 0
        output = ""
        for x in self.grid:
            output += str(x) + " "
            temp += 1
            if (temp >= 5):
                output += "\n"
                temp = 0
        return output
    
    def move(self, input):
        """
        Takes a string input representing a move (A-Y), 
        and changes the corresponding position in the grid from 1 to 0 if it's a valid move.
        """
        if ((type(input) != str)):
            raise Exception("Invalid input: Move input must be of type string e.g A")
        elif (len(input) != 1):
            raise Exception("Invalid input: Move input must be a string of length 1 e.g A")
        # Converts the ASCII value of lowercase letter into its position in alphabet - 1 to specify a board space
        move = ord(input.lower()) - 97
        if (move < 0 or move > 24):
            raise Exception("Invalid input: Move must be a string consisting of a single letter between A-Y, e.g E")
        elif (self.grid[move] == 1):
            self.grid[move] = 0
        else: # If space is already inactive, raise an exception
            raise Exception("Invalid input: That move is an illegal move")
            
    def successors(self):
        """
        Generate all possible states from the current state by making valid moves.
        Yields new State instances for each valid move.
        """
        for index, cellContent in enumerate(self.grid):
            if (cellContent == 1):
                newState = State(copy(self.grid))
                moveValue = chr(index + 97) # Converts index back into corresponding letter.
                newState.move(moveValue)
                yield newState # Yields a new State instance with the updated grid after the move.
        
    def checkActiveNeighbours(self, input):
        """
        Finds all active positions surrounding a given position in the grid. Returns list of neighbours sorted in ascending order.
        """
        neighbours = []
        row = input // 5
        column = input % 5
        offset = [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]] # Defines the eight possible directions
        
        for pos in offset:
            # skips any invalid positions that don't fit the 5x5 grid
            checkRow = row + pos[0]
            if (checkRow < 0 or checkRow > 4):
                continue
            checkColumn = column + pos[1]
            if (checkColumn < 0 or checkColumn > 4):
                continue
            
            # calculates the index of the position to check
            checkPos = checkRow * 5 + checkColumn
            if (self.grid[checkPos] == 1):
                neighbours.append(checkPos)
        
        neighbours.sort()
        return neighbours
    
    def numRegions(self):
        """
        Counts and returns the number of regions of active cells in the grid.
        For each active cell, it checks its neighbours and marks them as visited to avoid double counting.
        """
        regions = 0
        visited = []
        
        for index, cellContent in enumerate(self.grid):
            if (cellContent == 0 or index in visited):
                continue
            
            regions += 1
            toCheck = [index]
            visited.append(index)
            
            while (len(toCheck) != 0):
                pos = toCheck.pop(0)
                neighbours = self.checkActiveNeighbours(pos)
            
                for neighbour in neighbours:
                    if neighbour in visited:
                        continue 
                    visited.append(neighbour)
                    toCheck.append(neighbour)
                    
        return regions
    
    def numHingers(self):
        """
        Counts and returns the number of hingers in the grid, 
        a hinger being an active cell that if removed would increase the number of regions in the grid.
        """
        hingers = 0
        regions = self.numRegions()
        moves = self.successors()
        
        for move in moves: # Iterate through all possible moves, and check if number of regions has increased after the move. If so, is a hinger cell.
            newRegions = move.numRegions()
            if (newRegions > regions):
                hingers += 1
        return hingers

    def checkGameOver(self):
        """
        Check if the game is over, when there are no active cells left in the grid.
        Returns True if the game is over, False otherwise.
        """
        return not any(self.grid)
    
    @staticmethod
    def tester():
        sa = State([1,1,0,0,1,
                    1,1,0,0,0,
                    0,0,1,1,1,
                    0,0,0,1,1,
                    0,0,0,0,1])
        print(sa)
        
        # 11 possible moves
        moves = sa.successors()
        count = 0
        for move in moves:
            count += 1
        
        if (count == 11):
            print("Successors pass")
        else:
            raise Exception("Successors FAIL")
        
        # Position (2, 2) should have 3 active neighbours: 6, 13, 18
        test2 = [6, 13, 18]
        result2 = sa.checkActiveNeighbours(12)
        if (test2 == result2):
            print("CheckAciveNeighbours pass")
        else:
            raise Exception("CheckAciveNeighbours FAIL")
            
        # Number of regions = 2
        test3 = sa.numRegions()
        if (test3 == 2):
            print("NumRegions pass")
        else:
            raise Exception("NumRegions FAIL")
        
        # Number of hingers = 2
        test4 = sa.numHingers()
        if (test4 == 2):
            print("NumHingers pass")
        else:
            raise Exception("NumHingers FAIL")
        
        # Move validation
        try:
            sa.move(3)
            # SHOULD NOT REACH HERE
            print("Move FAIL")
        except:
            print("Move test 1 pass")
        
        # Move validation
        try:
            sa.move("aa")
            # SHOULD NOT REACH HERE
            print("Move FAIL")
        except:
            print("Move test 2 pass")
            
        try:
            sa.move("@")
            # SHOULD NOT REACH HERE
            print("Move FAIL")
        except:
            print("Move test 3 pass")
        
        # Illegal move    
        try:
            sa.move("C")
            # SHOULD NOT REACH HERE
            print("Move FAIL")
        except:
            print("Move test 4 pass")
        
        # Board should look like example below 
        # 1 1 0 0 0 
        # 1 1 0 0 0 
        # 0 0 1 1 1 
        # 0 0 0 1 1 
        # 0 0 0 0 1
        sa.move("E")
        print(sa)

        # Test the gameOver method (with the current state, the game is not over)
        if not (sa.checkGameOver()):
            print("GameOver pass")
        else:
            raise Exception("GameOver FAIL")

        # Test the gameOver method (with all blank cells, the game is over)
        saEmpty = State([0,0,0,0,0,
                         0,0,0,0,0,
                         0,0,0,0,0,
                         0,0,0,0,0,
                         0,0,0,0,0])
        if (saEmpty.checkGameOver()):
            print("GameOver pass")
        else:
            raise Exception("GameOver FAIL")

        
# Ensures tester does not run on importing State        
if (__name__ == "__main__"):            
    State.tester()
