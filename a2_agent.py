#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes an Agent class for Task 1

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   02/11/2026

"""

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

    @staticmethod
    def tester():
        # Test str method
        agent1 = Agent(["minimax", "alphabeta"])
        print(agent1)

        # Test lack of modes (should raise exception)
        try:
            agent2 = Agent([])
        except Exception as e:
            print(e)

        try:
            agent3 = Agent(["minimax"])
        except Exception as e:
            print(e)

        try:
            agent4 = Agent(["alphabeta"])
        except Exception as e:
            print(e)

# Ensures tester does not run on importing Agent        
if (__name__ == "__main__"):            
    Agent.tester()
