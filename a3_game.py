# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

Includes a State class for Task 1

@author: B08 (100434892, 100477992, 100476304, 100432669)
@date:   13/10/2026

"""

#__str__, board display
#move(self, input), raises exception if invalid move
#checkActiveNeighbors(self, input), use for cost of a move
#numRegions(self), use before and after removal for 100pt bonus
#numHingers(), maybe useable as a hint feature or for hilighting in gui
#successors(), generates all possible moves. could be used for hints
#checkGameOver()
from a1_state import State
#next_move(sate, mode), mode deafults to minmax
from a2_agent import Agent



class Player:
    def __init__(self, agent=None, name="unknownHuman", mode="minimax"):
        self.score = 100
        self.agent = agent
        self.mode = mode
        if agent is None:
            self.type = "human"
            #self.name = name
            self.name = input("what is your name?: ")
        else:
            self.type = "agent"
            self.name = agent.name


    def getMove(self, state):
        if self.type == "human":
            return input("What is your move? (A-Y): ").upper()
        #!!!Impliment modes? make model use specific algorithm(s)
        print("Agent is thinking")
        return self.agent.next_move(state, self.mode)



class Game:
    def __init__(self, state, agentA, agentB):
        self.state = state
        self.playerA = Player(agentA)
        self.playerB = Player(agentB)


    def match(self):
        currPlayer = self.playerA
        gameOver = False
        winner = None
        
        while not gameOver:
            print(f"\n{self.state} \nP1 Score: {self.playerA.score}"
                  f"\nP2 Score: {self.playerB.score}\n\n")
            
            move = currPlayer.getMove(self.state)
            print(f"made the move: {move}")
            
            try: #!!! must be a way to improve/remove moveInt or imrpove ord use
                moveInt = (ord(move) - 65) #converts to number, caps start at 65
                cost = len(self.state.checkActiveNeighbours(moveInt))
                regionsBefore = self.state.numRegions()
                
                attempt = self.state.move(move)
                if attempt != None:
                    self.state = attempt
                    
            except Exception as e:
                #print(f"Invalid move, the current player loses! ({e})")
                print("Invalid move!, current player loses\n")
                if currPlayer == self.playerA:
                    winner = self.playerB.name
                else:
                    winner = self.playerA.name
                gameOver = True
                break
            
            currPlayer.score -= cost
            if self.state.numRegions() > regionsBefore:
                currPlayer.score += 100
                
            if self.state.checkGameOver():
                print("\ngame over\n")
                gameOver=True
                break
            
            if currPlayer == self.playerA:
                currPlayer = self.playerB
            else:
                currPlayer = self.playerA
            
        if winner == None:
            if self.playerA.score > self.playerB.score:
                print(f"The winner is PlayerA: {self.playerA.name}")
                winner = self.playerA.name
                winnerScore =self.playerA.score
            elif self.playerB.score > self.playerA.score:
                print(f"The winner is PlayerB: {self.playerB.name}")
                winner = self.playerB.name
                winnerScore =self.playerB.score
            else:
                print("its a draw!")
                winner = None
        return winner, winnerScore



def initState(method="deafult"): #find intresting ways to generate board
    state = State([1,1,0,0,1, #!!! Tmp, impliment diffirent board generation
                   1,1,0,0,0,
                   0,0,1,1,1,
                   0,0,0,1,1,
                   0,0,0,0,1])
    return state



def playSetup():
    agentA = None
    agentB = None
    
    inputValue = input("P1 Human or Agent (a): ").lower()
    if inputValue == "" or inputValue == "a" or inputValue == "agent":
        agentA = Agent(["minimax", "alphabeta"])

    inputValue = input("P2 Human or Agent (a): ").lower()
    if inputValue == "" or inputValue == "a" or inputValue == "agent":
        agentB = Agent(["minimax", "alphabeta"])

    #!!! boardgen params here when implimented
    #initial board state object
    state = initState()
    return state, agentA, agentB



def play(state, agentA, agentB):
    game = Game(state, agentA, agentB)
    return game.match()



#single game
if __name__ == "__main__":
    state, agentA, agentB = playSetup()
    play(state, agentA, agentB)

#test case
# =============================================================================
# def tester():
# 
# if __name__ == "__main__":
#   tester()    
# =============================================================================
