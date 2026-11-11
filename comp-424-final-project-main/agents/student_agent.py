"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES)
from constants import *
import numpy as np
import time

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        max_time = 1.95

        depth = 3 

        if not (moves := get_valid_moves(board, reserves, player)):
            return None

        bscore = -1000000 #Worse than worst score losing so it will update properly
        bmove = moves[0]
        for move in moves:
            if time.perf_counter() >= max_time:
                break

            new_board, new_reserves = copy_state(board, reserves)
            execute_move(new_board, new_reserves, player, move)

            try:
                score = self.alphabetaprun(new_board, depth - 1, float('-inf'), float('inf'), False, new_reserves, player, opponent, max_time)
            except TimeoutError:
                break

            if score > bscore:
                bscore = score
                bmove = move

        return bmove

        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.

    def eval(self, board, player, opponent):
        owners, sizes = top_view(board)

        score = 0

        lines = LINES[WIN_LENGTH]

        for line in lines:
            #Skip lines with obstacles
            if any(owners[i, j] == OBSTACLE for i, j in line):
                continue

            num_p = 0
            num_opponent = 0
            for i, j in line:
                if owners[i, j] == player:
                    num_p += 1
                if owners[i, j] == opponent:
                    num_opponent += 1

            #We score having most on a line and having a largest difference
            if num_opponent < num_p:
                score += 10 ** (num_p - num_opponent)
            elif num_p < num_opponent:
                score -= 10 ** (num_opponent - num_p)

        return score

    def alphabetaprun(self, board, depth, alpha, beta, doMax, reserves, player, opponent, max_time):

        if time.perf_counter() >= max_time:
            raise TimeoutError
        
        if doMax:
            current = player
            best = float('-inf')
        else:
            current = opponent
            best = float('inf')

        #Makes sure it gives priority to wining/not losing
        if (p := check_winner(board, 3 - current)):
            if p == player: return 100000
            else: return -100000

        #If no move exists
        if not (moves := get_valid_moves(board, reserves, current)):
            if doMax: return -100000
            else: return 100000

        #Does not run alphabeta at root
        if depth == 0:
                    return self.eval(board, player, opponent)

        for move in moves:
            new_board, new_reserves = copy_state(board, reserves)
            execute_move(new_board, new_reserves, current, move)

            score = self.alphabetaprun(new_board, depth - 1, alpha, beta, not doMax, new_reserves, player, opponent, max_time)

            if doMax:
                best = max(best, score)
                alpha = max(alpha, best)
            else:
                best = min(best, score)
                beta = min(beta, best)

            #prun
            if alpha >= beta:
                break

        return best