# game_logic.py
import numpy as np

def create_empty_board():
    return np.zeros((2, 9, 9), dtype=np.float32)  # X=0, O=1

def make_move(board, move, player):
    r, c = move
    board[player, r, c] = 1

def is_cell_occupied(board, r, c):
    return board[0, r, c] == 1 or board[1, r, c] == 1

def get_mini_board_coords(move):
    return move[0] // 3, move[1] // 3

def get_cell_in_mini_board(move):
    return move[0] % 3, move[1] % 3

def check_mini_winner(sub_grid):
    for p in [0, 1]:
        grid = sub_grid[p]
        for i in range(3):
            if grid[i, :].sum() == 3: return p
            if grid[:, i].sum() == 3: return p
        if grid[0,0] + grid[1,1] + grid[2,2] == 3: return p
        if grid[0,2] + grid[1,1] + grid[2,0] == 3: return p
    return -1

def is_mini_board_won_or_full(board, br, bc):
        winner = check_mini_winner(board[:, br * 3:br * 3 + 3, bc * 3:bc * 3 + 3])
        if winner != -1:
            return True
        return is_mini_board_full(board, br, bc)

def get_mini_board_states(board):
    states = np.full((3, 3), -1)  # -1: open, 0: X, 1: O, 2: draw
    for br in range(3):
        for bc in range(3):
            sub = board[:, br*3:br*3+3, bc*3:bc*3+3]
            winner = check_mini_winner(sub)
            if winner != -1:
                states[br, bc] = winner
            elif is_mini_board_full(board, br, bc):
                states[br, bc] = 2
    return states

def is_mini_board_full(board, br, bc):
    sub = board[:, br*3:br*3+3, bc*3:bc*3+3]
    return (sub[0] + sub[1]).sum() == 9

def is_move_legal(board, move, allowed_mini_board, lock_won_boxes=True):
    r, c = move
    if r < 0 or r >= 9 or c < 0 or c >= 9:
        return False
    if is_cell_occupied(board, r, c):
        return False

    if allowed_mini_board is not None:
        br, bc = r // 3, c // 3
        if (br, bc) != allowed_mini_board:
            return False

        # Проверяем блокировку
        if lock_won_boxes:
            mini_states = get_mini_board_states(board)
            if mini_states[br, bc] != -1:  # уже выиграно или ничья
                return False

    return True

def get_legal_moves(board, allowed_mini_board, lock_won_boxes=True):
    moves = []
    for r in range(9):
        for c in range(9):
            if is_move_legal(board, (r, c), allowed_mini_board, lock_won_boxes):
                moves.append((r, c))
    return moves

def get_next_allowed_mini_board(last_move):
    return get_cell_in_mini_board(last_move)  # Куда походил — туда и следующий

def check_game_winner(mini_states):
    for p in [0, 1]:
        for i in range(3):
            if np.all(mini_states[i, :] == p): return p
            if np.all(mini_states[:, i] == p): return p
        if mini_states[0,0] == p and mini_states[1,1] == p and mini_states[2,2] == p: return p
        if mini_states[0,2] == p and mini_states[1,1] == p and mini_states[2,0] == p: return p
    return -1

def is_game_over(board, lock_won_boxes=True):
    mini_states = get_mini_board_states(board)
    winner = check_game_winner(mini_states)
    if winner != -1:
        return winner, True
    if (mini_states != -1).all():
        return -1, True  # Draw
    return -1, False