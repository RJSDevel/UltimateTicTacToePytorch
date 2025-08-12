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


def check_mini_winner(sub_grid):
    for p in [0, 1]:
        grid = sub_grid[p]
        for i in range(3):
            if grid[i, :].sum() == 3: return p
            if grid[:, i].sum() == 3: return p
        if np.diag(grid).sum() == 3: return p
        if np.diag(np.fliplr(grid)).sum() == 3: return p
    return -1


def is_mini_board_won_or_full(board, br, bc):
    winner = check_mini_winner(board[:, br * 3:br * 3 + 3, bc * 3:bc * 3 + 3])
    if winner != -1:
        return True
    return is_mini_board_full(board, br, bc)


def get_mini_board_states(board):
    states = np.full((3, 3), -1)
    for br in range(3):
        for bc in range(3):
            sub = board[:, br * 3:br * 3 + 3, bc * 3:bc * 3 + 3]
            winner = check_mini_winner(sub)
            if winner != -1:
                states[br, bc] = winner
            elif is_mini_board_full(board, br, bc):
                states[br, bc] = 2
    return states


def is_mini_board_full(board, br, bc):
    sub = board[:, br * 3:br * 3 + 3, bc * 3:bc * 3 + 3]
    return (sub[0] + sub[1]).sum() == 9


def is_move_legal(board, move, allowed_mini_board):
    r, c = move
    if r < 0 or r >= 9 or c < 0 or c >= 9:
        return False

    if is_cell_occupied(board, r, c):
        return False

    if allowed_mini_board is not None:
        br, bc = r // 3, c // 3
        if (br, bc) != allowed_mini_board:
            return False
        # Проверяем, что мини-поле НЕ выиграно и НЕ в ничью
        mini_states = get_mini_board_states(board)
        if mini_states[br, bc] != -1:  # -1 = открыто
            return False
    return True


def get_legal_moves(board, allowed_mini_board):
    moves = []
    for r in range(9):
        for c in range(9):
            if is_move_legal(board, (r, c), allowed_mini_board):
                moves.append((r, c))
    return moves


def get_next_allowed_mini_board(last_move):
    return last_move[0] % 3, last_move[1] % 3  # Куда походил — туда и следующий


def check_game_winner(mini_states):
    for p in [0, 1]:
        for i in range(3):
            if np.all(mini_states[i, :] == p): return p  # строка
            if np.all(mini_states[:, i] == p): return p  # столбец
        if np.all(np.diag(mini_states) == p): return p  # главная диагональ
        if np.all(np.diag(np.fliplr(mini_states)) == p): return p  # побочная диагональ
    return -1


def is_game_over(board):
    mini_states = get_mini_board_states(board)
    winner = check_game_winner(mini_states)
    if winner != -1:
        print("🏆 Game won by:", winner)
        return winner, True
    if np.all(mini_states != -1):
        print("🤝 Draw")
        return -1, True
    return -1, False
