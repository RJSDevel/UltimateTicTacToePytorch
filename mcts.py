# mcts.py
import math

import torch

from game_logic import *


class MCTSNode:
    def __init__(self, board, player=0, move=None, parent=None, allowed_mini_board=None, lock_won_boxes=True):
        self.board = board.copy()
        self.player = player
        self.move = move
        self.parent = parent
        self.children = []
        self.visits = 0
        self.value_sum = 0
        self.prior = 0
        self.allowed_mini_board = allowed_mini_board
        self.lock_won_boxes = lock_won_boxes
        self.legal_moves = get_legal_moves(board, allowed_mini_board, lock_won_boxes)
        self.is_terminal = self._is_terminal()
        self.game_over = False
        self.winner = None

    def _is_terminal(self):
        winner, over = is_game_over(self.board, self.lock_won_boxes)
        self.game_over = over
        self.winner = winner
        return len(self.legal_moves) == 0 or over

def mcts_search(model, root, num_simulations=50):
    device = next(model.parameters()).device
    for _ in range(num_simulations):
        node = root
        path = [node]

        # Selection
        while not node.is_terminal and node.children:
            ucb_scores = [
                child.value_sum / max(1, child.visits) +
                1.0 * child.prior * math.sqrt(node.visits) / (1 + child.visits)
                for child in node.children
            ]
            node = node.children[np.argmax(ucb_scores)]
            path.append(node)

        # Expansion + Evaluation
        if not node.is_terminal:
            board_tensor = torch.tensor(node.board).unsqueeze(0).to(device)
            with torch.no_grad():
                log_probs, value = model(board_tensor)
            policy = torch.exp(log_probs).squeeze().cpu().numpy()
            node.expand(policy)
            value = value.item()
        else:
            value = 1 if node.winner == root.player else -1 if node.winner == 1 - root.player else 0

        # Backpropagation
        for n in reversed(path):
            n.value_sum += value if n.player == root.player else -value
            n.visits += 1
            value = -value

    # === Возвращаем ЛУЧШИЙ ХОД ===
    if not root.children:
        return None  # Нет возможных ходов

    best_child = max(root.children, key=lambda c: c.visits)
    return best_child.move  # ← это (r, c)

def expand(self, policy):
    self.children = []
    for move in self.legal_moves:
        next_board = self.board.copy()
        make_move(next_board, move, self.player)
        next_player = 1 - self.player
        next_allowed = get_next_allowed_mini_board(move) if move else None

        # Если поле заполнено — разрешить любой ход
        br, bc = move[0] // 3, move[1] // 3
        if (check_mini_winner(next_board[:, br*3:br*3+3, bc*3:bc*3+3]) != -1 or
            is_mini_board_full(next_board, br, bc)):
            next_allowed = None

        child = MCTSNode(
            next_board, next_player, move, self, next_allowed, self.lock_won_boxes
        )
        self.children.append(child)
        child.prior = policy[move[0] * 9 + move[1]]
MCTSNode.expand = expand