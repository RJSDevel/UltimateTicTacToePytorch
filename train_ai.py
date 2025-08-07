# train_ai.py
import math

import torch
import torch.nn.functional as F

from game_logic import *
from mcts import MCTSNode
from model import UltimateTicTacToeNet


def self_play(model, num_games=5, num_simulations=25, lock_won_boxes=True):
    model.eval()
    device = next(model.parameters()).device
    data = []

    for game_idx in range(num_games):
        print(f"🎮 Игра {game_idx+1}/{num_games} (режим: {'блокировка' if lock_won_boxes else 'без'})")
        board = create_empty_board()
        current_player = np.random.choice([0, 1])
        allowed_mini_board = None
        game_over = False
        game_history = []

        while not game_over:
            root = MCTSNode(board.copy(), current_player, allowed_mini_board=allowed_mini_board, lock_won_boxes=lock_won_boxes)

            # === MCTS: получаем вектор политики ===
            visit_counts = np.zeros(81)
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
                    policy = torch.exp(log_probs).squeeze().cpu().numpy()  # ← exp + numpy
                    node.expand(policy)
                    value = value.item()
                else:
                    value = 1 if node.winner == root.player else -1 if node.winner == 1 - root.player else 0

                # Backpropagation
                for n in reversed(path):
                    n.value_sum += value if n.player == root.player else -value
                    n.visits += 1
                    value = -value

            # === Собираем политику по посещениям ===
            for child in root.children:
                idx = child.move[0] * 9 + child.move[1]
                visit_counts[idx] = child.visits

            total = visit_counts.sum()
            if total > 0:
                policy_vector = visit_counts / total
            else:
                # fallback: равномерно по легальным ходам
                legal_moves = get_legal_moves(board, allowed_mini_board, lock_won_boxes)
                policy_vector = np.zeros(81)
                for r, c in legal_moves:
                    policy_vector[r * 9 + c] = 1
                if len(legal_moves) > 0:
                    policy_vector /= len(legal_moves)

            game_history.append((board.copy(), policy_vector, current_player))

            # === Выбираем ход ===
            legal_moves = get_legal_moves(board, allowed_mini_board, lock_won_boxes)
            if not legal_moves:
                break

            legal_indices = [r * 9 + c for r, c in legal_moves]
            masked_policy = policy_vector[legal_indices]
            masked_policy /= masked_policy.sum()

            chosen_idx = np.random.choice(legal_indices, p=masked_policy)
            move = (chosen_idx // 9, chosen_idx % 9)

            make_move(board, move, current_player)
            current_player = 1 - current_player

            br, bc = move[0] // 3, move[1] // 3
            if (check_mini_winner(board[:, br*3:br*3+3, bc*3:bc*3+3]) != -1 or
                is_mini_board_full(board, br, bc)):
                allowed_mini_board = None
            else:
                allowed_mini_board = (move[0] % 3, move[1] % 3)

            _, game_over = is_game_over(board, lock_won_boxes)

        winner, _ = is_game_over(board, lock_won_boxes)
        target_value = 1 if winner == 0 else -1 if winner == 1 else 0
        for state, pol, player in game_history:
            v = target_value if player == 0 else -target_value
            data.append((state, pol, v))

    return data

def train_model(model, data, epochs=5, lr=1e-3, batch_size=16):
    model.train()
    device = next(model.parameters()).device  # Получаем устройство модели
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        np.random.shuffle(data)
        total_loss = 0
        for i in range(0, len(data), batch_size):
            batch = data[i:i + batch_size]

            # Собираем данные
            boards = np.stack([b for b, _, _ in batch])
            policies = np.stack([p for _, p, _ in batch])
            values = np.array([[v] for _, _, v in batch])

            # Преобразуем в тензоры и отправляем на device
            boards = torch.tensor(boards, dtype=torch.float32).to(device)
            policies = torch.tensor(policies, dtype=torch.float32).to(device)
            values = torch.tensor(values, dtype=torch.float32).to(device)

            optimizer.zero_grad()
            pred_p, pred_v = model(boards)

            # Потери
            loss_p = - (policies * pred_p).sum(dim=1).mean()
            loss_v = F.mse_loss(pred_v, values)
            loss = loss_p + loss_v

            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / (len(data) // batch_size + 1)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

# === ЗАПУСК ===
if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    all_data = []
    for lock_mode in [True, False]:
        model = UltimateTicTacToeNet().to(device)
        print(f"\n🔁 Обучение: режим {'с блокировкой' if lock_mode else 'без блокировки'}")
        for it in range(2):
            data = self_play(model, num_games=5, num_simulations=50, lock_won_boxes=lock_mode)
            all_data.extend(data)
            train_model(model, data, epochs=5)

        torch.save(model.state_dict(), "utt_model_lock_final.pth" if lock_mode else "utt_model_unlocked_final.pth")

    print("✅ Обучение завершено. Модель сохранена.")