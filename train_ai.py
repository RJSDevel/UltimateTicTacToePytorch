import datetime
import json
import math
import os
import random
from multiprocessing import Pool
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from game_logic import *
from mcts import MCTSNode
from model import UltimateTicTacToeNet


def self_play_single_game(args):
    """
    Одна партия самоигры. Эта функция будет запущена в отдельном процессе.
    """
    model_state, num_simulations, device_name = args
    device = torch.device(device_name)

    # Создаём новую модель и загружаем веса
    model_instance = UltimateTicTacToeNet().to(device)
    model_instance.load_state_dict(model_state)
    model_instance.eval()

    # Инициализация состояния игры
    board = create_empty_board()
    current_player = np.random.choice([0, 1])
    allowed_mini_board = None
    game_history = []
    winner, game_over = -1, False  # ✅ Обязательно!

    while True:
        # === Создание корня MCTS ===
        root = MCTSNode(
            board.copy(),
            player=current_player,
            allowed_mini_board=allowed_mini_board
        )

        # === MCTS: симуляции ===
        for _ in range(num_simulations):
            node = root
            path = [node]

            # Selection
            while not node.is_terminal and node.children:
                ucb_scores = [
                    child.value_sum / max(1, child.visits) +
                    1.5 * child.prior * math.sqrt(node.visits) / (1 + child.visits)
                    for child in node.children
                ]
                node = node.children[np.argmax(ucb_scores)]
                path.append(node)

            # Expansion + Evaluation
            if not node.is_terminal:
                board_tensor = torch.tensor(node.board).unsqueeze(0).to(device)
                with torch.no_grad():
                    log_probs, value = model_instance(board_tensor)
                policy = torch.exp(log_probs).squeeze().cpu().numpy()
                node.expand(policy)
                value = value.item()
            else:
                # Значение терминального узла — результат игры (1, -1, 0)
                value = 1 if node.winner == 0 else -1 if node.winner == 1 else 0

            # Backpropagation
            for n in reversed(path):
                n.value_sum += value if n.player == root.player else -value
                n.visits += 1
                value = -value

        # === Извлечение политики из посещений ===
        visit_counts = np.zeros(81)
        for child in root.children:
            idx = child.move[0] * 9 + child.move[1]
            visit_counts[idx] = child.visits

        total_visits = visit_counts.sum()
        if total_visits > 0:
            policy_vector = visit_counts / total_visits
        else:
            # Если нет симуляций — равномерная политика по легальным ходам
            legal_moves = get_legal_moves(board, allowed_mini_board)
            policy_vector = np.zeros(81)
            for r, c in legal_moves:
                policy_vector[r * 9 + c] = 1
            if len(legal_moves) > 0:
                policy_vector /= len(legal_moves)

        # ✅ Проверка: политика нормализована
        policy_sum = policy_vector.sum()
        if abs(policy_sum - 1.0) > 1e-5:
            policy_vector /= (policy_sum + 1e-8)

        # Сохраняем состояние, политику и игрока
        game_history.append((board.copy(), policy_vector, current_player))

        # === Проверка окончания игры ===
        winner, game_over = is_game_over(board)
        if game_over:
            #print('winner:', winner, 'game_over:', game_over)
            break

        # === Выбор хода ===
        legal_moves = get_legal_moves(board, allowed_mini_board)
        if not legal_moves:
            winner, game_over = is_game_over(board)
            #print('not legal_moves - winner:', winner, 'game_over:', game_over)
            break  # Нет ходов — игра окончена

        # Сэмплируем ход согласно политике
        legal_indices = [r * 9 + c for r, c in legal_moves]
        masked_policy = policy_vector[legal_indices]
        masked_policy = masked_policy / (masked_policy.sum() + 1e-8)
        chosen_idx = np.random.choice(legal_indices, p=masked_policy)
        move = (chosen_idx // 9, chosen_idx % 9)

        # === Обновление доски ===
        make_move(board, move, current_player)
        current_player = 1 - current_player

        # === Обновление allowed_mini_board ===
        br, bc = move[0] // 3, move[1] // 3
        sub_grid = board[:, br * 3:br * 3 + 3, bc * 3:bc * 3 + 3]
        if (check_mini_winner(sub_grid) != -1) or is_mini_board_full(board, br, bc):
            allowed_mini_board = None
        else:
            allowed_mini_board = (move[0] % 3, move[1] % 3)

    target_value = 1 if winner == 0 else -1 if winner == 1 else 0
    #print('winner:', winner, 'is_game_over:', game_over)

    data = []
    for state, policy, player in game_history:
        v = target_value if player == 0 else -target_value
        data.append((state, policy, player, v))

    return data


def train_model(model, data, epochs=10, lr=1e-3, batch_size=16, device_name=None):
    """
    Обучает модель на собранных данных
    """
    model.train()
    device = torch.device(device_name)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

    # Подготовка данных
    boards = torch.tensor(np.stack([b for b, _, _ in data]), dtype=torch.float32).to(device)
    policies = torch.tensor(np.stack([p for _, p, _ in data]), dtype=torch.float32).to(device)
    values = torch.tensor(np.array([[v] for _, _, v in data]), dtype=torch.float32).to(device)

    #print("Batch policies sum:", policies.sum(1).mean().item())  # Должно быть ~1.0
    #print("Batch values range:", values.min().item(), values.max().item())  # -1, 0, 1

    dataset = TensorDataset(boards, policies, values)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    for epoch in range(epochs):
        epoch_loss = 0.0
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")

        for batch_boards, batch_policies, batch_values in progress_bar:
            optimizer.zero_grad()

            pred_p, pred_v = model(batch_boards)

            # Loss: policy (cross-entropy) + value (MSE)
            logp = F.log_softmax(pred_p, dim=1)
            loss_policy = F.kl_div(logp, batch_policies, reduction='batchmean')

            loss_value = F.mse_loss(pred_v, batch_values)
            print(f"Loss policy: {loss_policy.item():.4f} | Loss value: {loss_value.item():.4f}")

            loss = loss_policy + 100.0 * loss_value

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            progress_bar.set_postfix(loss=loss.item())

        scheduler.step()
        avg_loss = epoch_loss / len(dataloader)
        print(f"\n✅ Epoch {epoch + 1}/{epochs} | Avg Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.6f}")


def self_play_parallel(model, num_games=10, num_simulations=50, num_workers=4, device_name='cpu'):
    """
    Запускает несколько игр самоигры параллельно.
    """
    model_state = {k: v.cpu() for k, v in model.state_dict().items()}

    # Подготовка аргументов для каждого процесса
    args = [
        (model_state, num_simulations, device_name)
        for _ in range(num_games)
    ]

    # Запуск параллельных процессов
    with Pool(processes=num_workers) as pool:
        results = pool.map(self_play_single_game, args)

    # Объединение результатов
    return results


def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"💾 Модель сохранена: {path}")


def load_model(model, path, device):
    if os.path.exists(path):
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        print(f"✅ Модель загружена: {path}")
    else:
        print(f"🆕 Начинаем обучение с нуля (файл не найден: {path})")
    return model

def load_buffer(data_dir, max_iterations=3, max_games=None):
    """
    Загружает игры из последних `max_iterations` итераций.
    Возвращает список: [(board, policy, value), ...]
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return []

    # Получаем папки итераций: iter_01, iter_02, ...
    iter_dirs = sorted(
        [d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith("iter_")],
        key=lambda x: int(x.name.split("_")[1]) if x.name.split("_")[1].isdigit() else 0,
        reverse=True
    )
    recent_dirs = iter_dirs[:max_iterations]

    all_data = []
    for it_dir in recent_dirs:
        print(f"📁 Загружаем из {it_dir.name}")
        for game_file in it_dir.glob("game_*.json"):
            with open(game_file, 'r') as f:
                game = json.load(f)
                for step in game:
                    board = np.array(step["board"], dtype=np.float32)
                    policy = np.array(step["policy"], dtype=np.float32)
                    value = float(step["value"])
                    all_data.append((board, policy, value))

    # Ограничиваем количество
    if max_games and len(all_data) > max_games:
        random.shuffle(all_data)
        all_data = all_data[:max_games]
        print(f"✂️  Ограничено {max_games} примерами")

    print(f"✅ Загружено {len(all_data)} примеров из {len(recent_dirs)} итераций")
    return all_data


def save_games(new_data_list, data_dir, iteration):
    """
    Сохраняет новые игры в подпапку iter_XX.
    Имя: game_iterXX_2025-04-05_12-30-45_001.json
    """
    data_dir = Path(data_dir)
    iter_dir = data_dir / f"iter_{iteration:02d}"
    iter_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    for i, game in enumerate(new_data_list):
        filename = f"game_iter{iteration:02d}_{timestamp}_{i+1:03d}.json"
        filepath = iter_dir / filename

        serializable_game = []
        for state, policy, player, value in game:
            serializable_game.append({
                "board": state.tolist(),
                "policy": policy.tolist(),
                "player": int(player),
                "value": float(value)
            })

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(serializable_game, f, indent=2)

    print(f"💾 Сохранено {len(new_data_list)} новых игр в {iter_dir}/")


if __name__ == "__main__":
    import torch.multiprocessing as mp
    mp.set_start_method('spawn')

    device_name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(device_name)
    print(f"🚀 Pytorch: {torch.__version__}, Device: {device}")

    # Параметры
    NUM_ITERATIONS = 20
    NUM_SIMULATIONS = 100
    NUM_GAMES_PER_ITER = 50
    NUM_WORKERS = min(15, mp.cpu_count())
    EPOCHS = 10
    BATCH_SIZE = 128

    DATA_DIR = "self_play_data"
    MODEL_PATH = "utt_model_final_1.pth"

    model = UltimateTicTacToeNet().to(device)
    model = load_model(model, MODEL_PATH, device)

    for iteration in range(NUM_ITERATIONS):
        print(f"\n🔄 Итерация {iteration + 1}/{NUM_ITERATIONS}")

        # === 1. Генерация новых игр ===
        new_data_list = []
        '''self_play_parallel(
            model,
            num_games=NUM_GAMES_PER_ITER,
            num_simulations=NUM_SIMULATIONS,
            num_workers=NUM_WORKERS,
            device_name=device_name
        )'''

        # === 2. Загрузка старого буфера (последние 3 итерации) ===
        old_buffer = load_buffer(DATA_DIR, max_iterations=3, max_games=100_000)

        # === 3. Подготовка новых данных для сохранения и обучения ===
        # new_flat: [(board, policy, player, value), ...]
        new_flat = [step for game in new_data_list for step in game]

        # === 4. Объединяем и перемешиваем: старые + новые ===
        combined = old_buffer + [(step[0], step[1], step[3]) for step in new_flat]  # (board, policy, value)
        random.shuffle(combined)
        print(f"🔀 Объединено: {len(old_buffer)} старых + {len(new_flat)} новых = {len(combined)} примеров")

        # === 5. Сохраняем ТОЛЬКО новые игры (без дублирования) ===
        save_games(new_data_list, DATA_DIR, iteration + 1)

        # === 6. Обучение ===
        if combined:
            train_model(model, combined, epochs=EPOCHS, batch_size=BATCH_SIZE, device_name=device_name)
        else:
            print("⚠️ Нет данных для обучения")

        # === 7. Сохранение модели ===
        save_model(model, MODEL_PATH)

    print("✅ Обучение завершено")
