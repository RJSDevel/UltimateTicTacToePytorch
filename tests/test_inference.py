import torch
import numpy as np
from game_logic import create_empty_board, make_move
from model import UltimateTicTacToeNet

device = torch.device("cpu")

# Загружаем модель
model = UltimateTicTacToeNet().to(device)
model.load_state_dict(torch.load("../utt_model_final_1.pth", map_location=device))
model.eval()

print("✅ Модель загружена и в режиме eval")
print("=" * 80)


def predict(model, board, desc="Позиция"):
    x = torch.tensor(board, dtype=torch.float32).unsqueeze(0).to(device)  # (1, 2, 9, 9)
    with torch.no_grad():
        logp, v = model(x)
    prob = torch.softmax(logp, dim=1).flatten().cpu().numpy()
    value = v.item()

    std = prob.std()
    top5_moves = np.argsort(prob)[::-1][:5]  # индексы топ-5
    top5_list = [(idx // 9, idx % 9, prob[idx]) for idx in top5_moves]

    print(f"\n📊 {desc}")
    print(f"   Value: {value:+.3f}")
    print(f"   Policy std:  {std:.5f}")
    print(f"   Top 5 moves: ", end="")
    for r, c, p in top5_list:
        print(f"({r},{c}):{p:.3f} ", end="")
    print()

    return {
        'value': value,
        'policy': prob,
        'std': std,
        'top5_moves': [m[0]*9 + m[1] for m in top5_list]  # индексы топ-5
    }


def cosine_similarity(a, b):
    """Вычисляет косинусную близость между двумя векторами: (a · b) / (||a|| ||b||)"""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def test_inference():
    print("🔍 Тестируем поведение модели на разных позициях:")
    results = []

    # === Позиция 0: пустая доска ===
    board0 = create_empty_board()
    res0 = predict(model, board0, "Пустая доска")
    results.append(('empty', res0))

    # === Позиция 1: простая позиция ===
    board1 = create_empty_board()
    make_move(board1, (1, 1), 0)  # X
    make_move(board1, (0, 0), 1)  # O
    res1 = predict(model, board1, "После (1,1)-X, (0,0)-O")
    results.append(('simple', res1))

    # === Позиция 2: X почти выиграл в мини-поле ===
    board2 = create_empty_board()
    make_move(board2, (3, 3), 0)
    make_move(board2, (4, 4), 0)
    make_move(board2, (0, 0), 1)
    res2 = predict(model, board2, "X почти выиграл в центре (3,3), (4,4)")
    results.append(('x_threat', res2))

    # === Позиция 3: O почти выиграл ===
    board3 = create_empty_board()
    make_move(board3, (1, 0), 1)
    make_move(board3, (1, 1), 1)
    make_move(board3, (3, 3), 0)
    res3 = predict(model, board3, "O почти выиграл в строке (1,0)-(1,1)")
    results.append(('o_threat', res3))

    # === Позиция 4: почти конец игры ===
    board4 = create_empty_board()
    for r in range(3):
        for c in range(3):
            if not (r == 2 and c == 2):
                make_move(board4, (r, c), 0)
    make_move(board4, (8, 8), 1)
    res4 = predict(model, board4, "Одна клетка осталась в углу")
    results.append(('endgame', res4))

    print("\n" + "=" * 80)
    print("🔍 Анализ изменчивости предсказаний модели")

    values = [r['value'] for _, r in results]
    stds = [r['std'] for _, r in results]
    policies = [r['policy'] for _, r in results]

    # Разброс значений и std
    value_diff = np.ptp(values) > 1e-6
    std_diff = np.ptp(stds) > 1e-6

    # Косинусная близость и L2 между политиками
    cos_sims = []
    l2_dists = []
    n = len(policies)
    for i in range(n):
        for j in range(i + 1, n):
            cos_sim = cosine_similarity(policies[i], policies[j])
            l2_dist = np.linalg.norm(policies[i] - policies[j])
            cos_sims.append(cos_sim)
            l2_dists.append(l2_dist)

    avg_cos_sim = np.mean(cos_sims) if cos_sims else 1.0
    avg_l2_dist = np.mean(l2_dists) if l2_dists else 0.0

    policy_diff = avg_l2_dist > 1e-6

    print(f"   Разброс значений (value): {np.min(values)} .. {np.max(values)}")
    print(f"   Разброс std политики: {np.min(stds):.5f} .. {np.max(stds):.5f}")
    print(f"   Среднее L2-расстояние между политиками: {avg_l2_dist:.5f}")
    print(f"   Средняя косинусная схожесть: {avg_cos_sim:.5f}")

    # === Финальная оценка ===
    if value_diff or policy_diff:
        print("\n✅ УСПЕХ: Модель чувствительна к позициям — параметры меняются!")
    else:
        print("\n❌ ВНИМАНИЕ: Модель выдаёт почти одинаковые предсказания — возможно, она не обучена или заморожена.")

    # Проверка уникальности топ-5 ходов
    top5_sets = [set(res['top5_moves']) for _, res in results]
    unique_top5 = len([set(s) for s in top5_sets]) > 1
    if unique_top5:
        print("✅ Топ-5 ходов различается — модель адаптируется к позициям.")
    else:
        print("⚠️  Топ-5 ходов везде одинаков — подозрительно.")

    print("=" * 80)