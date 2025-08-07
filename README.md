# Ultimate Tic-Tac-Toe с ИИ на PyTorch

## Описание
Игра Ultimate Tic-Tac-Toe с искусственным интеллектом, 
обученным с помощью глубокого обучения и MCTS.

## Архитектура
```mermaid
graph TD
    A["Input: (2, 9, 9)\nPlayer O: channel 0\nPlayer X: channel 1"] --> B["Initial Block\nConv2D(2->128, 3x3)\nBatchNorm + ReLU"]

    B --> C[ResBlock 1]
    C --> D[ResBlock 2]
    D --> E[...]
    E --> F[ResBlock 10]

    F --> G["Policy Head"]
    F --> H["Value Head"]

    G --> I["Conv2D(128->2, 1x1)"]
    I --> J["Flatten (81)"]
    J --> K["Linear(81->81)"]
    K --> L["log_softmax\nOutput: (81,)"]

    H --> M["Conv2D(128->1, 1x1)"]
    M --> N["Flatten (81)"]
    N --> O["Linear(81->64)"]
    O --> P["ReLU"]
    P --> Q["Linear(64->1)"]
    Q --> R["Tanh\nOutput: (1,)"]

    style A fill:#f9f,stroke:#333
    style L fill:#bbf,stroke:#333,color:#fff
    style R fill:#f96,stroke:#333,color:#fff
```

### 🧠 Общая архитектура обучения
Проект использует обучение через самоигру (self-play) 
с использованием MCTS + Deep Learning, как в AlphaZero.

Процесс состоит из двух фаз:
- Сбор данных через MCTS и self-play
- Обучение нейросети на собранных данных

### 🔁 Этап 1: Сбор данных (self-play + MCTS)
1. Self-Play: ИИ играет сам с собой
- Начинается с пустой доски
- Два экземпляра одной и той же модели играют друг против друга
- После каждого хода записывается:
  - Состояние доски
  - Политика (policy) — вероятности ходов, предсказанные MCTS
  - Победитель партии

## 🎯 Этап 2: Обучение нейросети

После N партий (например, 1000) собирается **батч данных**:

```python
data = [
    (board_1, mcts_policy_1, game_winner),
    (board_2, mcts_policy_2, game_winner),
    ...
]
```

### 1. **Целевые значения (targets)**

Для каждого `board`:
- `target_policy` = политика из MCTS
- `target_value` = результат всей партии (1, -1, 0)

---

### 2. **Прямой проход (forward pass)**

```python
model.train()
board_tensor = torch.tensor(board, dtype=torch.float32).unsqueeze(0)
predicted_policy, predicted_value = model(board_tensor)
```

---

### 3. **Функция потерь (loss function)**

```python
loss_policy = cross_entropy_loss(predicted_policy, target_policy)
loss_value = mse_loss(predicted_value.squeeze(), target_value)
total_loss = loss_policy + loss_value
```

#### 🔧 Почему так?

| Слой | Функция потерь | Обоснование |
|------|----------------|-----------|
| **Policy Head** | `CrossEntropyLoss` | Модель должна предсказывать **распределение вероятностей** ходов |
| **Value Head** | `MSELoss` | Модель должна предсказывать **оценку позиции** от -1 до +1 |

---

### 4. **Обратное распространение (backpropagation)**

```python
optimizer.zero_grad()
total_loss.backward()
optimizer.step()
```

→ Веса модели корректируются, чтобы **лучше предсказывать**:
- Политику MCTS
- Результат игры

### Python-часть
- `model.py`: Нейросеть на основе ResNet для предсказания ходов
- `mcts.py`: Реализация Monte Carlo Tree Search
- `game_logic.py`: Логика игры Ultimate Tic-Tac-Toe
- `train_ai.py`: Обучение ИИ через self-play
- `export_model.py`: Экспорт модели в TorchScript для Android

## Особенности
- Два режима игры: с блокировкой выигранных полей и без
- Случайный выбор первого хода и стороны (X/O)
- Адаптивный ИИ с обучением через self-play

## Требования
### Python
- Python 3.11+
- PyTorch 2.5.1+
- NumPy

## Установка и запуск
### 1. Создание окружения
```bash
conda env create -f environment.yml
conda activate UltimateTicTacToePytorch
```
### 1. Обучение модели
```bash
python train_ai.py
python export_model.py
```