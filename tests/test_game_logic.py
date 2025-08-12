import pytest

from game_logic import *


@pytest.fixture
def empty_board():
    """Фикстура: пустая доска 2x9x9"""
    return create_empty_board()


@pytest.fixture
def mini_3x3():
    """Фикстура: пустая мини-доска 2x3x3"""
    return np.zeros((2, 3, 3))


# === Тесты с параметризацией ===

@pytest.mark.parametrize("move, expected_coords", [
    ((0, 0), (0, 0)),
    ((1, 2), (0, 0)),
    ((3, 3), (1, 1)),
    ((8, 8), (2, 2)),
])
def test_get_mini_board_coords_param(move, expected_coords):
    assert get_mini_board_coords(move) == expected_coords


@pytest.mark.parametrize("player, expected_winner", [
    (0, 0),
    (1, 1),
])
def test_check_mini_winner_row_victory(mini_3x3, player, expected_winner):
    mini_3x3[player, 0, :] = 1  # строка 0
    assert check_mini_winner(mini_3x3) == expected_winner


@pytest.mark.parametrize("player, expected_winner", [
    (0, 0),
    (1, 1),
])
def test_check_mini_winner_col_victory(mini_3x3, player, expected_winner):
    mini_3x3[player, :, 1] = 1  # столбец 1
    assert check_mini_winner(mini_3x3) == expected_winner


@pytest.mark.parametrize("player, expected_winner", [
    (0, 0),
    (1, 1),
])
def test_check_mini_winner_diag_main(mini_3x3, player, expected_winner):
    mini_3x3[player, 0, 0] = 1
    mini_3x3[player, 1, 1] = 1
    mini_3x3[player, 2, 2] = 1
    assert check_mini_winner(mini_3x3) == expected_winner


@pytest.mark.parametrize("player, expected_winner", [
    (0, 0),
    (1, 1),
])
def test_check_mini_winner_diag_anti(mini_3x3, player, expected_winner):
    mini_3x3[player, 0, 2] = 1
    mini_3x3[player, 1, 1] = 1
    mini_3x3[player, 2, 0] = 1
    assert check_mini_winner(mini_3x3) == expected_winner


@pytest.mark.parametrize("coords, player", [
    ((0, 0), 0),
    ((4, 5), 1),
    ((8, 8), 0),
])
def test_make_move_and_is_cell_occupied(empty_board, coords, player):
    make_move(empty_board, coords, player)
    assert is_cell_occupied(empty_board, *coords)
    r, c = coords
    other_player = 1 - player
    assert empty_board[other_player, r, c] == 0


@pytest.mark.parametrize("move", [
    (-1, 0), (9, 0), (0, 9), (0, -1)
])
def test_is_move_legal_out_of_bounds(empty_board, move):
    print("mini_states:", get_mini_board_states(empty_board))
    assert is_move_legal(empty_board, move, None) is False


@pytest.mark.parametrize("allowed_mini, legal_move, illegal_move", [
    ((0, 0), (1, 2), (3, 4)),
    ((1, 1), (4, 5), (0, 0)),
    ((2, 2), (6, 7), (1, 1)),
])
def test_is_move_legal_allowed_mini_board(empty_board, allowed_mini, legal_move, illegal_move):
    print("mini_states:", get_mini_board_states(empty_board))
    # Проверяем, что ход в разрешённое поле — легален
    assert is_move_legal(empty_board, legal_move, allowed_mini)

    # И за его пределы — нет
    assert is_move_legal(empty_board, illegal_move, allowed_mini) is False

# === Тесты на макро-игру ===

@pytest.mark.parametrize("winner_player", [0, 1])
def test_check_game_winner_row(empty_board, winner_player):
    mini_states = np.full((3, 3), -1)
    mini_states[winner_player, :] = winner_player
    assert check_game_winner(mini_states) == winner_player


@pytest.mark.parametrize("winner_player", [0, 1])
def test_check_game_winner_col(empty_board, winner_player):
    mini_states = np.full((3, 3), -1)
    mini_states[:, winner_player] = winner_player
    assert check_game_winner(mini_states) == winner_player


@pytest.mark.parametrize("winner_player", [0, 1])
def test_check_game_winner_diag_main(empty_board, winner_player):
    mini_states = np.full((3, 3), -1)
    for i in range(3):
        mini_states[i, i] = winner_player
    assert check_game_winner(mini_states) == winner_player


@pytest.mark.parametrize("winner_player", [0, 1])
def test_check_game_winner_diag_anti(empty_board, winner_player):
    mini_states = np.full((3, 3), -1)
    for i in range(3):
        mini_states[i, 2 - i] = winner_player
    assert check_game_winner(mini_states) == winner_player


@pytest.mark.parametrize(
    "win_pattern, description",
    [
        (
            np.array([
                [2, 0, 1],
                [1, 2, 0],
                [0, 1, 2]
            ]),
            "Диагональ ничьих, остальные разные"
        ),
        (
            np.array([
                [0, 0, 1],
                [1, 1, 0],
                [0, 1, 0]
            ]),
            "Смешанные победы — нет 3 в ряд"
        ),
        (
            np.array([
                [2, 2, 2],
                [2, 2, 2],
                [2, 2, 2]
            ]),
            "Все мини-поля — ничьи (заполнены, но никто не выиграл)"
        )
    ],
    ids=[
        "draw_diag_draws",
        "draw_mixed_no_winner",
        "draw_all_mini_draws"
    ]
)
def test_is_game_over_draw(empty_board, win_pattern, description):
    """
    Тестируем, что is_game_over правильно определяет ничью
    при разных конфигурациях закрытых мини-полей.
    """
    print(f"\n🧪 Тест: {description}")
    print("Ожидаемая структура mini_states:")
    print(win_pattern)

    # Паттерны для мини-полей
    draw_pattern = [
        [1, 1, 0],
        [1, 0, 1],
        [0, 1, 1]
    ]  # X X O | O O X | X O X — реальная ничья

    for br in range(3):
        for bc in range(3):
            winner = win_pattern[br, bc]
            sub = empty_board[:, br*3:br*3+3, bc*3:bc*3+3]
            sub[:] = 0  # очищаем

            if winner == 2:
                # Реальная ничья: X X O
                #                O O X
                #                X O X
                moves_x = [(0,0), (0,1), (1,2), (2,0), (2,2)]
                moves_o = [(0,2), (1,0), (1,1), (2,1)]
                for r, c in moves_x:
                    sub[0, r, c] = 1
                for r, c in moves_o:
                    sub[1, r, c] = 1
            else:
                # Выигрыш по главной диагонали
                for i in range(3):
                    sub[winner, i, i] = 1

    # Проверяем, что mini_states совпадает с ожидаемым
    actual_mini_states = get_mini_board_states(empty_board)
    print("Фактические mini_states:")
    print(actual_mini_states)

    # Проверяем, что для паттерна с 2 — check_mini_winner вернул -1
    for br in range(3):
        for bc in range(3):
            if win_pattern[br, bc] == 2:
                sub = empty_board[:, br*3:br*3+3, bc*3:bc*3+3]
                assert check_mini_winner(sub) == -1, f"Мини-поле ({br},{bc}) не должно быть выиграно"
                assert is_mini_board_full(empty_board, br, bc), f"Мини-поле ({br},{bc}) должно быть заполнено"

    assert (actual_mini_states == win_pattern).all(), "mini_states не совпадает с ожидаемым"

    # Проверяем is_game_over
    winner, game_over = is_game_over(empty_board)
    assert winner == -1
    assert game_over is True

def test_check_mini_winner_no_winner():
    sub = np.zeros((2, 3, 3))
    # X X .
    # O O .
    # . . .
    sub[0,0,0] = 1
    sub[0,0,1] = 1
    sub[1,1,0] = 1
    sub[1,1,1] = 1

    assert check_mini_winner(sub) == -1

def test_check_mini_winner_returns_minus1_and_is_mini_board_full_returns_true():
    """
    Тестируем, что:
    - check_mini_winner возвращает -1 (никто не выиграл)
    - is_mini_board_full возвращает True (поле заполнено)
    - get_mini_board_states помечает поле как 2 (ничья)
    """
    # Создаём мини-доску 2x3x3
    sub = np.zeros((2, 3, 3))

    # Заполняем как "ничью": нет 3 в ряд, но все клетки заняты
    # Пример:
    # X X O
    # O O X
    # X O X
    moves_x = [(0,0), (0,1), (1,2), (2,0), (2,2)]
    moves_o = [(0,2), (1,0), (1,1), (2,1)]

    for r, c in moves_x:
        sub[0, r, c] = 1  # X
    for r, c in moves_o:
        sub[1, r, c] = 1  # O

    # Проверяем, что никто не выиграл
    winner = check_mini_winner(sub)
    assert winner == -1, f"Ожидалось -1, получено {winner}"

    # Создаём полную доску 2x9x9 и вставляем наше мини-поле (0,0)
    board = create_empty_board()
    board[:, 0:3, 0:3] = sub  # мини-поле (0,0)

    # Проверяем, что мини-поле (0,0) заполнено
    assert is_mini_board_full(board, 0, 0), "Мини-поле должно быть заполнено"

    # Проверяем, что get_mini_board_states помечает его как 2
    mini_states = get_mini_board_states(board)
    assert mini_states[0, 0] == 2, f"Ожидалось 2 (ничья), получено {mini_states[0, 0]}"

    # Дополнительно: убедимся, что другие поля -1
    assert (mini_states[1:, :] == -1).all(), "Остальные мини-поля должны быть открыты"


def test_is_game_over_in_progress(empty_board):
    winner, game_over = is_game_over(empty_board)
    assert winner == -1
    assert not game_over


def test_get_next_allowed_mini_board():
    assert get_next_allowed_mini_board((4, 5)) == (1, 2)
