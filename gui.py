# gui.py
import tkinter as tk
from tkinter import messagebox

import torch

from game_logic import *
from mcts import mcts_search, MCTSNode
from model import UltimateTicTacToeNet


class UltimateTicTacToeGUI:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        self.root.title("Ultimate Tic-Tac-Toe")
        self.root.resizable(False, False)

        self.setup_menu()

    def setup_menu(self):
        menu_frame = tk.Frame(self.root, padx=20, pady=20)
        menu_frame.pack(expand=True)

        tk.Label(menu_frame, text="Ultimate Tic-Tac-Toe", font=("Arial", 18, "bold")).pack(pady=10)

        tk.Label(menu_frame, text="Выберите режим:", font=("Arial", 12)).pack(pady=5)
        self.lock_var = tk.BooleanVar(value=True)
        tk.Radiobutton(menu_frame, text="С блокировкой выигранных полей", variable=self.lock_var, value=True).pack()
        tk.Radiobutton(menu_frame, text="Без блокировки", variable=self.lock_var, value=False).pack()

        tk.Label(menu_frame, text="Кто ходит первым?", font=("Arial", 12)).pack(pady=5)
        self.first_var = tk.StringVar(value="human")
        tk.Radiobutton(menu_frame, text="Я", variable=self.first_var, value="human").pack()
        tk.Radiobutton(menu_frame, text="AI", variable=self.first_var, value="ai").pack()

        tk.Button(menu_frame, text="Начать игру", command=self.start_game, bg="lightblue", font=("Arial", 12)).pack(
            pady=20)

    def start_game(self):
        self.lock_won_boxes = self.lock_var.get()
        self.setup_game_ui()

    def setup_game_ui(self):
        for widget in self.root.winfo_children():
            widget.destroy()

        self.board = create_empty_board()
        self.current_player = 1  # Человек — O
        self.allowed_mini_board = None
        self.move_history = []

        self.human_first = self.first_var.get() == "human"
        if not self.human_first:
            self.current_player = 0  # AI ходит первым

        self.create_board_ui()
        self.update_display()

        if not self.human_first:
            self.root.after(500, self.ai_move)

    def create_board_ui(self):
        main_frame = tk.Frame(self.root, bg="black")
        main_frame.pack(padx=10, pady=10)

        self.buttons = [[None for _ in range(9)] for _ in range(9)]
        self.mini_labels = [[None for _ in range(3)] for _ in range(3)]

        for br in range(3):
            for bc in range(3):
                mini_frame = tk.Frame(main_frame, bg="black", bd=2, relief="solid")
                mini_frame.grid(row=br, column=bc, padx=2, pady=2)

                lbl = tk.Label(mini_frame, text="", font=("Arial", 12), width=2, height=1, bg="lightgray")
                lbl.grid(row=3, column=0, columnspan=3)
                self.mini_labels[br][bc] = lbl

                for sr in range(3):
                    for sc in range(3):
                        r, c = br * 3 + sr, bc * 3 + sc
                        btn = tk.Button(mini_frame, text="", font=("Arial", 16), width=2, height=1, bg="white",
                                        command=lambda row=r, col=c: self.human_move(row, col))
                        btn.grid(row=sr, column=sc, padx=1, pady=1)
                        self.buttons[r][c] = btn

        ctrl_frame = tk.Frame(self.root)
        ctrl_frame.pack(pady=10)

        self.info_label = tk.Label(ctrl_frame, text="Твой ход!", font=("Arial", 14))
        self.info_label.grid(row=0, column=0, columnspan=2, pady=5)

        tk.Button(ctrl_frame, text="🔄 Перезапуск", command=self.start_game).grid(row=1, column=1)

    def update_display(self):
        mini_states = get_mini_board_states(self.board)
        for r in range(9):
            for c in range(9):
                char = "X" if self.board[0, r, c] == 1 else "O" if self.board[1, r, c] == 1 else ""
                color = 'blue' if char == 'X' else 'red'
                self.buttons[r][c].config(text=char, fg=color, disabledforeground=color)

                bg = "white"
                br, bc = r // 3, c // 3
                if self.allowed_mini_board is None or self.allowed_mini_board == (br, bc):
                    bg = "lightyellow"
                if mini_states[br, bc] != -1:
                    bg = "lightgray"
                self.buttons[r][c].config(bg=bg, state=tk.DISABLED if char else tk.NORMAL)

        for br in range(3):
            for bc in range(3):
                w = mini_states[br, bc]
                if w == 0:
                    self.mini_labels[br][bc].config(text="X", fg="blue")
                elif w == 1:
                    self.mini_labels[br][bc].config(text="O", fg="red")
                elif w == 2:
                    self.mini_labels[br][bc].config(text="●", fg="gray")
                else:
                    self.mini_labels[br][bc].config(text="")

    def human_move(self, r, c):
        print(f"\n👤 ЧЕЛОВЕК делает ход: ({r}, {c})")

        if not is_move_legal(self.board, (r, c), self.allowed_mini_board, self.lock_won_boxes):
            print(f"❌ Ход ({r}, {c}) нелегален! allowed_mini_board = {self.allowed_mini_board}")
            return

        make_move(self.board, (r, c), self.current_player)
        print(f"✅ Ход ({r}, {c}) выполнен")

        # Обновляем allowed_mini_board
        next_br, next_bc = r % 3, c % 3
        if is_mini_board_won_or_full(self.board, next_br, next_bc):
            self.allowed_mini_board = None
            print(f"🔄 Следующий ход: в ЛЮБОЕ открытое поле (поле ({next_br}, {next_bc}) занято)")
        else:
            self.allowed_mini_board = (next_br, next_bc)
            print(f"🔄 Следующий ход: в малое поле ({next_br}, {next_bc})")

        self.update_display()
        self.current_player = 0  # передаём ход ИИ
        self.root.after(100, self.ai_move)

    def ai_move(self):
        print(f"\n🤖 ИИ ДЕЛАЕТ ХОД")
        print(f"📍 allowed_mini_board: {self.allowed_mini_board or 'любое'}")

        # Проверка легальных ходов
        legal_moves = get_legal_moves(self.board, self.allowed_mini_board, self.lock_won_boxes)
        print(f"🔢 Найдено легальных ходов: {len(legal_moves)}")
        if len(legal_moves) == 0:
            print("❌ Нет легальных ходов!")
            return

        # Создаём корневой узел
        root_node = MCTSNode(
            self.board.copy(),
            player=0,
            allowed_mini_board=self.allowed_mini_board,
            lock_won_boxes=self.lock_won_boxes
        )
        print(f"🧠 MCTS: запуск с {50} симуляциями...")

        try:
            move = mcts_search(self.model, root_node, num_simulations=50)
            print(f"🔍 MCTS завершён")
        except Exception as e:
            print(f"💥 Ошибка в MCTS: {e}")
            import traceback
            traceback.print_exc()
            return

        if move is None:
            print("❌ MCTS вернул None — используем первый легальный ход")
            move = legal_moves[0]

        print(f"🎉 ИИ выбрал ход: {move}")

        # Проверка: можно ли сделать ход
        if not is_move_legal(self.board, move, self.allowed_mini_board, self.lock_won_boxes):
            print(f"❌ Ход {move} нелегален! Это ошибка логики.")
            return

        # Делаем ход
        make_move(self.board, move, 0)
        print(f"✅ ИИ походил: {move}")

        # Обновляем allowed_mini_board
        next_br, next_bc = move[0] % 3, move[1] % 3
        if is_mini_board_won_or_full(self.board, next_br, next_bc):
            self.allowed_mini_board = None
            print(f"🔄 Следующий ход: в ЛЮБОЕ открытое поле")
        else:
            self.allowed_mini_board = (next_br, next_bc)
            print(f"🔄 Следующий ход: в малое поле ({next_br}, {next_bc})")

        # Обновляем интерфейс
        self.current_player = 1
        self.update_display()
        self.info_label.config(text="Твой ход (O)")

        # Проверяем конец игры
        winner, over = is_game_over(self.board, self.lock_won_boxes)
        if over:
            result = "AI победил!" if winner == 0 else "Ты победил!" if winner == 1 else "Ничья!"
            print(f"🏁 ИГРА ОКОНЧЕНА: {result}")
            self.end_game(winner)

    def end_game(self, winner):
        msg = ["AI победил!", "Ты победил!", "Ничья!"][winner if winner != -1 else 2]
        messagebox.showinfo("Конец", msg)


# === ЗАГРУЗКА МОДЕЛИ И ЗАПУСК ===
if __name__ == "__main__":
    # 1. Создаём модель
    model = UltimateTicTacToeNet()
    # 2. Выбираем устройство
    device = torch.device("cpu")  # или "cuda"
    # 3. Переносим модель на устройство
    model = model.to(device)
    # 4. Загружаем веса
    model.load_state_dict(torch.load("utt_model_final.pth", map_location=device, weights_only=True))
    # 5. Переводим в режим инференса
    model.eval()

    root = tk.Tk()
    app = UltimateTicTacToeGUI(root, model)
    root.mainloop()
