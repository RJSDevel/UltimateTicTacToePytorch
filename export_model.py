import torch
from model import UltimateTicTacToeNet

device = torch.device("cpu")

# Экспорт модели с блокировкой
model_lock = UltimateTicTacToeNet().to(device)
model_lock.load_state_dict(torch.load("utt_model_final_1.pth", map_location=device, weights_only=False))
model_lock.eval()

example_input = torch.rand(1, 2, 9, 9)
traced_lock = torch.jit.trace(model_lock, example_input)
traced_lock.save("utt_model.pt")
print("✅ Модель экспортирована: utt_model.pt")
