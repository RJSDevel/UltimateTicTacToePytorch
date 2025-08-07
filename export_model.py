# export_models.py
import torch
from model import UltimateTicTacToeNet

device = torch.device("cpu")

# Экспорт модели с блокировкой
model = UltimateTicTacToeNet().to(device)
model.load_state_dict(torch.load("utt_model_lock_final.pth", map_location=device, weights_only=True))
model.eval()

example_input = torch.rand(1, 2, 9, 9)
traced_model = torch.jit.trace(model, example_input)
traced_model.save("utt_model_lock.pt")
print("✅ Модель с блокировкой экспортирована: utt_model_lock.pt")

# Экспорт модели без блокировки
model.load_state_dict(torch.load("utt_model_unlocked_final.pth", map_location=device, weights_only=True))
traced_model = torch.jit.trace(model, example_input)
traced_model.save("utt_model_unlocked.pt")
print("✅ Модель без блокировки экспортирована: utt_model_unlocked.pt")