import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Остаточный блок с BatchNorm и ReLU"""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        residual = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual  # Skip connection
        out = self.relu(out)
        return out


class UltimateTicTacToeNet(nn.Module):
    """
    Улучшенная сеть с 10 ResBlocks для Ultimate Tic-Tac-Toe
    Вход: (batch, 2, 9, 9)
    Выход: policy (81,), value (-1 to 1)
    """

    def __init__(self):
        super().__init__()
        self.conv_block = self._conv_bn_relu(2, 128, 3)
        self.res_blocks = nn.Sequential(*[ResBlock(128) for _ in range(10)])

        # Политика: 81 возможных ходов
        self.policy_head = nn.Sequential(
            self._conv_bn_relu(128, 2, 1),
            nn.Flatten(),
            nn.Linear(81 * 2, 81)
        )

        # Значение: оценка позиции от -1 до 1
        self.value_head = nn.Sequential(
            self._conv_bn_relu(128, 1, 1),
            nn.Flatten(),
            nn.Linear(81, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh()
        )

    def _conv_bn_relu(self, in_channels, out_channels, kernel_size):
        """Вспомогательная функция для создания слоя"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv_block(x)
        x = self.res_blocks(x)

        policy = self.policy_head(x)
        value = self.value_head(x)

        return F.log_softmax(policy, dim=1), value