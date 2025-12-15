import os
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import MNIST
import pytorch_lightning as pl
from pytorch_lightning import seed_everything

# 講義のポイント：関数やメソッドに型ヒント(Type Hints)をつける
class MNISTModel(pl.LightningModule):
    def __init__(self, hidden_dim: int = 128, learning_rate: float = 1e-3):
        super().__init__()
        self.save_hyperparameters()
        self.l1 = nn.Linear(28 * 28, hidden_dim)
        self.l2 = nn.Linear(hidden_dim, 10)

    # 引数と戻り値の型を明記する
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = torch.relu(self.l1(x))
        x = torch.relu(self.l2(x))
        return F.log_softmax(x, dim=1)

    def training_step(self, batch: tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        x, y = batch
        logits = self(x)
        loss = F.nll_loss(logits, y)
        self.log("train_loss", loss)
        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.hparams.learning_rate)

def main():
    # 講義のポイント：乱数を固定して実験の再現性を担保する
    seed_everything(42, workers=True)

    # データセットの準備
    # 講義のポイント：絶対パスを使わず、相対パスやos.getcwd()を使う
    dataset = MNIST(os.getcwd(), train=True, download=True, transform=transforms.ToTensor())
    train_loader = DataLoader(dataset, batch_size=32)

    # モデルの定義
    model = MNISTModel()

    # 学習
    trainer = pl.Trainer(max_epochs=1, accelerator="auto", devices=1)
    trainer.fit(model, train_loader)

if __name__ == "__main__":
    main()