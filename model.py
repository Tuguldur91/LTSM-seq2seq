import torch
import torch.optim as optim
import torch.nn as nn

class LSTMLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Embedding(
            num_embeddings=5004,
            embedding_dim=128,
            padding_idx=0
        )
        self.fc2 = nn.LSTM(
            input_size=128,
            hidden_size=256,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.fc3 = nn.Linear(
            in_features=256,
            out_features=5004
        )

    def forward(self, x):
        x = self.fc1(x)
        x, (h_n, c_n) = self.fc2(x)
        x = self.fc3(x)

        return x
    
    

model = LSTMLanguageModel()

X = torch.randint(0, 5004, (32, 64))

logits = model(X)

print(logits.shape)
