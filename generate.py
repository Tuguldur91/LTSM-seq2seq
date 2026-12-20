import torch
from model import LSTMLanguageModel

device = torch.device("cpu")

model = LSTMLanguageModel().to(device)

model.load_state_dict(
    torch.load("models/model.pth", map_location=device, weights_only=True)
)

model.eval()

print("Model loaded successfully!")
