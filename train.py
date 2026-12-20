import torch
import torch.nn as nn
import json

from torch.utils.data import DataLoader
from dataset import StoryDataset
from model import LSTMLanguageModel


def train():
    pass

def main():
    
    epoch = 15
    learning_rate = 0.001
    batch_size = 32
    seq_length = 64
    
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    

if __name__ == "__main__":
    main()