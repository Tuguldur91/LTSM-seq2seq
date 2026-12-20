import torch
from torch.utils.data import Dataset

class StoryDataset(Dataset):
    def __init__(self, stories, seq_length=64):
        self.seq_length = seq_length
        self.samples = []
        
        for story in stories:
            for start in range(0, len(story) - 1, seq_length):
                chunk = story[start : start + seq_length + 1]
                
                X = chunk[:-1]
                Y = chunk[1:]
                
                padding = seq_length - len(X)
                
                X = X + [0] * padding
                Y = Y + [0] * padding                
                self.samples.append((X, Y))
                
                

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        X, Y = self.samples[idx]
        return (
            torch.tensor(X, dtype=torch.long),
            torch.tensor(Y, dtype=torch.long)
        )
    

    