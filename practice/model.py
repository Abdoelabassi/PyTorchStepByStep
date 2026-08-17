import torch
import torch.nn as nn



class CanLinearClassifier(nn.Module):
    """ Linear Regressor for BC classifier """
    def __init__(self):
        super().__init__()


        self.linear1 = nn.Linear(30, 30)
        self.linear2 = nn.Linear(30, 134)
        self.relu1 = nn.ReLU()
        self.linear3 = nn.Linear(134, 2)
        self.sigmoid = nn.Sigmoid()
        



    def forward(self, x: torch.tensor):
        x = self.linear1(x)
        x = self.linear2(x)
        x  = self.relu1(x)
        x = self.linear3(x)
        x = self.sigmoid(x)
        return x
        
        
        