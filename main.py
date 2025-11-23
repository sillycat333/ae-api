import joblib
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from torch import nn


class Autoencoder(nn.Module):
   def __init__(self, input_dim):
       super(Autoencoder, self).__init__()
       self.encoder = nn.Sequential(
           nn.Linear(input_dim, 2),
           nn.ReLU()
       )
       self.decoder = nn.Sequential(
           nn.Linear(2, input_dim),
           nn.Sigmoid()
       )
   def forward(self, x):
       encoded = self.encoder(x)
       decoded = self.decoder(encoded)
       return decoded

class ModelInput(BaseModel):
    suhu: float
    ph: float
    tds: float


app = FastAPI()
input_dim = 3 
model = Autoencoder(input_dim)
model.load_state_dict(torch.load('model.pth'))
model.eval() 
scaler = joblib.load('scaler.pkl')


@app.post("/predict")
async def predict(data: ModelInput):
    new_data = pd.DataFrame([
        [data.suhu, data.ph, data.tds],
    ])
    
    print("Data raw:\n", new_data.values)

    new_data_scaled = scaler.transform(new_data.values)
    
    inputs = torch.tensor(new_data_scaled, dtype=torch.float32)
    
    with torch.no_grad():
        reconstructed = model(inputs)
        mse = torch.mean((inputs - reconstructed)**2, dim=1)
       
    res = []
    for _, error in enumerate(mse):
        res.append(error.item())

    return {"error": res}
