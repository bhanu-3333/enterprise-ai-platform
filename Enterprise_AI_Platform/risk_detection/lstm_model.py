import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Tuple, List
from config import logger

class PyTorchLSTM(nn.Module):
    """
    Standard PyTorch Recurrent LSTM Neural Network for sequence-like classification.
    """
    def __init__(self, input_dim: int, hidden_dim: int = 16, num_layers: int = 1):
        super(PyTorchLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # LSTM Layer (batch_first=True)
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True
        )
        
        # Fully Connected layer
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward propagation.
        Input x shape: [batch_size, sequence_length, input_dim]
        """
        # LSTM output shapes:
        # out: tensor of shape [batch_size, seq_length, hidden_dim]
        # hn, cn: tensors of shape [num_layers, batch_size, hidden_dim]
        out, (hn, cn) = self.lstm(x)
        
        # Extract the activation from the last sequence time step
        last_step = out[:, -1, :]
        
        # Fully connected projection followed by Sigmoid
        logits = self.fc(last_step)
        return self.sigmoid(logits)

class LSTMModelTrainer:
    """
    Handles fitting and evaluating PyTorchLSTM models.
    """
    def __init__(self, input_dim: int, lr: float = 0.01, epochs: int = 20):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = PyTorchLSTM(input_dim=input_dim).to(self.device)
        self.lr = lr
        self.epochs = epochs
        self.criterion = nn.BCELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

    def fit(self, X: np.ndarray, y: np.ndarray) -> List[float]:
        """
        Trains the LSTM model.
        Input shape X: [batch_size, features] -> reshaped internally to [batch_size, 1, features]
        """
        self.model.train()
        losses: List[float] = []
        
        # Reshape X to sequence layout: [batch_size, seq_len=1, features]
        X_seq = np.expand_dims(X, axis=1)
        
        # Convert to PyTorch Tensors
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(y, dtype=torch.float32).view(-1, 1).to(self.device)
        
        logger.info(f"Training PyTorch LSTM on device: {self.device}")
        
        for epoch in range(self.epochs):
            self.optimizer.zero_grad()
            outputs = self.model(X_tensor)
            loss = self.criterion(outputs, y_tensor)
            loss.backward()
            self.optimizer.step()
            
            losses.append(float(loss.item()))
            if (epoch + 1) % max(1, self.epochs // 5) == 0:
                logger.info(f"LSTM Epoch {epoch+1}/{self.epochs} - Loss: {loss.item():.4f}")
                
        return losses

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Estimates fraud likelihood scores.
        """
        self.model.eval()
        X_seq = np.expand_dims(X, axis=1)
        X_tensor = torch.tensor(X_seq, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            outputs = self.model(X_tensor)
            return outputs.cpu().numpy()

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        Predicts fraud labels (0 or 1).
        """
        probs = self.predict_proba(X)
        return (probs >= threshold).astype(float)
