import numpy as np
from typing import List, Dict, Tuple, Any
from config import logger

class Activation:
    """
    Activation functions and their derivatives.
    """
    @staticmethod
    def sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    @staticmethod
    def sigmoid_derivative(a: np.ndarray) -> np.ndarray:
        # a is the output of the sigmoid function
        return a * (1.0 - a)

    @staticmethod
    def relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    @staticmethod
    def relu_derivative(a: np.ndarray) -> np.ndarray:
        # a is the output of the relu function
        return (a > 0).astype(float)

    @staticmethod
    def tanh(x: np.ndarray) -> np.ndarray:
        return np.tanh(x)

    @staticmethod
    def tanh_derivative(a: np.ndarray) -> np.ndarray:
        # a is the output of the tanh function
        return 1.0 - np.square(a)

    @classmethod
    def get(cls, name: str) -> Tuple[Any, Any]:
        name_lower = name.lower()
        if name_lower == "sigmoid":
            return cls.sigmoid, cls.sigmoid_derivative
        elif name_lower == "relu":
            return cls.relu, cls.relu_derivative
        elif name_lower == "tanh":
            return cls.tanh, cls.tanh_derivative
        else:
            raise ValueError(f"Activation function '{name}' is not supported.")

class Perceptron:
    """
    Single-layer Perceptron classifier implemented in NumPy.
    """
    def __init__(self, input_dim: int, lr: float = 0.01, epochs: int = 100):
        self.lr: float = lr
        self.epochs: int = epochs
        # Initialize weights and bias to zeros or small random numbers
        self.weights: np.ndarray = np.zeros(input_dim)
        self.bias: float = 0.0
        
    def fit(self, X: np.ndarray, y: np.ndarray) -> List[float]:
        """
        Fits the Perceptron model using the Perceptron learning rule.
        y must be binary: 0 or 1.
        """
        losses: List[float] = []
        n_samples = X.shape[0]
        
        for epoch in range(self.epochs):
            errors = 0
            epoch_loss = 0.0
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                # Binary step function
                y_predicted = 1.0 if linear_output >= 0.0 else 0.0
                
                # Update rule
                update = self.lr * (y[idx] - y_predicted)
                self.weights += update * x_i
                self.bias += update
                
                errors += int(update != 0.0)
                epoch_loss += (y[idx] - y_predicted) ** 2
                
            losses.append(epoch_loss / n_samples)
            if errors == 0:
                logger.info(f"Perceptron converged at epoch {epoch + 1}")
                break
                
        return losses

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict labels for input samples.
        """
        linear_output = np.dot(X, self.weights) + self.bias
        return np.where(linear_output >= 0.0, 1.0, 0.0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Estimate pseudo-probabilities using sigmoid of the decision values.
        """
        linear_output = np.dot(X, self.weights) + self.bias
        return Activation.sigmoid(linear_output)

class MultiLayerPerceptron:
    """
    Custom Multi-Layer Perceptron (MLP) implementation in NumPy
    supporting multiple layers, custom activations, and backpropagation optimizers.
    """
    def __init__(
        self,
        layers: List[int],
        activation: str = "sigmoid",
        optimizer: str = "sgd",
        lr: float = 0.01,
        epochs: int = 100,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8
    ):
        self.layers: List[int] = layers
        self.activation_name: str = activation
        self.optimizer_name: str = optimizer.lower()
        self.lr: float = lr
        self.epochs: int = epochs
        
        # Optimization hyperparameters (Adam / RMSProp)
        self.beta1: float = beta1
        self.beta2: float = beta2
        self.epsilon: float = epsilon
        
        # Get activation functions
        self.act_func, self.act_deriv = Activation.get(activation)
        
        # Initialize network parameters (Weights and Biases)
        self.weights: List[np.ndarray] = []
        self.biases: List[np.ndarray] = []
        self._initialize_weights()
        
        # Initialize optimizer moments
        self.v_w: List[np.ndarray] = [np.zeros_like(w) for w in self.weights]
        self.v_b: List[np.ndarray] = [np.zeros_like(b) for b in self.biases]
        self.m_w: List[np.ndarray] = [np.zeros_like(w) for w in self.weights]
        self.m_b: List[np.ndarray] = [np.zeros_like(b) for b in self.biases]
        
        self.t: int = 0  # time step for Adam

    def _initialize_weights(self) -> None:
        """
        Initializes weights using Xavier (He/Glorot) style initialization based on activation.
        """
        np.random.seed(42)  # For reproducibility
        for i in range(len(self.layers) - 1):
            n_in = self.layers[i]
            n_out = self.layers[i+1]
            
            # Xavier/He initialization factors
            if self.activation_name.lower() == "relu":
                factor = np.sqrt(2.0 / n_in)
            else:
                factor = np.sqrt(1.0 / n_in)
                
            w = np.random.randn(n_in, n_out) * factor
            b = np.zeros((1, n_out))
            
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, X: np.ndarray) -> List[np.ndarray]:
        """
        Computes forward propagation through the network.
        
        Returns:
            List of activations at each layer including the input layer.
        """
        activations = [X]
        a = X
        
        # Hidden Layers (using chosen activation)
        for i in range(len(self.weights) - 1):
            z = np.dot(a, self.weights[i]) + self.biases[i]
            a = self.act_func(z)
            activations.append(a)
            
        # Output Layer (binary classification uses Sigmoid)
        z_out = np.dot(a, self.weights[-1]) + self.biases[-1]
        a_out = Activation.sigmoid(z_out)
        activations.append(a_out)
        
        return activations

    def backward(self, activations: List[np.ndarray], y: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        """
        Computes gradients of loss w.r.t weights and biases using backpropagation.
        """
        n_samples = y.shape[0]
        y_reshaped = y.reshape(-1, 1)
        
        dw_list = []
        db_list = []
        
        # Loss derivative at output layer (Binary Cross-Entropy loss derivative)
        # Loss w.r.t z_out is (a_out - y)
        delta = (activations[-1] - y_reshaped) / n_samples
        
        # Loop backward from output layer to input layer
        for i in range(len(self.weights) - 1, -1, -1):
            # Gradient w.r.t weights and biases
            dw = np.dot(activations[i].T, delta)
            db = np.sum(delta, axis=0, keepdims=True)
            
            dw_list.insert(0, dw)
            db_list.insert(0, db)
            
            if i > 0:
                # Backpropagate delta to previous layer
                delta = np.dot(delta, self.weights[i].T) * self.act_deriv(activations[i])
                
        return dw_list, db_list

    def _update_parameters(self, dw_list: List[np.ndarray], db_list: List[np.ndarray]) -> None:
        """
        Updates weights and biases based on chosen optimizer (SGD, Adam, RMSProp).
        """
        self.t += 1
        
        for i in range(len(self.weights)):
            dw = dw_list[i]
            db = db_list[i]
            
            if self.optimizer_name == "sgd":
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db
                
            elif self.optimizer_name == "rmsprop":
                # v = beta2 * v + (1 - beta2) * dw^2
                self.v_w[i] = self.beta2 * self.v_w[i] + (1 - self.beta2) * np.square(dw)
                self.v_b[i] = self.beta2 * self.v_b[i] + (1 - self.beta2) * np.square(db)
                
                # update
                self.weights[i] -= (self.lr / (np.sqrt(self.v_w[i]) + self.epsilon)) * dw
                self.biases[i] -= (self.lr / (np.sqrt(self.v_b[i]) + self.epsilon)) * db
                
            elif self.optimizer_name == "adam":
                # m = beta1 * m + (1 - beta1) * dw
                self.m_w[i] = self.beta1 * self.m_w[i] + (1 - self.beta1) * dw
                self.m_b[i] = self.beta1 * self.m_b[i] + (1 - self.beta1) * db
                
                # v = beta2 * v + (1 - beta2) * dw^2
                self.v_w[i] = self.beta2 * self.v_w[i] + (1 - self.beta2) * np.square(dw)
                self.v_b[i] = self.beta2 * self.v_b[i] + (1 - self.beta2) * np.square(db)
                
                # bias correction
                m_w_corrected = self.m_w[i] / (1.0 - self.beta1 ** self.t)
                m_b_corrected = self.m_b[i] / (1.0 - self.beta1 ** self.t)
                v_w_corrected = self.v_w[i] / (1.0 - self.beta2 ** self.t)
                v_b_corrected = self.v_b[i] / (1.0 - self.beta2 ** self.t)
                
                # update
                self.weights[i] -= (self.lr / (np.sqrt(v_w_corrected) + self.epsilon)) * m_w_corrected
                self.biases[i] -= (self.lr / (np.sqrt(v_b_corrected) + self.epsilon)) * m_b_corrected
                
            else:
                # Fallback to SGD
                self.weights[i] -= self.lr * dw
                self.biases[i] -= self.lr * db

    def fit(self, X: np.ndarray, y: np.ndarray, val_data: Tuple[np.ndarray, np.ndarray] = None) -> Dict[str, List[float]]:
        """
        Fits the MLP model using forward propagation, backpropagation, and parameters updates.
        """
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
        
        for epoch in range(self.epochs):
            # Forward Prop
            activations = self.forward(X)
            y_pred = activations[-1]
            
            # Compute Binary Cross-Entropy Loss
            loss = -np.mean(y.reshape(-1, 1) * np.log(y_pred + 1e-15) + (1.0 - y.reshape(-1, 1)) * np.log(1.0 - y_pred + 1e-15))
            acc = np.mean((y_pred >= 0.5).astype(float) == y.reshape(-1, 1))
            
            # Backpropagation
            dw_list, db_list = self.backward(activations, y)
            
            # Parameter Update
            self._update_parameters(dw_list, db_list)
            
            history["train_loss"].append(loss)
            history["train_acc"].append(acc)
            
            # Validate if validation data is passed
            if val_data is not None:
                X_val, y_val = val_data
                val_activations = self.forward(X_val)
                val_pred = val_activations[-1]
                val_loss = -np.mean(y_val.reshape(-1, 1) * np.log(val_pred + 1e-15) + (1.0 - y_val.reshape(-1, 1)) * np.log(1.0 - val_pred + 1e-15))
                val_acc = np.mean((val_pred >= 0.5).astype(float) == y_val.reshape(-1, 1))
                
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)
                
            if (epoch + 1) % max(1, self.epochs // 10) == 0:
                val_info = f" | Val Loss: {history['val_loss'][-1]:.4f} - Val Acc: {history['val_acc'][-1]:.4f}" if val_data else ""
                logger.info(f"MLP Epoch {epoch + 1}/{self.epochs} - Train Loss: {loss:.4f} - Train Acc: {acc:.4f}{val_info}")
                
        return history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict probability scores.
        """
        activations = self.forward(X)
        return activations[-1]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict classes (0 or 1).
        """
        proba = self.predict_proba(X)
        return np.where(proba >= 0.5, 1.0, 0.0)
