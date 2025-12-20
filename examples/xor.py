import numpy as np

# imports from your library
from neural_networks.core.layers import Dense
from neural_networks.core.activations import ReLU
from neural_networks.core.loss import MSE
from neural_networks.core.optimizers import Adam
from neural_networks.model.sequential import Sequential


# -----------------------------
# XOR Dataset
# -----------------------------
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
])

y = np.array([
    [0],
    [1],
    [1],
    [0]
])


# -----------------------------
# Build Model
# -----------------------------
model = Sequential()
model.add(Dense(2, 8))
model.add(ReLU())
model.add(Dense(8, 1))

loss_fn = MSE()
optimizer = Adam(lr=0.1)


# -----------------------------
# Training Loop
# -----------------------------
epochs = 2000

for epoch in range(epochs):
    # forward pass
    y_pred = model.forward(X)

    # loss
    loss = loss_fn.forward(y_pred, y)

    # backward pass (backprop)
    grad = loss_fn.backward()
    model.backward(grad)

    # update weights
    for layer in model.layers:
        optimizer.update(layer)

    if epoch % 200 == 0:
        print(f"Epoch {epoch} | Loss: {loss:.4f}")


# -----------------------------
# Final Predictions
# -----------------------------
print("\nFinal Predictions:")
print(np.round(model.forward(X), 3))
