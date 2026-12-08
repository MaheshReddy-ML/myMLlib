# myMLlib

**Read and run small machine learning implementations in Python and NumPy.** Start with univariate linear regression, then open the source to follow normalization, gradients, and parameter updates.

![myMLlib preview. A simple fitted line predicts approximately 9 when x is 4.](docs/social-preview.png)

## Run a fit

Use Python 3 and install NumPy and Matplotlib in a virtual environment. Matplotlib is imported by the regression modules for their plotting methods.

```sh
git clone https://github.com/MaheshReddy-ML/myMLlib.git
cd myMLlib
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy matplotlib
```

Run from the repository root:

```python
from MyLinearRegression import MyLinearRegression

x = [0, 1, 2, 3]
y = [1, 3, 5, 7]
model = MyLinearRegression(lr=0.1, epochs=500).fit(x, y)

print(f"{model.predict([4])[0]:.2f}")  # 9.00
```

This example checks an implementation on synthetic values. For classification, inspect [LogisticRegression.py](LogisticRegression.py), which includes binary cross-entropy, sigmoid probabilities, thresholding and loss plotting.

## Implementation

```mermaid
flowchart LR
    X[Inputs and targets] --> N[Optional scaling]
    N --> F[Prediction and loss]
    F --> G[Gradient update]
    G --> F
    G --> P[Predict on new inputs]
```

| File | What to inspect |
| --- | --- |
| [MyLinearRegression.py](MyLinearRegression.py) | Gradient descent, R², mean squared error, and fitted-line plots |
| [LogisticRegression.py](LogisticRegression.py) | Binary classification, probabilities, and loss plots |
| [core](core/) and [model](model/) | Dense layers, ReLU, mean squared error, Adam, and sequential composition |
| [examples/xor.py](examples/xor.py) | Historical XOR walkthrough with imports that use the former package layout |

For a first contribution, compare a gradient against a hand-calculated update on a tiny example. Licensed under [MIT](LICENSE).
