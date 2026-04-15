import numpy as np
import matplotlib.pyplot as plt

class MLP:

    def __init__(self, input_size, hidden_size, output_size):
        self.weights_input_hidden = np.random.randn(input_size, hidden_size)
        self.weights_hidden_output = np.random.randn(hidden_size, output_size)
        self.bias_hidden = np.zeros((1, hidden_size))
        self.bias_output = np.zeros((1, output_size))

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def forward(self, X):
        self.hidden_input = np.dot(X, self.weights_input_hidden) + self.bias_hidden
        self.hidden_output = self.sigmoid(self.hidden_input)
        self.final_input = np.dot(self.hidden_output, self.weights_hidden_output) + self.bias_output
        self.final_output = self.final_input # without softmax
        return self.final_output

    def backward(self, X, y, output, learning_rate):
        m = X.shape[0]

        output_error = output - y

        hidden_error = np.dot(output_error, self.weights_hidden_output.T) * self.hidden_output * (
                    1 - self.hidden_output)


        self.weights_hidden_output -= learning_rate * np.dot(self.hidden_output.T, output_error) / m
        self.bias_output -= learning_rate * np.sum(output_error, axis=0, keepdims=True) / m
        self.weights_input_hidden -= learning_rate * np.dot(X.T, hidden_error) / m
        self.bias_hidden -= learning_rate * np.sum(hidden_error, axis=0, keepdims=True) / m

    def train(self, X, y, epochs, learning_rate):
        losses = []
        for epoch in range(epochs):
            output = self.forward(X)

            loss = np.mean((output - y) ** 2)
            losses.append(loss.item())
            self.backward(X, y, output, learning_rate)

            if (epoch + 1) % 100 == 0:
                print(f"Epoch [{epoch + 1}/{epochs}], Loss: {loss.item():.4f}")
        return losses

    def predict(self, X):
        return self.forward(X) # without np.argmax-becuase we do not have a softmax

def generate_data(func_name, n_points=100):
    """
    Generate training data for the chosen function.
    Options: 'abs', 'sin', 'cos', 'simple_poly', 'complex_poly'
    """
    if func_name == 'abs':
        X = np.linspace(-5, 5, n_points).reshape(-1, 1)
        y = np.abs(X)
    elif func_name == 'sin':
        X = np.linspace(-2 * np.pi, 2 * np.pi, n_points).reshape(-1, 1)
        y = np.sin(X)
    elif func_name == 'cos':
        X = np.linspace(-2 * np.pi, 2 * np.pi, n_points).reshape(-1, 1)
        y = np.cos(X)
    elif func_name == 'simple_poly':
        # f(x) = x^2
        X = np.linspace(-5, 5, n_points).reshape(-1, 1)
        y = X ** 2
    elif func_name == 'complex_poly':
        # f(x) = 0.1*x^4 - 0.5*x^3 + x^2 - 2*x + 1
        X = np.linspace(-5, 5, n_points).reshape(-1, 1)
        y = 0.1 * (X ** 4) - 0.5 * (X ** 3) + (X ** 2) - 2 * X + 1
    else:
        raise ValueError("Unsupported function. Choose 'abs', 'sin', 'cos', 'simple_poly', or 'complex_poly'.")
    return X, y

TARGET_FUNCTION = 'abs'
input_size = 1
hidden_size = 128
output_size = 1
epochs = 5000
learning_rate = 0.05


mlp = MLP(input_size, hidden_size, output_size)

X_train, y_train = generate_data(TARGET_FUNCTION)

losses = mlp.train(X_train, y_train, epochs, learning_rate)
y_pred_train = mlp.predict(X_train)

X_test = np.linspace(X_train.min(), X_train.max(), 500).reshape(-1, 1)
_, y_true_test = generate_data(TARGET_FUNCTION, n_points=500)  # we only need y_true
y_pred_test = mlp.predict(X_test)

plt.figure(figsize=(12, 5))
plt.plot(X_test, y_true_test, color='hotpink', linewidth=2, label='Real value')
plt.plot(X_test, y_pred_test, color='cornflowerblue', linewidth=2, label='Predicted value')
plt.title(f'MLP approximation of {TARGET_FUNCTION}')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()

