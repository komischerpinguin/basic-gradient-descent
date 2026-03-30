import numpy as np
import matplotlib.pyplot as plt
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
y = np.array([1.6, 1.6, 1.8, 1.7, 2.0, 2.3, 2.5, 2.8, 3.1, 3.5, 3.4, 3.9, 4.2, 4.5, 5.2])

def compute_cost(X, y, w, b): #chi phi
    m = len(X)
    predictions = w * X + b
    cost = (1 / (2 * m) * np.sum((predictions - y) ** 2))
    return cost

def compute_gradient(X, y, w, b):
    m = len(X)
    predictions = w * X + b
    dj_dw = (1 / m) * np.sum((predictions - y) * X)
    dj_db = (1 / m) * np.sum((predictions - y))
    return dj_dw, dj_db

def gradient_descent(X, y, w_in, b_in, alpha, num_iters):
    w = w_in
    b = b_in
    for i in range(num_iters):
        dj_dw, dj_db = compute_gradient(X, y, w, b)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
        if i % 1000 == 0:
            print(f"Loop {i}: w = {w:.4f}, b = {b:.4f}")
    return w, b
w_final, b_final = gradient_descent(X, y, w_in=0, b_in=0, alpha=0.01, num_iters=10000)


y_pred = w_final * X + b_final
plt.scatter(X + 2010, y, color='b', label='Input Data', s=50)
plt.plot(X + 2010, y)
plt.plot(X + 2010, y_pred, color='r', label='Predicted Line')
plt.title("Housing Prices vs Linear Regression Fit")
plt.xlabel("Year")
plt.ylabel("Price in $100,000")
plt.legend()
plt.show()