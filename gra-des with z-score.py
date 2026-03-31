import numpy as np
import matplotlib.pyplot as plt
import numpy as np

X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
y = np.array([4.8, 5.7, 6.9, 7.3, 7.8, 7.7, 8.2, 7.9, 8.1, 8.3, 8.2, 8.8, 9.1, 10.4, 10.8])
X1 = X
X2 = X**2
X3 = X**3

mu1, std1 = np.mean(X1), np.std(X1)
mu2, std2 = np.mean(X2), np.std(X2)
mu3, std3 = np.mean(X3), np.std(X3)
#z = (x - mean) / std (mean is the average value, std is the standard deviation)
X1_norm = (X1 - mu1) / std1
X2_norm = (X2 - mu2) / std2
X3_norm = (X3 - mu3) / std3
def compute_cost(X1, X2, X3, y, w1, w2, w3, b): #chi phi
    m = len(X)
    predictions = w1 * X3 + w2 * X2 + w3 * X1 + b
    cost = (1 / (2 * m) * np.sum((predictions - y) ** 2))
    return cost

def compute_gradient(X1, X2, X3, y, w1, w2, w3, b):
    m = len(X)
    predictions = w1 * X3 + w2 * X2 + w3 * X1 + b
    dj_dw1 = (1 / m) * np.sum((predictions - y) * X3)
    dj_dw2 = (1 / m) * np.sum((predictions - y) * X2)
    dj_dw3 = (1 / m) * np.sum((predictions - y) * X1)
    dj_db = (1 / m) * np.sum((predictions - y))
    return dj_dw1, dj_dw2, dj_dw3, dj_db

def gradient_descent(X1, X2, X3, y, w1_in, w2_in, w3_in, b_in, alpha, num_iters):
    w1 = w1_in
    w2 = w2_in
    w3 = w3_in
    b = b_in
    for i in range(num_iters):
        dj_dw1, dj_dw2, dj_dw3, dj_db = compute_gradient(X1, X2, X3, y, w1, w2, w3, b)
        w1 = w1 - alpha * dj_dw1
        w2 = w2 - alpha * dj_dw2
        w3 = w3 - alpha * dj_dw3
        b = b - alpha * dj_db
        if i % 1000 == 0:
            print(f"Loop {i}: w = {w1:.4f}, w2 = {w2:.4f}, w3 = {w3:.4f}, b = {b:.4f}")
    return w1, w2, w3, b
w1_final, w2_final, w3_final, b_final = gradient_descent(X1_norm, X2_norm, X3_norm, y, w1_in=0, w2_in=0, w3_in=0, b_in=0,alpha=0.1, num_iters=10000)


y_pred = w1_final * X1_norm + w2_final * X2_norm + w3_final * X3_norm + b_final
plt.scatter(X + 2010, y, color='b', label='Input Data', s=50)
plt.plot(X + 2010, y)
plt.plot(X + 2010, y_pred, color='r', label='Predicted Line')
plt.title("Housing Prices vs Linear Regression Fit")
plt.xlabel("Year")
plt.ylabel("Price in $100,000")
plt.legend()
plt.show()