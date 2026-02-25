import numpy as np

def tanh(x):
    return np.tanh(x)

inputs = np.array([0.5, -0.2])

w1 = np.random.uniform(-0.5, 0.5, (2, 3)) 
w2 = np.random.uniform(-0.5, 0.5, (3, 1))

b1 = 0.5
b2 = 0.7

print("--- Step 1: Layer 1 ---")

z1 = np.dot(inputs, w1) + b1

a1 = tanh(z1)
print(f"Weights 1:\n{w1}")
print(f"Hidden Layer Output:\n{a1}")

print("\n--- Step 2: Layer 2 (Final) ---")

z2 = np.dot(a1, w2) + b2

final_output = tanh(z2)

print(f"Weights 2:\n{w2}")
print("-" * 30)
print(f"FINAL NETWORK OUTPUT: {final_output}")
