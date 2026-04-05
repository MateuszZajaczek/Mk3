import pandas as pd
import numpy as np

# 1. Wczytanie danych z pliku CSV
df = pd.read_csv('war1.csv', sep=';', decimal=',')

# 2. Przygotowanie macierzy X oraz wektora Y
X = df[['x1', 'x2']].values
Y = df['y'].values
# 3. Obliczenie macierzy pseudoodwrotnej (X^+)
X_pinv = np.linalg.pinv(X)

# 4. Obliczenie współczynników (a i b) przez wymnożenie macierzy pseudoodwrotnej z Y
theta = X_pinv.dot(Y)
a, b = theta

print("Obliczone współczynniki:")
print(f"a = {a}")
print(f"b = {b}")