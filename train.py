import matplotlib.pyplot as plt
import csv
import json
import os
import sys

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "data.csv")
THETAS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "thetas.json")

def save_thetas(theta0, theta1):
    os.makedirs(os.path.dirname(THETAS_PATH), exist_ok=True)
    with open(THETAS_PATH, "w") as f:
        json.dump({"theta0": theta0, "theta1": theta1}, f)

def load_data():
    """Read data.csv and return two lists: km and price."""
    file = DATA_PATH
    km, price = [], []
    with open(file, newline="") as f:
        for row in csv.DictReader(f):
            km.append(float(row["km"]))
            price.append(float(row["price"]))
        if len(km) < 2:
            raise ValueError("Need at least 2 data points")        
    return km, price

def closed_form(km, price):
    m = len(km)
    moy_x = sum(km) / m
    moy_y = sum(price) / m
    moy_xy = sum(x * y for x, y in zip(km, price)) / m
    moy_x2 = sum(x * x for x in km) / m

    cov = moy_xy - moy_x * moy_y
    var = moy_x2 - moy_x * moy_x
    theta1 = cov / var
    theta0 = moy_y - theta1 * moy_x
    return theta0, theta1

def calcul_error(theta0, theta1, km, price):
    result = []
    for x, y in zip(km, price):
        error = theta0 + theta1 * x - y
        result.append(error)
    return result

def calcul_gradient(errors, km, m):
    result = 0.0
    for e, x in zip(errors, km):
        result += e * x
    return result / m

def gradient_descent(km, price, learning_rate=0.1, epochs=10000):
    """Return (theta0, theta1) learned on the given data."""
    m = len(km)
    theta0 = 0.0
    theta1 = 0.0
    for _ in range(epochs):
        errors = calcul_error(theta0, theta1, km, price)
        grad0 = sum(errors) / m
        grad1 = calcul_gradient(errors, km, m)
        theta0 -= learning_rate * grad0
        theta1 -= learning_rate * grad1
    return theta0, theta1

def show(km, price, theta0, theta1):
    """Plot the data points and the regression line."""
    plt.scatter(km, price, label="data")

    xs = [min(km), max(km)]
    ys = [theta0 + theta1 * x for x in xs]
    plt.plot(xs, ys, color="red", label="model")

    plt.xlabel("km")
    plt.ylabel("price")
    plt.legend()
    plt.show()

def parse_command():
    """Ask the user for the learning rate and the number of epochs."""
    try:
        learning_rate = float(input("Enter the learning rate (0 - 1): "))
        if not 0 < learning_rate <= 1:
            raise ValueError
        epochs = int(input("Enter the epochs (1 - 10000): "))
        if not 1 <= epochs <= 10000:
            raise ValueError
    except (ValueError, EOFError):
        print("Error: invalid value", file=sys.stderr)
        sys.exit(1)
    return learning_rate, epochs

def normalize(x_min, x_max, r, km):
    """Scale the mileages to the range [0, 1] (min-max normalization)."""
    x_norm = []
    if (r == 0):
        print("Error: all mileages are equal", file=sys.stderr)
        sys.exit(1)
    for x in km:
        x_norm.append((x - x_min) / r)
    return x_norm

def main(learning_rate=0.1, epochs=10000, show_plot=False):
    try:
        km, price = load_data()
    except (OSError, ValueError, KeyError) as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    x_min, x_max = min(km), max(km)
    r = x_max - x_min
    x_norm = normalize(x_min, x_max, r, km)

    a, b = gradient_descent(x_norm, price, learning_rate, epochs)

    theta1 = b / r
    theta0 = a - b * x_min / r

    print(theta0, theta1)
    save_thetas(theta0, theta1)
    if show_plot:
        show(km, price, theta0, theta1)
        exact0, exact1 = closed_form(km, price)
        print(f"gradient descent: {theta0:.4f} {theta1:.6f}")
        print(f"exact solution: {exact0:.4f} {exact1:.6f}")

if __name__ == "__main__":
    if len(sys.argv) > 2:
        print("Need only one parameter", file=sys.stderr)
        sys.exit(1)
    elif len(sys.argv) == 2:
        if sys.argv[1] != "bonus":
            print("Usage: train.py [data]", file=sys.stderr)
            sys.exit(1)
        learning_rate, epochs = parse_command()
        try:
            answer = input("Show graph (yes or no): ").strip().lower()
        except EOFError:
            answer = "no"
        main(learning_rate, epochs, answer == "yes")
    else:
        main()