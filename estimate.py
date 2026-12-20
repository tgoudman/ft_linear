import os
import json

THETAS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "thetas.json")

def read_thetas():
    try:
        with open(THETAS_PATH, "r") as f:
            data = json.load(f)
            return float(data["theta0"]), float(data["theta1"])
    except (OSError, ValueError):
        return [0.0, 0.0]
    return theta

def estimate_price(theta0, theta1, mileage):
    return theta0 + (theta1 * mileage)

def main():
    try:
        mileage = input("Enter the mileage: ")
        mileage = float(mileage)
        thetas = read_thetas()
        price = estimate_price(thetas[0], thetas[1], mileage)
        print(f"Estimated price: {price:.2f}")
    except BaseException:
        print("Error during estimation price.")
        exit()
    
if __name__ == "__main__":
    main()
