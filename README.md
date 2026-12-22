# ft_linear
An introduction to machine learning
Simple linear regression aims to represent the relationship between a feature and a target variable.

### theta0 (intercept)

`theta0` is the estimated price of a car with **0 km**. It is the point where
the line crosses the price axis.

### theta1 (slope)

`theta1` is how much the price changes for **each additional kilometer**.
It is negative, because the price goes down when the mileage goes up.

## Linear regression
The formula for a linear regression is:

$$
y = θ_{0} + θ_{1}x
$$

Where:

    y is the target variable
    x is the feature
    θ 0 is the bias
    θ 1 is the coefficient

## Loss function

In Machine learning is used to quantify how well a model is performing
MAE == Mean Absolute Error

$$
MAE = \frac{1}{m}  \sum_{i=1}^{m} | \hat{y_{i}} - y_{i} |
$$

where:
    - $m$ is the number of samples
    - $\hat{y}$ is the predicted value
    - $y$ is the actual value
    
### Calcul des gradients
gradient_θ0 = (1/m) × Σ(prédiction - prix_réel)
gradient_θ1 = (1/m) × Σ((prédiction - prix_réel) × kilométrage)

### SOURCES

https://www.youtube.com/watch?v=rcl_YRyoLIY
