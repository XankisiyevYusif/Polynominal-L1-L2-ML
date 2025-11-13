import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

df = pd.read_excel("income_predictor_100.xlsx")

x = df[["Age", "EducationLevel", "Experience_years", "WeeklyHours", "CityCostIndex"]]
y = df["Income_AZN"]

x = x.fillna(x.mean(numeric_only=True))
y = y.fillna(y.mean())

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42
)

# print("Train size:", x_train.shape)
# print("Test size:", x_test.shape)

model = LinearRegression()
model.fit(x_train, y_train)

y_train_pred = model.predict(x_train)
y_test_pred = model.predict(x_test)

r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)

# print(r2_train)
# print(r2_test)

cv_scores = cross_val_score(model, x, y, cv=5, scoring='r2')
# print(cv_scores)

for degree in [2, 3]:
    # print(f"\nPolynomial Regression (degree={degree})")

    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_train_poly = poly.fit_transform(x_train)
    X_test_poly = poly.transform(x_test)

    model_poly = LinearRegression()
    model_poly.fit(X_train_poly, y_train)

    y_train_pred_poly = model_poly.predict(X_train_poly)
    y_test_pred_poly = model_poly.predict(X_test_poly)

    r2_train_poly = r2_score(y_train, y_train_pred_poly)
    r2_test_poly = r2_score(y_test, y_test_pred_poly)

    # print("Train R²:", round(r2_train_poly, 3))
    # print("Test R²:", round(r2_test_poly, 3))

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(x_train)
X_test_scaled = scaler.transform(x_test)

ridge = Ridge(alpha=10, random_state=42)
ridge.fit(X_train_scaled, y_train)

y_train_pred_ridge = ridge.predict(X_train_scaled)
y_test_pred_ridge = ridge.predict(X_test_scaled)

r2_train_ridge = r2_score(y_train, y_train_pred_ridge)
r2_test_ridge = r2_score(y_test, y_test_pred_ridge)

# print(r2_train_ridge)
# print(r2_test_ridge)

lasso = Lasso(alpha=0.1, random_state=42)
lasso.fit(X_train_scaled, y_train)

y_train_pred_lasso = lasso.predict(X_train_scaled)
y_test_pred_lasso = lasso.predict(X_test_scaled)

r2_train_lasso = r2_score(y_train, y_train_pred_lasso)
r2_test_lasso = r2_score(y_test, y_test_pred_lasso)

# print(r2_train_lasso)
# print(r2_test_lasso)