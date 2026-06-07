import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Load dataset
df = pd.read_csv("data/historical_data.csv")

# Display dataset
print("Historical Data:")
print(df)

# Features and Target
X = df[['Year']]
y = df['Sales']

# Train model
model = LinearRegression()
model.fit(X, y)

# Predict future years
future_years = pd.DataFrame({
    'Year': [2025, 2026, 2027, 2028, 2029]
})

predictions = model.predict(future_years)

# Print predictions
print("\nFuture Sales Predictions:")
for year, pred in zip(future_years['Year'], predictions):
    print(f"{year}: {pred:.2f}")

# Calculate accuracy
train_predictions = model.predict(X)
accuracy = r2_score(y, train_predictions)

print("\nModel Accuracy (R² Score):", round(accuracy, 2))

# Create graph
plt.figure(figsize=(10, 6))

plt.scatter(df['Year'], df['Sales'],
            label='Historical Data')

plt.plot(df['Year'], train_predictions,
         label='Regression Line')

plt.scatter(future_years['Year'], predictions,
            marker='x',
            s=100,
            label='Future Predictions')

plt.xlabel("Year")
plt.ylabel("Sales")
plt.title("Predictive Analytics Using Historical Data")
plt.legend()
plt.grid(True)

# Save graph image
plt.savefig("Predictive_Analytics_Graph.png", dpi=300)

print("\nGraph saved successfully as:")
print("Predictive_Analytics_Graph.png")

# Show graph
plt.show()