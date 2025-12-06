# Student Marks Prediction Project
# --------------------------------
# Goal: Predict student's exam marks based on
#       - hours studied
#       - sleep hours
#       - previous exam marks

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


# 1 Load the CSV file
# Make sure student_marks.csv is in the same folder as this .py file
df = pd.read_csv("student_marks.csv")

print("First 5 rows of data:")
print(df.head())
print("\nColumns in data:", df.columns.tolist())


# 2 Separate features (X) and target (y)
# Features (inputs): hours_studied, sleep_hours, previous_marks
# Target (output): marks

X = df[["hours_studied", "sleep_hours", "previous_marks"]]  # input
y = df["marks"]                                             # output


# 3 Split into Train and Test data
# 80% → training, 20% → testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTrain rows: {len(X_train)}, Test rows: {len(X_test)}")


# 4 Create and Train the Model
# LinearRegression is used to predict a number (marks)
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel training completed!")


# 5 Evaluate the Model
# Use the test data to see how good the model is
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)           # average squared error
rmse = np.sqrt(mse)                                # error in same units as marks
r2 = r2_score(y_test, y_pred)                      # score between 0 and 1

print("\n📊 Model Evaluation:")
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R² Score:", r2)


# 6 Plot Actual vs Predicted Marks
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Marks")
plt.ylabel("Predicted Marks")
plt.title("Actual vs Predicted Student Marks")
plt.tight_layout()
plt.show()


# 7 Predict marks for a NEW student (manual values)
# You can change these values and run again
new_student = pd.DataFrame({
    "hours_studied": [5],      # 5 hours study
    "sleep_hours": [7],        # 7 hours sleep
    "previous_marks": [75]     # previous exam marks = 75
})

predicted_marks = model.predict(new_student)[0]
print("\n🎓 Predicted marks for new student:", predicted_marks)