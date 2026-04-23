import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression

# Load Dataset
df = pd.read_csv("C:\\Users\\ankam\\OneDrive\\Pictures\\Documents\\Desktop\\ev.csv")

# Clean column names
df.columns = df.columns.str.strip().str.replace(" ", "_")

print("Columns:", df.columns)

# SALES COLUMN
sales_col = 'EV_Sales_Quantity'

# Data Preprocessing
df_encoded = pd.get_dummies(df, drop_first=True)

# Create target column
df_encoded['Sales_Category'] = np.where(
    df_encoded[sales_col] > df_encoded[sales_col].mean(), 1, 0
)

# Train-Test Split
X = df_encoded.drop(['Sales_Category'], axis=1)
y = df_encoded['Sales_Category']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model Training
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.show()

# Feature Importance
importance = model.feature_importances_
features = X.columns

plt.figure()
plt.barh(features, importance)
plt.title("Feature Importance")
plt.show()

# Distribution Plot
plt.figure()
sns.histplot(df[sales_col], kde=True)
plt.title("Distribution of EV Sales")
plt.show()

# Sales by State
plt.figure()
state_sales = df.groupby('State')[sales_col].sum().sort_values(ascending=False).head(10)
sns.barplot(x=state_sales.values, y=state_sales.index)
plt.title("Top 10 States by EV Sales")
plt.show()

# Sales by Vehicle Type
plt.figure()
vehicle_sales = df.groupby('Vehicle_Type')[sales_col].sum()
vehicle_sales.plot(kind='pie', autopct='%1.1f%%')
plt.title("Vehicle Type Distribution")
plt.ylabel("")
plt.show()

# Model Comparison
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)

lr_acc = accuracy_score(y_test, lr.predict(X_test))
dt_acc = accuracy_score(y_test, y_pred)

plt.figure()
sns.barplot(x=['Decision Tree', 'Logistic Regression'], y=[dt_acc, lr_acc])
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.show()
