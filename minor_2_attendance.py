import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load data
data = pd.read_csv("attendance_data.csv")

# Features and target
X = data[['StudyHours', 'PrevAttendance', 'SleepHours']]
y = data['WillAttend']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LogisticRegression()
model.fit(X_train, y_train)

# User input with validation
def get_input(msg):
    while True:
        try:
            return float(input(msg))
        except:
            print("Enter a valid number!")

study = get_input("Enter study hours: ")
attendance = get_input("Enter previous attendance (%): ")
sleep = get_input("Enter sleep hours: ")

# Convert to DataFrame (important)
user_data = pd.DataFrame(
    [[study, attendance, sleep]],
    columns=['StudyHours', 'PrevAttendance', 'SleepHours']
)

# Prediction
result = model.predict(user_data)

if result[0] == 1:
    print("\nPrediction: Student WILL attend the class")
else:
    print("\nPrediction: Student will NOT attend the class")