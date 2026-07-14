# Importing libraries
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


'''

    Exploratory Data Analysis
    
'''
#Load the dataset
df= pd.read_csv('heart_failure_clinical_records_dataset.csv')

# Diagnose data for cleaning
print(".head() returns the first few rows: \n",df.head())

print("\n.tail() returns the last few rows: \n",df.tail())

print("\n.info() shows information on each of the columns: \n", df.info())

print("\n.shape() returns the number of rows and columns of the DataFrame: \n",df.shape)

print("Column names: \n",df.columns)

# Check for missing Values
print("Count of missing values in each column: \n",df.isnull().sum())

# Explore descriptive statistics
print("Summary statistics for numerical columns: \n", df.describe()) 



'''
        Since there are no missing values in the dataset and all the data types
        are correct, there is no need to perform data cleaning.
'''

'''
         Data Visualization
'''

# Count plot for categorical variables
categorical_columns = ['anaemia', 'diabetes', 'high_blood_pressure', 'sex', 'smoking', 'DEATH_EVENT']
plt.figure(figsize=(12, 8))
for i, column in enumerate(categorical_columns, 1):
    plt.subplot(2, 3, i)
    sns.countplot(x=column, data=df, palette='inferno')
    plt.title(f'Count Plot of {column}')

plt.tight_layout()
plt.show()

# Number distribution plot (histogram) for numeric variables
numerical_columns = ['age', 'creatinine_phosphokinase', 'ejection_fraction', 'platelets',
                     'serum_creatinine', 'serum_sodium', 'time']

plt.figure(figsize=(15, 10))
for i, column in enumerate(numerical_columns, 1):
    plt.subplot(3, 3, i)
    sns.histplot(df[column], kde=True, color='blue', bins=30)
    plt.title(f'Distribution of {column}')

plt.tight_layout()
plt.show()

'''
                        Classification Algorithms
'''
# Load the dataset
df = pd.read_csv('heart_failure_clinical_records_dataset.csv')
X = df.iloc[:, [0, 9]].values
y = df.iloc[:, 12].values
df.info()

# Splitting the dataset into the training set and test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=0)

# Feature Scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

'''
                        Classification Algorithms
                        * Logistic Regression
'''

# Create a Logistic Regression model
LR_model = LogisticRegression(random_state=0)
LR_model.fit(X_train, y_train)

# Predict using the model
y_pred = LR_model.predict(X_test)

# Confusion Matrix
LR_cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=LR_cm, display_labels=np.unique(y))
disp.plot(cmap=plt.cm.BuGn)
plt.title('Logistic Regression')
plt.show()

# Classification report
LR_accuracy = accuracy_score(y_test, y_pred)
classRep1 = classification_report(y_test, y_pred)
print(classRep1)


'''
                        Classification Algorithms
                        * Decision Tree

'''

# Create a Decision Tree model
DT_model = DecisionTreeClassifier(random_state=0)
DT_model.fit(X_train, y_train)

# Predict using the model
y_pred = DT_model.predict(X_test)

# Confusion Matrix
DT_cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=DT_cm, display_labels=np.unique(y))
disp.plot(cmap=plt.cm.BuGn)
plt.title('Decision Tree')
plt.show()

# Classification report
DT_accuracy = accuracy_score(y_test, y_pred)
classRep1 = classification_report(y_test, y_pred)
print(classRep1)


'''
                        Classification Algorithms
                        * Random Forest
'''
# Create a Random Forest model
RFmodel = RandomForestClassifier(n_estimators=100, random_state=0)
RFmodel.fit(X_train, y_train)

y_pred = RFmodel.predict(X_test)

RFcm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=RFcm, display_labels=np.unique(y))
disp.plot(cmap=plt.cm.BuGn)
plt.title('Random Forest')
plt.show()

# Classification report
RF_accuracy = accuracy_score(y_test, y_pred)
classRep1 = classification_report(y_test, y_pred)
print(classRep1)
