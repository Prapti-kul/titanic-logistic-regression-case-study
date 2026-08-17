import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix


#----------------------------------------------------------
# Function Name : LoadData
# Description   : Load the data from CSV
# Input         : Name of CSV file
# Output        : DataFrame
# Author        : Prapti Kulkarni
# Date          : 17/08/2026
#----------------------------------------------------------

def LoadData(filename):
    df = pd.read_csv(filename)
    print("Dataset loaded successfully")
    print(df.head())

    return df


#----------------------------------------------------------
# Function Name : preprocessdata
# Description   : Perform data preprocessing
# Input         : DataFrame
# Output        : Updated DataFrame
# Author        : Prapti Kulkarni
# Date          : 17/08/2026
#----------------------------------------------------------

def preprocessdata(df):

    df = df.drop(
        [
            "Passengerid",
            "zero",
            "name"
        ],
        errors="ignore"
    )

    # Handle missing values
    df["Age"] = df["Age"].fillna(df["Age"].median())

    df["Fare"] = df["Fare"].fillna(df["Fare"].median())

    df["Embarked"] = df["Embarked"].fillna(
        df["Embarked"].mode()[0]
    )

    # Convert categorical data into numerical data
    df = pd.get_dummies(
        df,
        columns=["Embarked"],
        drop_first=True,
        dtype=int
    )

    print(df.head())
    print("Data preprocessing completed")

    return df


#----------------------------------------------------------
# Function Name : splitdata
# Description   : Perform train-test splitting
# Input         : DataFrame
# Output        : Four subsets for training and testing
# Author        : Prapti Kulkarni
# Date          : 17/08/2026
#----------------------------------------------------------

def splitdata(df):

    X = df.drop("Survived", axis=1)
    Y = df["Survived"]

    print("Dataset splitting completed successfully")

    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size=0.2,
        random_state=42
    )

    return X_train, X_test, Y_train, Y_test


#----------------------------------------------------------
# Function Name : TrainModel
# Description   : Perform model training
# Input         : Training features and labels
# Output        : Trained model
# Author        : Prapti Kulkarni
# Date          : 17/08/2026
#----------------------------------------------------------

def TrainModel(X_train, Y_train):

    model = LogisticRegression(max_iter=1000)

    model = model.fit(X_train, Y_train)

    print("Model trained successfully")

    return model


#----------------------------------------------------------
# Function Name : evaluatemodel
# Description   : Evaluate the trained model
# Input         : Model, testing data and labels
# Output        : None
# Author        : Prapti Kulkarni
# Date          : 17/08/2026
#----------------------------------------------------------

def evaluatemodel(model, X_test, Y_test):

    Y_pred = model.predict(X_test)

    accuracy = accuracy_score(Y_test, Y_pred)

    print("Accuracy is:", accuracy * 100, "%")

    print("Confusion Matrix:")
    print(confusion_matrix(Y_test, Y_pred))


#----------------------------------------------------------
# Function Name : preservemodel
# Description   : Save the trained model into a .pkl file
# Input         : Model and filename
# Output        : None
# Author        : Prapti Kulkarni
# Date          : 17/08/2026
#----------------------------------------------------------

def preservemodel(model, filename):

    joblib.dump(model, filename)

    print("Model saved with name:", filename)


#----------------------------------------------------------
# Function Name : main
# Description   : Entry point function
# Input         : None
# Output        : None
# Author        : Prapti Kulkarni
# Date          : 17/08/2026
#----------------------------------------------------------

def main():

    # Step 1: Load the dataset
    df = LoadData("TitanicDataset.csv")

    # Step 2: Preprocess the data
    df = preprocessdata(df)

    # Step 3: Split the dataset
    X_train, X_test, Y_train, Y_test = splitdata(df)

    # Step 4: Train the model
    model = TrainModel(X_train, Y_train)

    # Step 5: Evaluate the model
    evaluatemodel(model, X_test, Y_test)

    # Step 6: Save the trained model
    preservemodel(model, "titanic_model.pkl")


if __name__ == "__main__":
    main()