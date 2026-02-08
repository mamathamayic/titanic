import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import streamlit as st
import os
print(os.getcwd())

import warnings
warnings.filterwarnings("ignore")


st.title("🚢🛳️Titanic Crash Prediction")

@st.cache_data

def model():
    df = pd.read_csv("Titanic-Dataset.csv")


    df["Age"].fillna(value=df["Age"].median(),inplace=True)
    df["Embarked"].fillna(value="S",inplace=True)
    df.drop(columns=['PassengerId','Name','Ticket','Fare','Cabin'],inplace=True)
    df["Family"]=df["SibSp"]+df["Parch"]
    df.drop(columns=['SibSp','Parch'],inplace=True)
    df["Sex"]=np.where(df["Sex"]=="male",1,0)
    le= LabelEncoder()
    df["Embarked"]=le.fit_transform(df["Embarked"])
    df["Age"]=np.where(df["Age"]>54,54,df["Age"])
    df["Age"]=np.where(df["Age"]<2,2,df["Age"])
    x=df.drop(columns=['Survived'])
    y=df["Survived"]
    x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,
                                                random_state=55)


    log=LogisticRegression()
    log.fit(x_train,y_train)
    return log
     

log=model()

st.sidebar.header("Enter passenger Information")

pclass=st.sidebar.selectbox("passenger Class",[1,2,3])
sex=st.sidebar.selectbox("Gender",["Male","Female"])
Age=st.sidebar.slider("Age",2,54,21)
Family=st.sidebar.number_input("Family",1,10,2)
Embarked=st.sidebar.selectbox("Embarked",["S","C","Q"])

sex=1 if sex=="male" else 0
Embarked_map={"C":0,"Q":1,"S":2}
Embarked=Embarked_map[Embarked]

input_data=np.array([[pclass,sex,Age,Family,Embarked]])


if st.button("Predict Survival"):
    prediction=log.predict(input_data)

    if prediction[0]==1:
        st.success("Passenger Survived")
    else:
        st.error("passenger Did not survived")

     
