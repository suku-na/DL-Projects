import streamlit as st
import pandas as pd
from tensorflow.keras.models import load_model
import pickle


st.title("Titanic Survival Prediction")
pclass = st.slider("Enter the passenger class for the user",1,3)
sex = st.radio("Select the gender of the user",["male","female"])
sibsp = st.slider("Enter the number of siblings/spouses aboard the Titanic",1,8)
parch = st.slider("Enter the number of parents/children aboard the Titanic",0,6)
fare =st.number_input("Enter the fare paid by the passenger")
embarked = st.radio("Select the port of embarkation",["Southampton","Queenstown","Chebourg"])

data = pd.DataFrame({
                        "Pclass": [pclass],"Sex": [sex],"SibSp": [sibsp],"Parch": [parch],"Fare": [fare],"Embarked": [embarked]
                    })


model = load_model('model.h5', compile=False)

with open('label_encoder.pkl','rb') as file:
    label = pickle.load(file)

with open('one_hot_encoder.pkl','rb') as file:
    onehot = pickle.load(file)

with open('scaler.pkl', 'rb') as file:
    scaler = pickle.load(file)

data['Sex'] = label.transform(data['Sex'])     
embarked = onehot.transform(data[['Embarked']])
embarked = pd.DataFrame(embarked,columns = onehot.get_feature_names_out())
data = pd.concat([data.drop(columns = ['Embarked']),embarked],axis = 1)
data[['Pclass','SibSp','Parch','Fare']] = scaler.transform(data[['Pclass','SibSp','Parch','Fare']])

y = model.predict(data)
y = y[0][0]

def predict_survival_chance(y):
    if y > 0.5:
        return "The passenger will survive."
    else:
        return "The passenger will not survive."


if st.button("Predict survival change"):
    st.write("Probability of survival: ",y)
    st.write(predict_survival_chance(y))




