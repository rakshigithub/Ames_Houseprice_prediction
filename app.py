import pandas as pd
import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error,r2_score
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

st.title("Ames Housing price prediction app")
st.write("Choose a model to predict the house prices in ames city limits")

@st.cache_data
def load_data():
    df = pd.read_csv(r"C:\Users\RAKSHITHA M\Downloads\Ames_Housing_Subset(in) (2).csv")
    return df

df1=load_data()

st.subheader("Dataset preview")
st.dataframe(df1.head(10))

df1=df1.select_dtypes(include=[np.number])

X=df1.drop(['SalePrice'],axis=1)
y=df1['SalePrice']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
model_name=st.selectbox("select the model",['LinearRegression','RandomForestRegressor','DecisionTree'])
if model_name=='LinearRegression':
    model = LinearRegression()
elif model_name=='RandomForestRegressor':
    model = RandomForestRegressor()
else:
    model = DecisionTreeRegressor()
model.fit(X_train,y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test,y_pred)
r2 = r2_score(y_test,y_pred)
st.subheader("MSE")
st.write(mse)
st.subheader("R2_score")
st.write(r2)

# input values
input_values={}
st.subheader("please enter the input values")
for col in X.columns:
    input_values[col]=st.number_input(f"enter data for {col}:",value=X[col].median())

st.subheader("MSE")
st.write(mse)
st.subheader("R2_score")
st.write(r2)

input_data=pd.DataFrame([input_values])
if st.button("Predict"):
    prediction = model.predict(input_data)[0]
    st.success("The prediction of the sales price is: {}".format(prediction))






