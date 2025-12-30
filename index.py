import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from PIL import Image
import streamlit as st


#1 loading the csv data to panda data frame
heart_data=pd.read_csv('D:\heart_desease_project\heart_desease_project\heart.csv')

# Splitting the features and Target
X=heart_data.drop(columns='target',axis=1)
Y=heart_data['target']


#2 Splitting the data into Training data and Test data
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,stratify=Y,random_state=2)


#3 Model Training
model=LogisticRegression()
model.fit(X_train,Y_train);



#4 Model Evaluation

# Accuracy Score

# accuracy on training data
x_train_prediction=model.predict(X_train);
training_data_accurcy=accuracy_score(x_train_prediction,Y_train);

# accuracy on test data
x_test_prediction=model.predict(X_test);
test_data_accurcy=accuracy_score(x_test_prediction,Y_test);

#5 Building Predictive System
input_data=(4,1,0,122,286,0,0,116,1,3.2,1,2,2)
# change the input data into numpy array
input_data_as_numpy_array=np.asarray(input_data);
input_data_reshaped=input_data_as_numpy_array.reshape(1,-1)

prediction=model.predict(input_data_reshaped)



# Website UI
st.title("Heart Disease Prediction Model")
input_text=st.text_input("provides comma seprated value")
sprt_input=input_text.split(',');
img=Image.open('D:\heart_desease_project\heart_desease_project\heart_problem.jpg')
st.image(img,width=200)
try:
 input_numpy_array=np.asarray(sprt_input,dtype=float)
 input_reshaped=input_numpy_array.reshape(1,-1)
 #doing prediction
 p=model.predict(input_reshaped)
 if(p[0]==0):
   st.write("THE PERSON DOES NOT HAVE HEART DISEASE")
 else:
   st.write("THE PERSON  HAVE HEART DISEASE")
except ValueError:
  st.write("")
st.subheader("About Data")
st.write(heart_data)
#accuracy
st.subheader("Training data accuracy")
st.write(training_data_accurcy)
st.subheader("Test data accuracy")
st.write(test_data_accurcy)
