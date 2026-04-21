import pandas as pd
import numpy as np
import streamlit as st
import joblib as jb
st.title('Room Price Prediction App')
st.subheader('This model was developed by Anita')

size = st.number_input('Enter Size')
numofroom = st.number_input('Entr number of Room')
input = np.array([size,numofroom]).reshape(1,-1)
model = jb.load('lin_model.pkl')
if st.button('predict'):
    result = model.predict(input)
    st.write(f'The price is {result}')