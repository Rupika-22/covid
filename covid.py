import pandas as pd
import streamlit as st
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
df=pd.read_csv(r"E:\basics\covid\covid_symptoms_severity_prediction.csv")
st.markdown(""""
    <style>
    .stApp {
        background-color:#FFDAB9;
    }
    </style>
    """,
    unsafe_allow_html=True)
df = df.drop("cancer", axis=1)
x=df.drop("mortality",axis=1)
y=df["mortality"]
col=x.columns
cols=list(filter(lambda x:x!="age",col))
en=OneHotEncoder(handle_unknown="ignore")
X_encoder=en.fit_transform(x[cols])
scale=StandardScaler()#accepts only 2d array
X_scale=scale.fit_transform(x[["age"]])
X=np.hstack([X_encoder.toarray(),X_scale])
model=LogisticRegression()
model.fit(X,y)
st.title("Corona prediction😷😷👹👹")
age=st.number_input("enter age :")
gender=st.selectbox("enter the gender:",options=["Male","Female"])
vac=st.text_input("enter the vaccination status:")
fever=st.selectbox("enter fever:",options=["No","Yes"])
co=st.selectbox("cough:",options=["No","Yes"])
f=st.selectbox("fatigue:",options=["No","Yes"])
s=st.selectbox("shortness:",options=["No","Yes"])
l=st.selectbox("loss",options=["No","Yes"])
h=st.selectbox("headache:",options=["No","Yes"])
d=st.selectbox("diabetes:",options=["No","Yes"])
hy=st.selectbox("Hypertension:",options=["No","Yes"])
hd=st.selectbox("Heart disease:",options=["No","Yes"])
a=st.selectbox("Asthma:",options=["No","Yes"])
hos=st.selectbox("Hospitalized:",options=["No","Yes"])
icu=st.selectbox("ICU_Admission:",options=["No","Yes"])
def to_num(val):
    return 1 if val == "Yes" else 0
fever, co, f, s, l, h, d, hy, hd, a, hos, icu = map(to_num, 
    [fever, co, f, s, l, h, d, hy, hd, a, hos, icu])
l2 = [gender, vac, fever, co, f, s, l, h, d, hy, hd, a, hos, icu]
l1 = [age]
q=en.transform([l2])
r=scale.transform([l1])
user=np.hstack([q.toarray(),r])
if st.button("predict"):
    p=model.predict(user)
    if p==0:
        st.write("covid negative😷😷")
        
    else:
        st.write("covide positive😷😷")
        st.write("concern a doctor and get treatement....follow all the covid rules and be safe ")



