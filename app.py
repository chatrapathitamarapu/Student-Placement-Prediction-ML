import streamlit as st
import pandas as pd
from analysis import model, X
st.title('Placement prediction demo')
values=[st.slider('CGPA',5.0,10.0,7.5),st.slider('Internships',0,3,1),st.slider('Projects',0,6,2),st.slider('Aptitude',35,99,65)]
st.write('Synthetic model probability:',float(model.predict_proba(pd.DataFrame([values],columns=X.columns))[0,1]))
st.caption('Educational demo; not suitable for hiring decisions.')
