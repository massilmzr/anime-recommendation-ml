import streamlit as st
import requests

st.title("Anime Recommendation System")

title = st.text_input("Enter anime title")
topn = st.slider("Number of recommendations", 1, 20, 5)

if st.button("Recommend"):
    if title:
        url = f"http://api:8000/recommend/{title}?topn={topn}"
        try:
            res = requests.get(url).json()
            if "error" in res:
                st.error(res["error"])
            else:
                for i, a in enumerate(res["recommendations"], 1):
                    st.write(f"{i}. {a}")
        except:
            st.error("Error connecting to API")
