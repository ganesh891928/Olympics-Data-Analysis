import streamlit as st

from views import explore, predict

st.set_page_config(page_title="Olympics Analytics", page_icon="🏅", layout="wide")

page = st.navigation({
    "": [st.Page(explore.home, title="Overview", icon=":material/home:", default=True)],
    "Explore": [
        st.Page(explore.medal_tally, title="Medal tally", icon=":material/trophy:", url_path="medals"),
        st.Page(explore.trends, title="Trends", icon=":material/trending_up:", url_path="trends"),
        st.Page(explore.country, title="Country profile", icon=":material/flag:", url_path="country"),
        st.Page(explore.athletes, title="Athletes", icon=":material/person:", url_path="athletes"),
    ],
    "Predict": [
        st.Page(predict.forecast, title="Medal forecast", icon=":material/query_stats:",
                url_path="forecast"),
        st.Page(predict.athlete, title="Athlete predictor", icon=":material/sprint:",
                url_path="predictor"),
    ],
})
page.run()
