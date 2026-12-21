# MovieIQ: Predictive Analytics on Film Success

A machine learning project that analyses movies and predicts whether a movie will be successful (revenue > budget), with an interactive Streamlit dashboard.

**Live app:** https://movieiq-karishma.streamlit.app/
(If you see a "gone to sleep" message, click "Yes, get this app back up!" and wait about a minute.)

## Files
- `MovieIQ_analysis.ipynb`: data preparation, EDA, statistical tests, Random Forest model and written answers
- `MovieIQ.py`: Streamlit app
- `movies.csv`: dataset (2000 movies)
- `model.pkl`: trained Random Forest model
- `requirements.txt`: libraries needed
- `assets/`: saved charts

## Run locally
```
pip install -r requirements.txt
streamlit run MovieIQ.py
```