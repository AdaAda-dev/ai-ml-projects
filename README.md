# AI & Machine Learning Projects

A collection of Python applications and notebooks I built during my data science and machine learning training with **GoMyCode (2024)**, with later project work completed in 2025. These projects were where I learned to build with Python — from the foundations of the language through to working applications: a chatbot, a speech-recognition app, a face-detection app, and a customer-churn prediction app, alongside notebooks covering the core machine learning workflow.

They are training projects, and I present them as exactly that: evidence of hands-on building, structured learning, and follow-through.

## Applications

| File | What it is | Built with |
|---|---|---|
| `chatbot.py` | A Streamlit chatbot that answers questions from a loaded text: the text is tokenised into sentences, preprocessed (stopword removal, lemmatisation) with NLTK, and the most relevant sentence is returned for a user's question | Python, Streamlit, NLTK |
| `speech.py` | A Streamlit speech-recognition app that captures microphone input and transcribes it, with a choice of recognition backends | Python, Streamlit, SpeechRecognition |
| `facial_detection.py` | A face-detection app using the Viola–Jones algorithm (Haar cascades) on a live webcam feed, with adjustable detection parameters and optional frame saving | Python, OpenCV, Streamlit |
| `espresso.py` | **Expresso Churn Connect** — a Streamlit app that predicts customer churn for Expresso, a telecoms provider in Mauritania and Senegal, from a trained random-forest model over client behaviour variables (tenure, recharge frequency, revenue, ARPU segment, and more) | Python, Streamlit, scikit-learn, pandas |

> Note: these apps were built as training checkpoints on my local machine, and some reference local data files (a source text for the chatbot, a Haar cascade XML, a pickled model and image for the churn app) that are not included in this repository. The code is shared as written, for review.

## Notebooks

| File | What it covers |
|---|---|
| `machine-learning-project.ipynb` | An end-to-end machine learning project (28 cells): data preparation and exploration with pandas/seaborn, then a comparison of models — KNN, logistic regression, decision trees, random forests, clustering — with evaluation metrics |
| `deep-learning-network.ipynb` | Deep learning checkpoint: building and evaluating a neural-network workflow |
| `deep-learning-foundations.ipynb` | Introductory deep learning with Keras: defining and training a first neural network |
| `support-vector-machines.ipynb` | Classification with support vector machines, plus hierarchical clustering (scipy) and model evaluation |
| `api-to-pandas.ipynb` | Pulling data from an API with `requests` and shaping it into a pandas DataFrame for analysis |
| `ola-bike-project-1.ipynb` · `-2` · `-3` | The three notebooks of my GoMyCode Data Scientist Bootcamp **final project, "Ola Bike Ride Request Demand Forecast"**: cleaning and exploration, feature work and modelling (regression, random forests, clustering), and evaluation with residual analysis and visualisation |
| `python-numpy.ipynb` | Python foundations: NumPy arrays and operations |
| `python-functions.ipynb` | Python foundations: defining and using functions |
| `python-data-structures.ipynb` | Python foundations: lists, dictionaries, and core data structures |
| `python-foundations.ipynb` | Python foundations: first steps with the language |

## Context

- **Programme:** GoMyCode data science / machine learning training checkpoints, June–October 2024; the capstone-style machine learning project notebook was finalised in May 2025.
- **Tools:** Python, Jupyter, pandas, NumPy, scikit-learn, Keras, matplotlib, seaborn, Streamlit, NLTK, OpenCV.
- **Level, honestly stated:** this is training-level work. My professional data work — in R and SQL, on public-health surveillance data at the Nigeria Centre for Disease Control and Prevention — sits on employer systems and cannot be shared here; my graduate bioinformatics computing is in the companion repository, `umgc-bioinformatics`.

## About me

Adanna Chiori — bioinformatics and health data professional (M.S. Biotechnology (Bioinformatics), University of Maryland Global Campus, Dec 2026), PMP®-certified, based in London, Ontario, Canada.

- Portfolio: https://adanna-chiori.intentcycle1.chatgpt.site/
- LinkedIn: https://www.linkedin.com/in/adannachiori
