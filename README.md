🏥 Health Prediction Application

An AI-powered web dashboard built with Streamlit for managing patient records, predicting health risk classifications using integrated Machine Learning models, and generating automated clinical health summaries using Large Language Models via the Hugging Face Serverless API.

Features

- Interactive KPI Analytics Dashboard: Live distribution charts and health metrics.
- Patient Management (CRUD): Smooth forms to Add, View, Update, and Delete patients.
- Automated AI Remarks: Integrates Llama-3-8B-Instruct over Hugging Face to generate objective, third-person clinical observations.
- Data Integrity Safety: Relies on robust validation algorithms and enforces unique email structures across database layers.

Technology Stack

- Frontend / UI: Streamlit, Plotly Express
- Backend Framework: Python 3.11
- Database Engine: SQLite3
- AI Core Integration: Hugging Face Inference API ('huggingface_hub'), 'python-dotenv'

Installation & Setup

1. Clone the repository:
   git clone [https://github.com/SANASYAS/health-prediction-app.git](https://github.com/SANASYAS/health-prediction-app.git)
   cd health-prediction-app

2. Set up the Virtual Environment:
   python -m venv venv
   On Windows use: .\venv\Scripts\activate

3. Install dependencies:
   pip install -r requirements.txt

4. Environment Variables Configuration:
   Create a .env file in the root directory and add your private Hugging Face Access Token:
   HF_TOKEN=your_huggingface_access_token_here

5. Initialize Database Tables:
   python backend/database.py

6. Run the Streamlit Application:
   streamlit run frontend/app.py
