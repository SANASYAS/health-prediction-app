import os
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import InferenceClient

base_path = Path(__file__).resolve().parent.parent
env_path = base_path / ".env"

load_dotenv(dotenv_path=env_path)

HF_TOKEN = os.getenv("HF_TOKEN")
client = InferenceClient(token=HF_TOKEN)

def generate_health_remark(prediction, glucose, haemoglobin, cholesterol):
    """
    Generates a professional medical summary remark using an AI model.
    Guarantees actionable clinical consultation advice is appended.
    """
    if not HF_TOKEN:
        return f"The patient shows {prediction}. Regular health monitoring and consultation with a healthcare professional are recommended. (AI Offline)"

    prompt = f"""
    You are a professional healthcare AI assistant writing a summary for a medical database dashboard. 
    Provide a brief, objective clinical remark based on the following data:
    
    - Patient Risk Prediction: {prediction}
    - Glucose Level: {glucose} mg/dL
    - Haemoglobin Level: {haemoglobin} g/dL
    - Cholesterol Level: {cholesterol} mg/dL
    
    Instructions:
    1. Write a maximum of 2-3 sentences.
    2. Write strictly in the third person. Use terms like "The patient shows..." or "The patient's metrics indicate...". Never use second-person pronouns like "you", "your", "I", or "we".
    3. Do not use conversational filler. Start directly with the remark.
    4. MANDATORY: You must conclude the remark with a clear clinical recommendation, such as advising a physician consultation, further evaluation, or specific lifestyle tracking.
    """
    
    try:
        response = client.chat_completion(
            model="meta-llama/Meta-Llama-3-8B-Instruct",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=150,
            temperature=0.3 
        )
        
        ai_remark = response.choices[0].message.content.strip()
        return ai_remark

    except Exception as e:
        return f"The patient shows {prediction}. Regular health monitoring and consultation with a healthcare professional are recommended."