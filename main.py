from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from groq import Groq
from gtts import gTTS
import os
import io
import base64
import numpy as np
from PIL import Image
import tensorflow as tf

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

MODEL_PATH = "injury_model.h5"
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ CNN Model loaded successfully!")
except Exception as e:
    print(f"⚠️ Could not load model. Error: {e}")
    model = None

CLASS_NAMES = ['Burn', 'Cut', 'Snake Bite', 'Sprain']

# --- BULLETPROOF AUDIO GENERATOR ---
def generate_audio_base64(text: str, lang_code: str):
    try:
        # Extract just the language part (e.g., 'kn' from 'kn-IN')
        short_lang = lang_code.split('-')[0]
        tts = gTTS(text=text, lang=short_lang)
        
        # Save to memory instead of a file
        fp = io.BytesIO()
        tts.write_to_fp(fp)
        fp.seek(0)
        
        # Convert to a string the frontend can easily play
        return base64.b64encode(fp.read()).decode('utf-8')
    except Exception as e:
        print(f"Audio generation failed: {e}")
        return None

@app.get("/")
def read_root():
    return {"message": "First Aid API is running!"}

@app.post("/api/chat")
async def chat_with_ai(query: str = Form(...), language: str = Form("en-IN")):
    system_prompt = f"""You are an elite emergency medical responder. 
    Provide immediate, step-by-step first aid.
    Respond ONLY in {language}. Keep it to exactly 4 to 6 concise bullet points.
    CRITICAL RULE: Do NOT include conversational filler, do NOT translate the user's text, and do NOT ask follow-up questions. Output ONLY the bullet points."""
    
    chat_completion = client.chat.completions.create(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query} # FIX: Added the user's query back in!
        ],
        model="llama-3.1-8b-instant", 
        temperature=0.2, 
    )
    
    advice_text = chat_completion.choices[0].message.content
    audio_data = generate_audio_base64(advice_text, language)
    
    return {"advice": advice_text, "audio": audio_data}

@app.post("/api/analyze-image")
async def analyze_image(file: UploadFile = File(...), language: str = Form("en-IN")):
    if model is None:
        return {"injury": "Model Offline", "treatment": "The CNN model is not loaded.", "audio": None}
        
    contents = await file.read()
    image = Image.open(io.BytesIO(contents)).convert('RGB')
    
    image = image.resize((224, 224))
    img_array = np.array(image) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    
    predictions = model.predict(img_array)
    predicted_class = CLASS_NAMES[np.argmax(predictions)]
    
    system_prompt = f"""Provide immediate first aid for the detected injury. 
        Respond ONLY in {language}. Keep it to 4 to 6 concise bullet points.
        CRITICAL RULE: Do NOT include conversational filler, do NOT add translation notes, and do NOT ask follow-up questions. Output ONLY the medical bullet points."""
        
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"My camera detected a '{predicted_class}' injury. Give me the treatment steps."}
        ],
        max_tokens=800,
        temperature=0.0
    )
    
    treatment_text = response.choices[0].message.content
    audio_data = generate_audio_base64(treatment_text, language)
    
    return {
        "injury": predicted_class,
        "treatment": treatment_text,
        "audio": audio_data
    }