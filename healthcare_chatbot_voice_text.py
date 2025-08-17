# healthcare_chatbot_voice_text.py
# --------------------------------
import streamlit as st
import speech_recognition as sr
import pyttsx3
from transformers import pipeline
from datetime import datetime
import torch
import threading

# ----------  Configuration ----------
st.set_page_config(page_title="Healthcare AI Bot", page_icon="🩺", layout="centered")

PRIMARY_COLOR   = "#4F8EF7"
USER_BG_COLOR   = "#0D1014"
BOT_BG_COLOR    = "#140606"
TIMESTAMP_COLOR = "#888888"

# ----------  Load local language model ----------
@st.cache_resource
def load_model():
    return pipeline("text-generation", model="distilgpt2")

gen_model = load_model()

# ----------  Text-to-Speech  ----------
# Create the engine ONCE globally
tts = pyttsx3.init()

def speak(text):
    # Run speech synthesis in a thread to avoid blocking or event loop conflicts
    def run_speech():
        tts.say(text)
        tts.runAndWait()

    thread = threading.Thread(target=run_speech)
    thread.start()

# ----------  Basic rule-based health answers ----------
def query_dataset(user_input: str):
    user_input = user_input.lower()
    for _, row in csv_df.iterrows():
        if all(word in user_input for word in row["Question"].lower().split()[:3]):
            return row["Answer"]
    return None

def health_fallback(query:str) -> str:
    q = query.lower()
    health_data={
    "cancer": {
        "description": "A disease in which abnormal cells divide uncontrollably and destroy body tissue.",
        "symptoms": "Fatigue, lumps, weight loss, skin changes, unexplained pain."
    },
    "HIV/AIDS": {
        "description": "A virus that attacks the immune system. If untreated, it can lead to AIDS.",
        "symptoms": "Fever, weight loss, swollen lymph nodes, recurrent infections."
    },
    "infertility": {
        "description": "Inability to conceive after 1 year of trying.",
        "symptoms": "Irregular periods, hormonal imbalance, trouble conceiving."
    },
    "insomnia": {
        "description": "Difficulty falling or staying asleep.",
        "symptoms": "Fatigue, mood swings, difficulty concentrating."
    },
    "GERD": {
        "description": "A digestive disorder where stomach acid irritates the food pipe lining.",
        "symptoms": "Heartburn, regurgitation, chest pain, sore throat."
    },
    "epilepsy": {
        "description": "A neurological disorder marked by recurrent seizures.",
        "symptoms": "Seizures, fainting, muscle spasms, confusion."
    },
    "gout": {
        "description": "A form of arthritis causing severe pain and swelling in joints.",
        "symptoms": "Intense joint pain, redness, swelling, warmth."
    },
    "hearing loss": {
        "description": "Partial or complete inability to hear.",
        "symptoms": "Muffled hearing, trouble understanding speech."
    },
    "cataract": {
        "description": "A clouding of the lens of the eye that affects vision.",
        "symptoms": "Blurry vision, faded colors, glare sensitivity."
    },
    "glaucoma": {
        "description": "A group of eye conditions that damage the optic nerve.",
        "symptoms": "Gradual loss of vision, eye pain, halos around lights."
    },
    "sinusitis": {
        "description": "Inflammation of the sinuses.",
        "symptoms": "Facial pain, nasal congestion, headache, cough."
    },
    "alopecia": {
        "description": "Autoimmune condition causing hair loss.",
        "symptoms": "Patchy hair loss, bald spots on scalp or body."
    },
    "tonsillitis": {
        "description": "Inflammation of the tonsils.",
        "symptoms": "Sore throat, difficulty swallowing, swollen glands."
    },
    "rheumatoid arthritis": {
        "description": "An autoimmune disorder affecting joints.",
        "symptoms": "Joint pain, swelling, stiffness, fatigue."
    },
    "lupus": {
        "description": "A chronic autoimmune disease that can affect the skin, joints, and organs.",
        "symptoms": "Fatigue, rash, joint pain, swelling."
    },
    "celiac disease": {
        "description": "An immune reaction to eating gluten.",
        "symptoms": "Diarrhea, bloating, fatigue, weight loss."
    },
    "IBS": {
        "description": "Irritable Bowel Syndrome affects the large intestine.",
        "symptoms": "Bloating, gas, diarrhea, constipation, abdominal pain."
    },
    "Crohn’s disease": {
        "description": "A chronic inflammatory bowel disease.",
        "symptoms": "Diarrhea, weight loss, fatigue, abdominal cramps."
    },
    "ulcerative colitis": {
        "description": "A chronic disease causing inflammation of the colon.",
        "symptoms": "Bloody diarrhea, abdominal pain, weight loss."
    },
    "schizophrenia": {
        "description": "A severe mental disorder affecting how a person thinks, feels, and behaves.",
        "symptoms": "Hallucinations, delusions, disorganized thinking."
    },
    "bipolar disorder": {
        "description": "A mental health disorder with extreme mood swings.",
        "symptoms": "Episodes of mania and depression, sleep issues, irritability."
    },
    "OCD": {
        "description": "Obsessive-Compulsive Disorder involves unwanted repetitive thoughts and behaviors.",
        "symptoms": "Obsessions, compulsions, anxiety, distress."
    },
    "panic disorder": {
        "description": "An anxiety disorder with recurrent panic attacks.",
        "symptoms": "Sudden intense fear, heart palpitations, shortness of breath."
    },
    "vitamin D deficiency": {
        "description": "Low levels of vitamin D in the body.",
        "symptoms": "Fatigue, bone pain, muscle weakness, mood changes."
    },
    "osteoporosis": {
        "description": "A condition where bones become weak and brittle.",
        "symptoms": "Fractures, back pain, stooped posture."
    },
    "varicose veins": {
        "description": "Enlarged, twisted veins often seen in legs.",
        "symptoms": "Aching, heavy legs, swelling, visible veins."
    },
    "hypothermia": {
        "description": "Body loses heat faster than it can produce it.",
        "symptoms": "Shivering, confusion, drowsiness, slurred speech."
    },
    "heatstroke": {
        "description": "A condition caused by body overheating.",
        "symptoms": "High body temp, confusion, nausea, unconsciousness."
    },
    "dehydration": {
        "description": "A condition where the body lacks enough fluids.",
        "symptoms": "Thirst, dry mouth, dizziness, dark urine."
    },
    "dysentery": {
        "description": "Infection causing severe diarrhea with blood.",
        "symptoms": "Bloody stools, cramps, fever, nausea."
    },
    "conjunctivitis": {
        "description": "Also known as pink eye, inflammation of the conjunctiva.",
        "symptoms": "Redness, itching, discharge, teary eyes."
    },
    "jaundice": {
        "description": "Yellowing of the skin and eyes due to liver issues.",
        "symptoms": "Yellow skin, fatigue, dark urine, pale stool."
    },
    "scabies": {
        "description": "A skin infestation by the mite Sarcoptes scabiei.",
        "symptoms": "Intense itching, rash, small bumps or blisters."
    },
    "ringworm": {
        "description": "A fungal infection of the skin.",
        "symptoms": "Red, scaly, itchy circular patches."
    },
    "tonsil stones": {
        "description": "Small lumps in the tonsils made of debris.",
        "symptoms": "Bad breath, sore throat, white spots in tonsils."
    },
    "motion sickness": {
        "description": "Disorder caused by repetitive motion.",
        "symptoms": "Nausea, vomiting, dizziness, cold sweats."
    },
    "blurred vision": {
        "description": "Loss of sharpness of eyesight.",
        "symptoms": "Unclear or hazy vision, eye strain, headaches."
    },
    "nosebleeds": {
        "description": "Bleeding from the inside of your nose.",
        "symptoms": "Visible blood, nasal irritation, crusting."
    }
}

    symptom_keywords = ["symptom", "sign", "feel", "effect", "manifest", "indication", "show", "how does it present", "what are the symptoms", "what signs", "what feels like"]

    for condition, info in health_data.items():
        if condition in q:
            if any(word in q for word in symptom_keywords):
                return info.get("symptoms", info.get("description"))
            else:
                return info.get("description")

    return "Sorry, I don't have information on that topic. Please consult a healthcare professional."

# ----------  Voice input ----------
def listen() -> str:
    r = sr.Recognizer()
    with sr.Microphone() as source:
        st.info("Listening… Speak now 🎙️", icon="🎤")
        audio = r.listen(source, phrase_time_limit=6)
    try:
        return r.recognize_google(audio)
    except sr.UnknownValueError:
        return "Sorry, I couldn't understand that."
    except sr.RequestError:
        return "Speech-recognition service unavailable."

# ----------  Initialise session state ----------
if "messages" not in st.session_state:
    st.session_state.messages = []   # list of dicts {role, text, time}

# ----------  Helper: add message ----------
def add_message(role:str, text:str):
    st.session_state.messages.append({
        "role": role,
        "text": text,
        "time": datetime.now().strftime("%I:%M %p")
    })

# ----------  Sidebar ----------
with st.sidebar:
    st.header("⚙️  Settings")
    tts_state = st.checkbox("🔈  Speak bot replies", value=True)
    st.markdown("---")
    st.markdown("Built with **Streamlit**, **SpeechRecognition**, **pyttsx3**, and **Hugging Face Transformers**.")

# ----------  Main UI ----------
st.title("🩺 Healthcare AI Chatbot")

# 1️⃣  Show chat history
chat_container = st.container()
with chat_container:
    for msg in st.session_state.messages:
        bg = USER_BG_COLOR if msg["role"] == "user" else BOT_BG_COLOR
        icon = "🧑" if msg["role"] == "user" else "🤖"
        st.markdown(
            f"""
            <div style="background-color:{bg}; border-radius:8px; padding:8px 12px; margin-bottom:6px;">
                <span style="font-size:20px;">{icon}</span>
                <span style="margin-left:4px;">{msg['text']}</span>
                <span style="float:right; font-size:12px; color:{TIMESTAMP_COLOR};">{msg['time']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("")

# 2️⃣  Input row (text + buttons)
col1, col2, col3 = st.columns([5,1,1])
with col1:
    user_text = st.text_input("Type your question", key="text_input", label_visibility="collapsed")
with col2:
    send_clicked  = st.button("📨 Send")
with col3:
    voice_clicked = st.button("🎤 Voice")

# 3️⃣  Handle interactions
if send_clicked and user_text.strip():
    add_message("user", user_text)
    
    # Initialize or clear before widget
    if "text_input" not in st.session_state:
        st.session_state.text_input = ""

        user_input = st.text_input("Enter your text", key="text_input")

elif voice_clicked:
    spoken_text = listen()
    add_message("user", spoken_text)
    user_text = spoken_text  # reuse in bot logic
else:
    user_text = ""  # ensure empty if nothing sent

# 4️⃣  If user sent something, generate bot reply
if user_text.strip():
    # rule-based first
    reply = health_fallback(user_text)
    if not reply:
        # fallback to small GPT-2
        reply = gen_model(user_text, max_length=60, do_sample=True, temperature=0.7)[0]["generated_text"]
    add_message("bot", reply)

    # speak if enabled
    if tts_state:
        speak(reply)

    # rerun to refresh UI immediately
    st.rerun()


