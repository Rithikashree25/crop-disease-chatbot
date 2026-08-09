import os
import joblib
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
from sentence_transformers import SentenceTransformer
from supabase import create_client
import requests
import streamlit as st

st.set_page_config(page_title="Crop & Plant Disease Assistant", page_icon="🌱")

# ---------------- Setup ----------------

def load_env(path=".env"):
    env = {}
    if not os.path.exists(path):
        return env
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key_name, value = line.split("=", 1)
            env[key_name.strip()] = value.strip()
    return env


def get_credential(key, env_vars):
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return env_vars.get(key)


@st.cache_resource
def load_all_models():
    env_vars = load_env()
    supabase_url = get_credential("SUPABASE_URL", env_vars)
    supabase_key = get_credential("SUPABASE_KEY", env_vars)
    gemini_key = get_credential("GEMINI_API_KEY", env_vars)

    supabase_client = create_client(supabase_url, supabase_key)

    crop_model = joblib.load("crop_model.joblib")

    with open("classes.txt", "r", encoding="utf-8") as f:
        disease_classes = [line.strip() for line in f if line.strip()]

    disease_model = models.mobilenet_v2(weights=None)
    disease_model.classifier[1] = nn.Linear(disease_model.last_channel, len(disease_classes))
    disease_model.load_state_dict(torch.load("plant_disease_model.pth", map_location="cpu", weights_only=True))
    disease_model.eval()

    embed_model = SentenceTransformer("all-mpnet-base-v2")

    return supabase_client, crop_model, disease_classes, disease_model, embed_model, gemini_key


supabase, crop_model, disease_classes, disease_model, embed_model, GEMINI_API_KEY = load_all_models()

disease_transform = transforms.Compose([
    transforms.Resize((160, 160)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# ---------------- Tool functions ----------------

def predict_crop(N, P, K, temperature, humidity, ph, rainfall):
    sample = [[N, P, K, temperature, humidity, ph, rainfall]]
    prediction = crop_model.predict(sample)[0]
    confidence = max(crop_model.predict_proba(sample)[0]) * 100
    return prediction, confidence


def predict_disease(image):
    input_tensor = disease_transform(image).unsqueeze(0)
    with torch.no_grad():
        output = disease_model(input_tensor)
        probs = torch.softmax(output, dim=1)[0]
        idx = torch.argmax(probs).item()
        confidence = probs[idx].item() * 100
    return disease_classes[idx], confidence


def get_disease_info_direct(disease_name_display):
    clean_name = disease_name_display.replace("___", " ").replace("__", " ").replace("_", " ").strip()
    clean_name = " ".join(clean_name.split())
    response = supabase.table("disease_knowledge").select("content").ilike("disease_name", f"%{clean_name}%").execute()
    if response.data:
        return response.data[0]["content"]
    return None


def search_disease_knowledge(query_text, top_k=1):
    query_embedding = embed_model.encode(query_text).tolist()
    result = supabase.rpc("match_disease_knowledge", {
        "query_embedding": query_embedding,
        "match_count": top_k
    }).execute()
    if result.data:
        return result.data[0]["content"]
    return None


def ask_gemini(prompt):
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-latest:generateContent?key={GEMINI_API_KEY}"
    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    response = requests.post(endpoint, json=payload)
    response.raise_for_status()
    data = response.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]

# ---------------- Chatbot orchestration ----------------

def handle_disease_image(image):
    disease_name, confidence = predict_disease(image)
    info = get_disease_info_direct(disease_name)
    if info is None:
        info = "No detailed information found for this class in the knowledge base."

    prompt = f"""A student uploaded a photo of a plant leaf. Our image classifier detected: {disease_name} (confidence: {confidence:.1f}%).

Here is reference information about this condition:
{info}

Please write a friendly, clear response for the student explaining:
1. What disease/condition was detected
2. Why it happens
3. How to treat it
4. How to prevent it in future

Keep it conversational and easy to understand for a student, not overly technical."""

    return ask_gemini(prompt), disease_name, confidence


def handle_crop_question(N, P, K, temperature, humidity, ph, rainfall):
    crop, confidence = predict_crop(N, P, K, temperature, humidity, ph, rainfall)

    prompt = f"""A student wants a crop recommendation based on these soil/weather conditions:
Nitrogen: {N}, Phosphorus: {P}, Potassium: {K}, Temperature: {temperature}C, Humidity: {humidity}%, pH: {ph}, Rainfall: {rainfall}mm

Our model recommends: {crop} (confidence: {confidence:.1f}%)

Please write a friendly response explaining this recommendation to the student, including why these conditions suit this crop."""

    return ask_gemini(prompt)


def handle_general_question(question_text):
    info = search_disease_knowledge(question_text)
    if info is None:
        prompt = f"A student asked: {question_text}\n\nPlease answer helpfully as a plant/agriculture assistant."
    else:
        prompt = f"""A student asked: {question_text}

Here is relevant reference information:
{info}

Please answer the student's question in a friendly, clear way using this information."""

    return ask_gemini(prompt)

# ---------------- Streamlit UI ----------------

st.title("🌱 Crop & Plant Disease Assistant")
st.caption("Ask a question, upload a leaf photo, or get a crop recommendation")

with st.sidebar:
    st.header("🌾 Crop Recommendation")
    st.write("Enter your soil and weather conditions:")
    N = st.number_input("Nitrogen (N)", value=90.0)
    P = st.number_input("Phosphorus (P)", value=42.0)
    K = st.number_input("Potassium (K)", value=43.0)
    temperature = st.number_input("Temperature (°C)", value=20.87)
    humidity = st.number_input("Humidity (%)", value=82.0)
    ph = st.number_input("Soil pH", value=6.5)
    rainfall = st.number_input("Rainfall (mm)", value=202.9)

    if st.button("Get Crop Recommendation"):
        with st.spinner("Thinking..."):
            answer = handle_crop_question(N, P, K, temperature, humidity, ph, rainfall)
        st.session_state.setdefault("messages", []).append({"role": "user", "content": "Requested a crop recommendation from the sidebar form."})
        st.session_state["messages"].append({"role": "assistant", "content": answer})

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

uploaded_image = st.file_uploader("📷 Upload a leaf photo for disease detection", type=["jpg", "jpeg", "png"])
if uploaded_image is not None:
    image = Image.open(uploaded_image).convert("RGB")
    st.image(image, caption="Uploaded photo", width=250)
    if st.button("Analyze this photo"):
        with st.spinner("Analyzing photo..."):
            answer, disease_name, confidence = handle_disease_image(image)
        st.session_state["messages"].append({"role": "user", "content": "Uploaded a leaf photo for disease detection."})
        st.session_state["messages"].append({"role": "assistant", "content": answer})
        st.rerun()

user_question = st.chat_input("Ask a question about crops or plant diseases...")
if user_question:
    st.session_state["messages"].append({"role": "user", "content": user_question})
    with st.spinner("Thinking..."):
        answer = handle_general_question(user_question)
    st.session_state["messages"].append({"role": "assistant", "content": answer})
    st.rerun()