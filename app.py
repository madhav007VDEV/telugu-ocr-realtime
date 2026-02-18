import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
from PIL import Image
import easyocr
import time

st.set_page_config(page_title="Telugu Real-time OCR", page_icon="🔠", layout="wide")

st.title("🔠 Telugu Real-time OCR & Character Recognition")
st.markdown("""
This app features two modes:
1. **Character Classification**: Uses a custom CNN trained on synthetic Telugu characters.
2. **Real-time Word Detection**: Uses EasyOCR to detect and recognize full Telugu words from images.
""")

# --- Sidebar ---
st.sidebar.header("Settings")
mode = st.sidebar.radio("Choose Mode", ["Real-time Word Detection", "Character Classification"])

@st.cache_resource
def load_custom_model():
    try:
        return tf.keras.models.load_model('telugu_ocr_model.h5')
    except:
        return None

@st.cache_resource
def load_easyocr():
    # Load EasyOCR for Telugu
    return easyocr.Reader(['te', 'en'])

model = load_custom_model()
reader = load_easyocr()

# --- Telugu Mapping (Achulu) ---
TELUGU_VOWELS = [
    '\u0C05', '\u0C06', '\u0C07', '\u0C08', '\u0C09', '\u0C0A', '\u0C0B', 
    '\u0C0E', '\u0C0F', '\u0C10', '\u0C12', '\u0C13', '\u0C14'
]

if mode == "Character Classification":
    st.header("🖊️ Character Classification")
    st.write("Upload a single Telugu character image for recognition.")
    
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"], key="char_upload")
    
    if uploaded_file:
        image = Image.open(uploaded_file).convert('L')
        st.image(image, caption="Uploaded Character", width=150)
        
        if model:
            img = np.array(image)
            img = cv2.resize(img, (64, 64))
            img = img.reshape(1, 64, 64, 1).astype('float32') / 255
            
            prediction = model.predict(img)
            char_idx = np.argmax(prediction)
            
            if char_idx < len(TELUGU_VOWELS):
                char_detected = TELUGU_VOWELS[char_idx]
                st.success(f"Detected Character: **{char_detected}**")
            else:
                st.write(f"Detected Index: {char_idx}")
        else:
            st.error("Custom model 'telugu_ocr_model.h5' not found. Please run training.")

elif mode == "Real-time Word Detection":
    st.header("📸 Real-time Word Detection")
    st.write("Detect full Telugu words and sentences from an image.")
    
    source = st.radio("Source", ["Image Upload", "Live Stream (Demo)"])
    
    if source == "Image Upload":
        uploaded_file = st.file_uploader("Upload Word Image", type=["jpg", "png", "jpeg"], key="word_upload")
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            if st.button("Detect Words"):
                with st.spinner("Analyzing text..."):
                    img_np = np.array(image)
                    results = reader.readtext(img_np)
                    
                    if results:
                        st.subheader("Detected Text:")
                        for (bbox, text, prob) in results:
                            st.write(f"- **{text}** (Confidence: {prob*100:.2f}%)")
                            
                        # Draw bounding boxes
                        for (bbox, text, prob) in results:
                            (tl, tr, br, bl) = bbox
                            tl = (int(tl[0]), int(tl[1]))
                            br = (int(br[0]), int(br[1]))
                            cv2.rectangle(img_np, tl, br, (0, 255, 0), 2)
                        
                        st.image(img_np, caption="Detection Result", use_column_width=True)
                    else:
                        st.warning("No Telugu text detected.")
                        
    elif source == "Live Stream (Demo)":
        st.info("Live real-time detection via webcam requires 'streamlit-webrtc'. For this demo, please upload a photo from your camera.")
        st.write("Feature incoming...")
