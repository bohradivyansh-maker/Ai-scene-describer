import streamlit as st
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration
import spacy
import io
import re

# Set Streamlit page config
st.set_page_config(
    page_title="AI Scene Describer (4GB VRAM Edition)",
    page_icon="📸",
    layout="wide"
)

# --- GENDER-NEUTRAL TEXT PROCESSING ---
def make_gender_neutral(text):
    """Replace gendered terms with gender-neutral alternatives."""
    # Dictionary of replacements (case-insensitive)
    replacements = {
        r'\bman\b': 'person',
        r'\bwoman\b': 'person',
        r'\bmen\b': 'people',
        r'\bwomen\b': 'people',
        r'\bguy\b': 'person',
        r'\bgirl\b': 'person',
        r'\bboy\b': 'person',
        r'\blady\b': 'person',
        r'\bgentleman\b': 'person',
        r'\bmale\b': 'person',
        r'\bfemale\b': 'person',
        r'\bhe\b': 'they',
        r'\bshe\b': 'they',
        r'\bhim\b': 'them',
        r'\bher\b': 'them',
        r'\bhis\b': 'their',
    }
    
    result = text
    for pattern, replacement in replacements.items():
        # Case-insensitive replacement while preserving original case
        result = re.sub(pattern, replacement, result, flags=re.IGNORECASE)
        # Handle capitalized versions
        result = re.sub(pattern.replace(r'\b', r'\b').capitalize(), 
                       replacement.capitalize(), result)
    
    return result

# --- MODEL LOADING & CACHING ---
@st.cache_resource
def load_models():
    """Load all models and processors into memory."""
    print("Loading models... This will run only once.")
    
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. Captioning Model (BLIP)
    # We will load this one heavy model. It's ~1GB.
    # If this fails with CUDA error, add: load_in_8bit=True
    # (Requires: pip install bitsandbytes)
    cap_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    
    try:
        # Try loading with 8-bit quantization for 4GB VRAM optimization
        cap_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base",
            load_in_8bit=True,
            device_map="auto"
        )
        print("Model loaded with 8-bit quantization!")
    except Exception as e:
        # Fallback to normal loading
        print(f"8-bit loading failed: {e}")
        print("Loading in full precision...")
        cap_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(device)
    
    # 2. NLP Model (spaCy) - This is small and runs on CPU
    nlp = spacy.load("en_core_web_sm")
    
    return cap_processor, cap_model, nlp, device

# --- MAIN ANALYSIS FUNCTION ---
def analyze_image(raw_image, cap_processor, cap_model, nlp, device):
    """Run BLIP and spaCy on the uploaded image."""
    
    # --- PART 1: CAPTIONING ---
    inputs_cap = cap_processor(images=raw_image, return_tensors="pt").to(device)
    out_cap = cap_model.generate(**inputs_cap, max_new_tokens=50)
    caption = cap_processor.decode(out_cap[0], skip_special_tokens=True)
    
    # Apply gender-neutral text processing
    caption_neutral = make_gender_neutral(caption)

    # --- PART 2: NLP (EXTRACTION) ---
    doc = nlp(caption_neutral)
    
    # Get all "noun chunks" (e.g., "two dogs", "the pavement")
    detected_objects = [chunk.text for chunk in doc.noun_chunks]
    
    # Get all verbs
    detected_actions = []
    for token in doc:
        if token.pos_ == "VERB":
            detected_actions.append(token.lemma_) # .lemma_ gets the root (e.g., 'playing' -> 'play')
            
    final_actions = list(set(detected_actions)) # De-duplicate

    return detected_objects, final_actions, caption_neutral

# --- STREAMLIT UI ---
st.title("📸 AI Scene Describer")
st.info("Upload an image. The AI will describe it, then use NLP to extract objects and actions.")

# Load models
with st.spinner("Loading AI Models... This may take a moment on first launch."):
    cap_processor, cap_model, nlp, device = load_models()

st.success(f"Models Loaded Successfully! (Running on {device.upper()})")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Read the image
    raw_image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Your Image")
        st.image(raw_image, caption="Image to be analyzed.", use_container_width=True)

    # Run the analysis
    with st.spinner(f"Running AI on {device.upper()}..."):
        detected_objects, final_actions, caption = analyze_image(
            raw_image, cap_processor, cap_model, nlp, device
        )
    
    with col2:
        st.subheader("🤖 AI Analysis")
        
        st.markdown("**Full Scene Description:**")
        st.success(f"\"{caption.capitalize()}\"")
        
        st.markdown("**Detected Objects (Nouns):**")
        st.write(" ".join(f"`{obj}`" for obj in detected_objects))

        st.markdown("**Detected Actions (Verbs):**")
        st.write(" ".join(f"`{act}`" for act in final_actions))
