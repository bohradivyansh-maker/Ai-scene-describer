# AI Scene Describer - Streamlit App

An AI-powered image analysis application that uses BLIP (Bootstrapping Language-Image Pre-training) for image captioning and spaCy for natural language processing to extract objects and actions from images.

## Features

- 🖼️ **Image Upload**: Support for JPG and PNG images
- 🤖 **AI Image Captioning**: Uses Salesforce's BLIP model to generate descriptive captions
- 🔍 **Object Detection**: Extracts noun chunks to identify objects in the scene
- 🎬 **Action Detection**: Identifies verbs to determine what's happening in the image
- 💾 **Memory Optimization**: Supports 8-bit model loading for GPUs with limited VRAM (4GB)

## Installation

All dependencies are already installed! The project includes:

- **streamlit**: Web app framework
- **torch**: PyTorch for deep learning
- **transformers**: Hugging Face transformers (BLIP model)
- **pillow**: Image processing
- **spacy**: Natural language processing
- **bitsandbytes**: 8-bit model quantization for memory efficiency

## Running the App

To start the Streamlit app, run:

```powershell
streamlit run app.py
```

Or with the full path:

```powershell
& "D:/Sem 7/DL/Project final/venv/Scripts/python.exe" -m streamlit run app.py
```

The app will automatically open in your default web browser at `http://localhost:8501`

## How It Works

1. **Upload an Image**: Click the file uploader and select a JPG or PNG image
2. **AI Analysis**: The app will:
   - Load the BLIP image captioning model (cached after first load)
   - Generate a descriptive caption of the image
   - Use spaCy NLP to extract:
     - **Objects**: Noun chunks from the caption
     - **Actions**: Verb lemmas from the caption
3. **View Results**: See the detected objects, actions, and full AI-generated caption

## Memory Optimization

The app is configured to use **8-bit quantization** by default, which reduces VRAM usage significantly:

- Without 8-bit: ~2-3GB VRAM required
- With 8-bit: ~1-1.5GB VRAM required

This makes it possible to run on GPUs with only 4GB VRAM!

### Fallback to CPU

If you don't have a CUDA-compatible GPU or if bitsandbytes isn't working, the app will automatically fall back to:
1. Full precision on GPU (if available)
2. CPU mode (slower but works on any machine)

## Troubleshooting

### CUDA Out of Memory Error

If you encounter this error even with 8-bit loading:

1. **Close other GPU-intensive applications**
2. **Reduce batch size**: The app already processes one image at a time
3. **Force CPU mode**: Edit `app.py` and change the model loading to use CPU:

```python
device = "cpu"
model = model.to(device)
```

### Model Loading Takes Long

The first time you run the app, it will download the BLIP model (~1GB) from Hugging Face. This is a one-time download and will be cached locally.

## Project Structure

```
Project final/
├── app.py                 # Main Streamlit application
├── requirements.txt       # Python dependencies
├── README.md             # This file
└── venv/                 # Virtual environment
```

## Technologies Used

- **BLIP**: Salesforce's state-of-the-art image captioning model
- **spaCy**: Industrial-strength NLP library
- **Streamlit**: Fast way to build data apps
- **PyTorch**: Deep learning framework
- **Hugging Face Transformers**: Pre-trained model library

## Example Use Cases

- 📸 Analyze photos to get automatic descriptions
- 🎨 Understand scene composition
- 🔍 Extract key objects and actions from images
- 📚 Generate captions for accessibility
- 🤖 Experiment with AI vision models

## Credits

- BLIP Model: [Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base)
- spaCy: [https://spacy.io/](https://spacy.io/)
- Streamlit: [https://streamlit.io/](https://streamlit.io/)

---

**Happy Scene Describing! 🎨🤖**
