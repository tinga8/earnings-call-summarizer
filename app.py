import streamlit as st
import os
from groq import Groq

# 1. Page Configuration
st.set_page_config(page_title="AI Earnings Call Summariser", page_icon="📊", layout="wide")
st.title("📊 Automated AI Earnings Call Summariser")
st.caption("Processes both audio and text documents completely free using Groq Cloud AI.")

# 2. Securely Fetch API Key from Streamlit Hidden Settings
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("Please add your GROQ_API_KEY to Streamlit Secrets.")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)

# 3. Create Selection Tabs
tab1, tab2 = st.tabs(["📝 Text Processing", "🎙️ Audio Processing"])

# Framework for processing and summarizing text
def run_summary_pipeline(text_content):
    prompt = f"""
    You are an expert financial analyst. Analyze the following earnings call text and provide a structured summary.
    Format exactly like this:
    1. Executive Summary: (2-3 sentences overview)
    2. Key Financial Metrics: (Revenue, EPS, Guidance details)
    3. Strategic Highlights: (Bullet points of core initiatives)
    4. Risks & Headwinds: (Challenges mentioned by management)
    
    Transcript content:
    {text_content}
    """
    try:
        completion = client.chat.completions.create(
            model="llama3-70b-8192",  # Updated to Groq's active high-capacity model
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2
        )
        # Added [0] list index array fix to resolve the 'list object has no attribute' error
        return completion.choices[0].message.content
    except Exception as e:
        return f"Error running AI summary: {e}"

# --- TAB 1: TEXT PROCESSING ---
with tab1:
    st.subheader("Paste Earnings Call Transcript")
    user_text = st.text_area("Paste text data here:", height=300, placeholder="Paste your raw transcript text lines here...")
    if st.button("Summarise Text Document", type="primary"):
        if user_text.strip():
            with st.spinner("Analyzing text analytics..."):
                summary_output = run_summary_pipeline(user_text)
                st.success("Analysis Complete!")
                st.markdown(summary_output)
        else:
            st.warning("Please paste some text before clicking the button.")

# --- TAB 2: AUDIO PROCESSING ---
with tab2:
    st.subheader("Upload Earnings Call Audio File")
    uploaded_audio = st.file_uploader("Upload audio format (.mp3, .wav, .m4a)", type=["mp3", "wav", "m4a"])
    if st.button("Transcribe & Summarise Audio", type="primary"):
        if uploaded_audio is not None:
            with st.spinner("Processing audio file with Whisper (Free Tier)..."):
                try:
                    # Save temporary file locally
                    with open("temp_audio_file", "wb") as f:
                        f.write(uploaded_audio.read())
                    
                    # Call Free Groq Whisper API Turbo engine
                    with open("temp_audio_file", "rb") as audio_file:
                        transcription = client.audio.transcriptions.create(
                            file=("temp_audio_file", audio_file.read()),
                            model="whisper-large-v3-turbo",  # Active fast transcription engine
                            response_format="text"
                        )
                    
                    st.info("Audio transcribed successfully! Generating financial summary...")
                    
                    # Run the text summary pipeline on the generated audio transcript text
                    final_summary = run_summary_pipeline(transcription)
                    st.success("Analysis Complete!")
                    st.markdown(final_summary)
                    
                    # Clean up file space
                    os.remove("temp_audio_file")
                    
                except Exception as e:
                    st.error(f"An error occurred during audio processing: {e}")
        else:
            st.warning("Please upload an audio file first.")
