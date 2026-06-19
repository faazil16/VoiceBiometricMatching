import streamlit as st
from speechbrain.inference.speaker import SpeakerRecognition
import librosa

st.title("Voice Biometric Matching")

@st.cache_resource
def load_model():
    return SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="./pretrained_models"
    )

verification = load_model()

audio1 = st.file_uploader("Upload Audio 1", type=["wav"])
audio2 = st.file_uploader("Upload Audio 2", type=["wav"])

if audio1 and audio2:

    with open("audio1.wav", "wb") as f:
        f.write(audio1.getbuffer())

    with open("audio2.wav", "wb") as f:
        f.write(audio2.getbuffer())

    if st.button("Compare Voices"):

        score, prediction = verification.verify_files(
            "audio1.wav",
            "audio2.wav"
        )

        score = float(score)

        duration1 = librosa.get_duration(path="audio1.wav")
        duration2 = librosa.get_duration(path="audio2.wav")

        # Quality Check
        if duration1 < 3 or duration2 < 3:
            st.error("Audio too short. Minimum 3 seconds required.")
            st.stop()

        threshold = 0.65

        if score >= threshold:

            result = {
                "prediction": "SAME_PERSON",
                "similarity_score": round(score, 4),
                "threshold": threshold,
                "confidence_label": "High" if score > 0.80 else "Medium",
                "recording_1_duration_sec": round(duration1, 1),
                "recording_2_duration_sec": round(duration2, 1),
                "quality_status": "PASS",
                "message": "Similarity score is above threshold. The recordings are likely from the same speaker."
            }

            st.success("SAME PERSON")

        else:

            result = {
                "prediction": "DIFFERENT_PERSON",
                "similarity_score": round(score, 2),
                "threshold": threshold,
                "confidence_label": "Low",
                "recording_1_duration_sec": round(duration1, 1),
                "recording_2_duration_sec": round(duration2, 1),
                "quality_status": "PASS",
                "message": "Similarity score is below threshold. The recordings are likely from different speakers."
            }

            st.error("DIFFERENT PERSON")

        st.json(result)