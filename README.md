# Voice-Signal-Processing-using-Python-GUI

![logo](https://github.com/Saurabh620/Voice-Signal-Processing-using-Python-GUI/blob/main/Screenshot%202023-12-21%20192640.png)

In this project we used TESS voice dataset and processed it and perform emotion prediction.
The principal objective of this endeavor is to employ sophisticated Signal Processing methodologies for the
purpose of decoding and scrutinizing emotional cues present in speech signals.

CNN and LSTM model is used in this project.
The system must effectively prepare the TESS dataset through various preprocessing steps, ensuring the data
is cleaned, normalized, and segmented for consistent analysis. It should implement signal processing
techniques such as waveplot generation, spectrogram computation, and feature extraction methods like
MFCCs and Mel spectrograms to capture essential audio features.

Dataset used in this project Toronto emotional speech set (TESS)
https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess

-------------------------------------------------------------------------------
## Steps to run this project

1. Download the dataset and add your path for dataset.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train/evaluate model using notebook:
   - `MainProgram.ipynb`
4. Make sure trained model exists at:
   - `model/SER_model.h5`

------------------------------------------------------------------------------------
## Streamlit UI (optimized)

This repo now includes a Streamlit interface in `streamlit_app.py`.

Run it with:

```bash
streamlit run streamlit_app.py
```

Features:
- Upload audio files (wav/mp3/ogg/flac/m4a)
- Automatic MFCC extraction (aligned with your notebook strategy)
- Class probability table + chart
- Fast model reuse via Streamlit cache

------------------------------------------------------------------------------------
Use Jupyter for training workflow and Streamlit for interactive prediction UI.
--------------------------------------------------------------------------------------
If you want documentation of this project and some help, mail me on rawatsaurabh620@gmail.com
