# LipNet – Visual Speech Recognition using Deep Learning 🎥🧠

This repository contains an implementation of **LipNet**, a deep learning model that performs **visual speech recognition** directly from video sequences of lip movements.

It also includes a **Streamlit web application** that allows users to interact with the trained model — upload videos, perform inference, and visualize predictions in real time.

---

## 📖 Overview

**LipNet** is one of the first models to perform **end-to-end sentence-level lipreading**.  
It takes a sequence of video frames as input and outputs a corresponding text transcription using a spatiotemporal convolutional-recurrent neural network with **CTC (Connectionist Temporal Classification)** loss.

This implementation reproduces the core architecture proposed by *Assael et al. (2016)* and adds a user-friendly interface for experimentation and demo purposes.

---

## 🧩 Project Structure

```
LipNet/
├── LipNet.ipynb            # Jupyter notebook for training and evaluation
├── utils.py                # Helper functions for video and alignment loading
├── requirements.txt        # Python dependencies
├── .gitignore
├── LICENSE
│
└── app/
    ├── streamlitapp.py     # Streamlit web application
    ├── modelutil.py        # Model inference and loading utilities
    ├── utils.py            # Shared helper functions for the app
    └── __pycache__/        # Auto-generated files (ignored by Git)
```

---

## ⚙️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/AnarAghayarli/LipNet.git
   cd LipNet
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. (Optional) **Set up a virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate      # On macOS/Linux
   venv\Scripts\activate         # On Windows
   ```

---

## 🚀 Usage

### 🧠 Train or Test LipNet Model

Open the Jupyter notebook to train or test the LipNet model:
```bash
jupyter notebook LipNet.ipynb
```

Inside the notebook, you can:
- Preprocess video data using `utils.py`
- Build and train the LipNet model
- Evaluate predictions on test samples
- Visualize CTC-decoded output

---

### 🌐 Run the Streamlit Web App

To launch the web interface for testing the trained model:

```bash
cd app
streamlit run streamlitapp.py
```

Once launched, Streamlit will provide a local URL (usually [http://localhost:8501](http://localhost:8501)) where you can:
- Upload a short lipreading video
- View frame sequences
- Run model inference
- See the predicted transcription in real time

---

## 🧠 Model Architecture

LipNet consists of the following main components:

| Layer Type | Description |
|-------------|-------------|
| 3D Convolutional Layers | Capture spatiotemporal features across frames |
| Spatial Dropout | Regularization to prevent overfitting |
| Bidirectional GRU Layers | Sequence modeling in both time directions |
| Dense (Fully Connected) | Character probability output |
| CTC Loss | Allows sequence alignment without explicit labeling |

---

## 📊 Example Workflow

1. **Load data** from the GRID or similar dataset structure.
2. **Preprocess** frames and text alignments using `utils.py`.
3. **Train** the LipNet model with CTC loss.
4. **Evaluate** using the notebook or visualize predictions in Streamlit.

---

## 📂 Expected Dataset Structure

```
data/
├── s1/
│   ├── <video>.mpg
│   ├── <video>.mpg
│   └── ...
└── alignments/
    └── s1/
        ├── <video>.align
        ├── <video>.align
        └── ...
```

Each `.align` file contains phoneme/word alignments corresponding to the matching video file.

---

## 🧰 Dependencies

Listed in `requirements.txt`:

```
tensorflow>=2.9
opencv-python
numpy
matplotlib
pandas
tqdm
streamlit
```

Additional optional libraries may include `scikit-learn`, `keras`, or `torch`, depending on your configuration.

---

## 📈 Results and Visualization

After training, the notebook provides:
- Loss and accuracy plots
- Character-level and word-level prediction examples
- Visualization of video frames alongside predictions

The Streamlit app allows real-time testing on new videos and displays predicted transcriptions interactively.

---

## 🧪 Example Command Summary

| Action | Command |
|--------|----------|
| Clone the repository | `git clone https://github.com/AnarAghayarli/LipNet.git` |
| Install dependencies | `pip install -r requirements.txt` |
| Run notebook | `jupyter notebook LipNet.ipynb` |
| Run Streamlit app | `cd app && streamlit run streamlitapp.py` |

---

## 🪪 License

This project is licensed under the **MIT License** — see the `LICENSE` file for full details.

---

## 🙌 Acknowledgments

- **Original Paper:** *Assael et al., "LipNet: End-to-End Sentence-Level Lipreading" (2016)*  
- **TensorFlow/Keras** for model implementation  
- **Streamlit** for interactive deployment  
- **GRID Corpus** for providing benchmark lipreading datasets  

---

## 💡 Author

Developed by **Anar Aghayarli**  
Feel free to fork, modify, or improve this project — contributions are always welcome!