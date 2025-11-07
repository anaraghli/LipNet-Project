import streamlit as st
import os
import uuid
import tensorflow as tf
import subprocess
from utils import load_data, num_to_char
from modelutil import load_model

# Set layout
st.set_page_config(layout='wide')

# Sidebar
with st.sidebar:
    st.image('https://www.onepointltd.com/wp-content/uploads/2020/03/inno2.png')
    st.title('VisualSpeechNet')
    st.info('This application is originally developed from the LipNet deep learning model.')

st.title('LipNet Full Stack App')

# Video selection
video_dir = os.path.join('..', 'data', 's1')
options = [f for f in os.listdir(video_dir) if f.endswith('.mpg')]
selected_video = st.selectbox('Choose video', options)

col1, col2 = st.columns(2)

if selected_video:
    file_path = os.path.join(video_dir, selected_video)
    base_name = os.path.splitext(selected_video)[0]
    unique_mp4_name = f"converted_{base_name}_{uuid.uuid4().hex[:6]}.mp4"

    input_path = os.path.abspath(file_path)
    output_path = os.path.abspath(unique_mp4_name)

    # Convert video with FFmpeg
    # Specify the FULL path to ffmpeg.exe here.  Use a raw string.
    ffmpeg_path = r'C:\ffmpeg-7.1.1\ffmpeg-7.1.1\bin\ffmpeg.exe'  # <-- CHANGE THIS TO YOUR ACTUAL FFmpeg PATH
    ffmpeg_cmd = [
        ffmpeg_path,
        '-y',  # Overwrite existing files without asking
        '-i',
        input_path,
        '-vcodec',
        'libx264',  #  Use libx264 for H.264 encoding (good compatibility)
        output_path
    ]
    try:
        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True, check=True)
        #  Use check=True to raise an exception on non-zero exit
    except subprocess.CalledProcessError as e:
        st.error(f"Video conversion failed!  FFmpeg returned an error.")
        st.error(f"FFmpeg command: {ffmpeg_cmd}")  # Show the command
        st.code(e.stderr)  # Display the error message from FFmpeg
        st.stop()  # Stop execution here, as video conversion is crucial

    with col1:
        st.info('The video below displays the converted video in mp4 format')
        if os.path.exists(output_path):
            try:
                with open(output_path, 'rb') as f:
                    video_bytes = f.read()
                st.video(video_bytes)
            except Exception as e:
                st.error(f"Error displaying video: {e}")
                st.error(f"The video file was created at {output_path}, but there was an error reading it.")

        else:
            st.error("Video conversion was reported as successful, but the output file is missing!")
            st.error(f"Expected output path: {output_path}")

    with col2:
        st.info('This is what the model sees')
        try:
            video, annotations = load_data(tf.convert_to_tensor(file_path))
            st.info('The prediction is --')
            model = load_model() # Load the model
            #  Add code to use the model to make a prediction.
            #  The original code just displays the ground truth.
            #  You'll need to adapt this based on how your model.py
            #  expects input and returns predictions.
            #  Here's a placeholder for the prediction logic:
            # predictions = model.predict(video) #  <--  Adapt this line
            # decoded_prediction = tf.strings.reduce_join(num_to_char(predictions)).numpy().decode('utf-8') # <-- Adapt
            converted_prediction = tf.strings.reduce_join(num_to_char(annotations)).numpy().decode('utf-8')
            st.text(converted_prediction) #  Display the *ground truth*
        except Exception as e:
            st.error(f"Error during prediction: {e}")
