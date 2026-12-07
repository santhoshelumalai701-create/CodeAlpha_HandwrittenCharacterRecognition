# Handwritten Character Recognition

## Project Overview
This project recognizes handwritten characters using
a Convolutional Neural Network (CNN).

It uses the EMNIST ByClass dataset to train a deep
learning model that recognizes handwritten letters
and digits.

The application allows users to upload an image
containing one handwritten character and displays
the predicted character with its confidence score.

## Features
- Recognizes uppercase and lowercase letters
- Recognizes digits from 0 to 9
- Displays prediction confidence
- Shows the top 3 predictions
- Streamlit web interface

## Technologies Used
- Python
- TensorFlow
- TensorFlow Datasets
- NumPy
- Pillow
- Streamlit
- Matplotlib

## Dataset
EMNIST ByClass

## Model Performance
Test accuracy: 85.1%

## Project Structure
- trainv2.py: Model training
- app.py: Streamlit application
- handwritten_character_model_v2.keras: Trained model
- requirements.txt: Required libraries
- screenshots/: Application screenshots

## Installation

Install the required libraries:

pip install -r requirements.txt

## Run the Application

streamlit run app.py

## Project Demo

[Watch the Handwritten Character Recognition Demo](demo.mp4)

## Limitations
The application recognizes one handwritten
character at a time. It does not recognize
complete words or sentences.

## Author
E. Santhosh
