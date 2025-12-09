                                                    🌿 Plant Disease Detection

📌 Project Overview
This project trains a ResNet50-based model to classify plant diseases from leaf images.
It includes:
Extracting and preparing data from a RAR file
Data preprocessing (Augmentation + Normalization)
Model training in two stages (Freeze + Fine-tuning)
Saving the best model and class names
Building a Streamlit app for real-time predictions

📁 Project Structure
1️⃣ Training Script
The training code performs the following steps:
Extracts dataset from a .rar archive
Detects the number of classes dynamically
Splits data into Training and Validation sets
Applies data augmentation
Builds a modified ResNet50 with custom fully connected layers
Trains the model in two phases:

Phase 1: Train only the added FC layers
Phase 2: Fine-tune the entire network
Saves:
Best model → best_model_plant.pth
Class names → class_names_plant.txt
Training curves → training_history_plant.png

2️⃣ Streamlit App
The Streamlit interface allows you to:
Load the trained model
Upload an image of a plant leaf
Apply preprocessing

Display:
Predicted class
Confidence score
Top-3 predictions with probabilities

🚀 How to Run
Step 1 — Train the Model
Place your plant.rar dataset in the correct path inside the script, then run:
python train.py

After training, you will get:
best_model_plant.pth
class_names_plant.txt
training_history_plant.png

Step 2 — Run the Streamlit App
Update the paths in the Streamlit file to match your device, then run:
streamlit run app.py
An interactive webpage will open where you can upload a leaf image and get predictions.

🧠 Model Details
Base Model: ResNet50 (pretrained on ImageNet)
Added Layers: Fully Connected + BatchNorm + ReLU + Dropout
Optimization: Adam
Enhancements:
Data augmentation
Two-phase training
Validation accuracy tracking

📄 Output Files
File	Description
best_model_plant.pth	Best-performing trained model
class_names_plant.txt	List of plant disease classes
training_history_plant.png	Accuracy/Loss training curves

👥 Team Members
Abdulrahman Adel Ramadan Saeed
Ismail Naeem Ismail Al-Bahrawi
Abdullah Hisham Muhammad Khater
Ali Muhammad Abdul Salam Abdul Moneim
Ahmed Abdel Basset Mostafa Ibrahim
Mohamed Ahmed Morsi Ali
