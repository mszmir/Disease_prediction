Disease Prediction System using Machine Learning

This project is a Machine Learning–based Disease Prediction System that takes user symptom inputs and predicts the most likely disease along with a confidence percentage.
It’s designed to assist in preliminary diagnosis by analyzing binary symptom data through a trained model and providing instant feedback via a simple GUI.

🌟 Features

🩺 Symptom-based Prediction — Input 1 (present) or 0 (absent) for each symptom.

🤖 Machine Learning Model — Trained using Random Forest Classifier for high accuracy.

💾 Model Persistence — Trained model and label encoder are saved as .pkl files for quick reuse.

🖥️ Interactive GUI — Built with Tkinter to make predictions without needing a terminal.

📊 Confidence Scores — Displays prediction probability in percentage.

🧱 Project Structure
Disease-Prediction-ML/
│
├── dataset/
│   └── disease_symptom_data.csv
│
├── model/
│   ├── train_model.py
│   ├── disease_model.pkl
│   └── label_encoder.pkl
│
├── gui/
│   └── predict_gui.py
│
├── docs/
│   └── Disease_Prediction_Project_Documentation.docx
│
└── README.md

⚡ Quick Start
1. Clone the repository
git clone https://github.com/yourusername/disease-prediction-ml.git
cd disease-prediction-ml

2. Install dependencies
pip install -r requirements.txt

3. Train the model (if not already trained)
python model/train_model.py

4. Run the GUI for prediction
python gui/predict_gui.py

📚 Dataset

The dataset (disease_symptom_data.csv) contains:

Features: Binary symptom indicators (1 = present, 0 = absent)

Target: Disease label

This structure makes it ideal for supervised classification using tree-based models.

🚀 Future Improvements

🌐 Deploy as a web application using Streamlit or Flask

🧠 Add deep learning models for complex symptom patterns

🗣 Integrate voice input or chatbot interface

📈 Show top-3 probable diseases with confidence scores

🤝 Contributing

Contributions are welcome! Feel free to open issues, submit PRs, or suggest new features. Please make sure to follow standard Python style and include proper documentation.
