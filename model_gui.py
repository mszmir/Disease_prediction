# predict_gui.py

import tkinter as tk
from tkinter import messagebox
import pandas as pd
import joblib

# Load model and label encoder
model = joblib.load('disease_model.pkl')
label_encoder = joblib.load('label_encoder.pkl')

# Load symptom names (column headers except target)
# It's important to use the same CSV structure as training
import csv
with open('disease_symptom_data.csv', 'r') as f:
    reader = csv.reader(f)
    headers = next(reader)
symptoms = headers[:-1]  # all except the last column (target)

# GUI setup
root = tk.Tk()
root.title("Disease Prediction System")
root.geometry("500x600")
root.configure(bg="#f2f2f2")

title_label = tk.Label(root, text="Enter 1 or 0 for each symptom", font=("Arial", 16, "bold"), bg="#f2f2f2")
title_label.pack(pady=10)

# Create entry fields for each symptom
entries = {}
frame = tk.Frame(root, bg="#f2f2f2")
frame.pack(pady=10)

for symptom in symptoms:
    row = tk.Frame(frame, bg="#f2f2f2")
    row.pack(fill="x", pady=2)

    label = tk.Label(row, text=symptom, width=25, anchor="w", bg="#f2f2f2")
    label.pack(side="left")

    entry = tk.Entry(row, width=10)
    entry.pack(side="right")
    entries[symptom] = entry

def predict():
    try:
        # Collect user inputs
        input_data = []
        for symptom in symptoms:
            val = entries[symptom].get().strip()
            if val not in ["0", "1"]:
                messagebox.showerror("Input Error", f"Invalid input for '{symptom}'. Enter 0 or 1.")
                return
            input_data.append(int(val))

        # Convert to DataFrame
        df = pd.DataFrame([input_data], columns=symptoms)

        # Make prediction
        probabilities = model.predict_proba(df)[0]
        predicted_class_index = probabilities.argmax()
        predicted_disease = label_encoder.inverse_transform([predicted_class_index])[0]
        confidence = probabilities[predicted_class_index] * 100

        messagebox.showinfo("Prediction Result",
                            f"Predicted Disease: {predicted_disease}\nConfidence: {confidence:.2f}%")

    except Exception as e:
        messagebox.showerror("Error", f"An error occurred:\n{e}")

predict_btn = tk.Button(root, text="Predict Disease", command=predict,
                        bg="#4CAF50", fg="white", font=("Arial", 14), padx=10, pady=5)
predict_btn.pack(pady=20)

root.mainloop()
