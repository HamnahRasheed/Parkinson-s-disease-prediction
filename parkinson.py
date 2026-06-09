import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import tkinter as tk
from tkinter import messagebox, ttk

# Load Dataset
df = pd.read_csv("parkinson_disease.csv")

# Selected Features & Target
features = ['gender', 'DFA', 'RPDE', 'PPE', 'numPulses']
target = 'class'
df = df[features + [target]].dropna()

# Data Splitting
X = df[features]
y = df[target]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train XGBoost Model
model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42)
model.fit(X_train, y_train)

# GUI Prediction Function
def predict():
    try:
        gender = int(gender_var.get())
        dfa = float(dfa_entry.get())
        rpde = float(rpde_entry.get())
        ppe = float(ppe_entry.get())
        num_pulses = float(num_pulses_entry.get())

        if gender not in [0, 1]:
            raise ValueError("Gender must be 0 (Female) or 1 (Male)")

        input_df = pd.DataFrame([[gender, dfa, rpde, ppe, num_pulses]], columns=features)
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

        if prediction == 1:
            result = "\U0001F9E0 Parkinson's Disease likely."
        else:
            result = "\u2705 No Parkinson's Disease."

        result += f"\n\n\U0001F534 Parkinson's Probability: {probabilities[1]*100:.2f}%\n\U0001F7E2 No Disease Probability: {probabilities[0]*100:.2f}%"
        messagebox.showinfo("Prediction", result)

    except ValueError as e:
        messagebox.showerror("Invalid Input", str(e))

# GUI Window
root = tk.Tk()
root.title("Parkinson's Disease Predictor")
root.geometry("600x400")
root.configure(bg='#f0f4f7')

style = ttk.Style()
style.configure("TLabel", font=("Segoe UI", 10), background='#f0f4f7')
style.configure("TEntry", font=("Segoe UI", 10))
style.configure("TButton", font=("Segoe UI", 11), padding=6)

header = tk.Label(root, text="Parkinson's Disease Prediction", font=("Segoe UI", 16, "bold"), bg='#f0f4f7', fg='#333')
header.pack(pady=10)

description = tk.Label(root, text="Enter the following details to check the probability of Parkinson's Disease",
                       font=("Segoe UI", 10), bg='#f0f4f7')
description.pack()

form_frame = tk.Frame(root, bg='#f0f4f7')
form_frame.pack(pady=20)

# Gender
ttk.Label(form_frame, text="Gender (0: Female, 1: Male):").grid(row=0, column=0, sticky='w', padx=10, pady=5)
gender_var = tk.StringVar()
ttk.Entry(form_frame, textvariable=gender_var, width=30).grid(row=0, column=1)

# DFA
ttk.Label(form_frame, text="DFA (0.0 - 1.0): Signal Complexity").grid(row=1, column=0, sticky='w', padx=10, pady=5)
dfa_entry = ttk.Entry(form_frame, width=30)
dfa_entry.grid(row=1, column=1)

# RPDE
ttk.Label(form_frame, text="RPDE (0.0 - 1.0): Voice Irregularity").grid(row=2, column=0, sticky='w', padx=10, pady=5)
rpde_entry = ttk.Entry(form_frame, width=30)
rpde_entry.grid(row=2, column=1)

# PPE
ttk.Label(form_frame, text="PPE (0.0 - 1.0): Pitch Irregularity").grid(row=3, column=0, sticky='w', padx=10, pady=5)
ppe_entry = ttk.Entry(form_frame, width=30)
ppe_entry.grid(row=3, column=1)

# numPulses
ttk.Label(form_frame, text="numPulses: Number of Vocal Fold Pulses").grid(row=4, column=0, sticky='w', padx=10, pady=5)
num_pulses_entry = ttk.Entry(form_frame, width=30)
num_pulses_entry.grid(row=4, column=1)

# Predict Button
tk.Button(root, text="Predict Parkinson's", command=predict, font=("Segoe UI", 12), bg="#4CAF50", fg="white",
          padx=10, pady=5).pack(pady=20)

root.mainloop()
