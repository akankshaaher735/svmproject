# ProfileIQ — Laptop ownership prediction using Support Vector Machine.

A machine learning web application built with **Support Vector Machine (SVM)** and Flask to demonstrate binary prediction of laptop ownership from five profile features.

The saved scikit-learn SVC uses an RBF kernel. The interface accepts user inputs and displays a predicted Yes/No outcome with a decision score.

## Application Preview

![Live application interface](assets/application-preview.jpg)

## ✨ Features

- 🤖 SVM-based Machine Learning predictions
- 🎨 Modern Mint Turquoise UI (#98E8DE)
- 💎 Glassmorphism design with elegant shadows
- ⚡ Smooth animations and interactive effects
- 📊 Attractive prediction result visualization
- 📜 Prediction history tracking
- 📥 Download prediction history as CSV
- 📱 Responsive design for different devices
- 🌙 Dark/Light mode toggle
- 🔔 Interactive notifications and validation

## Model inputs and limitations

- Age, Gender, Region, Occupation, Income
- Output: Has a laptop / No laptop
- Algorithm: SVC with RBF kernel (C = 1.0)
- The model was saved without probability estimates; its decision score is not a confidence percentage.

The app maps categorical options to numeric codes. Some training category labels are missing, so the original mappings must be confirmed before using the predictions. The training dataset source, train/test split and held-out performance metrics are not documented in this README. These should be recorded before relying on model performance. Use this as an educational example and not for decisions about individuals.

## 🛠️ Technologies Used

- Python
- Flask
- Scikit-learn
- HTML
- CSS
- JavaScript
- Pickle
- Gunicorn

## 📂 Project Structure

```text
SVM-ML-Application/
│
├── app.py
├── svm.pkl
└── requirements.txt
```

## 🌐 Live Demo

🚀 **Live Application:** [Click Here to Try the Application](https://svmproject-4-fvol.onrender.com/)


## 🎯 Project Objective

The objective of this project is to integrate a trained Support Vector Machine model with a modern web application, making Machine Learning predictions simple, interactive and accessible through a professional user interface.

## 👩‍💻 Author

**Akanksha Aher**

Aspiring Data Scientist | Machine Learning | Python

---

⭐ If you find this project interesting, don't forget to give it a star!
