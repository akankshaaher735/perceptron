# Perceptra AI — Student placement prediction using a Perceptron model.

**Perceptra AI** is a Machine Learning-based web application that predicts a student's placement outcome using a trained **Perceptron Model**. It analyzes the provided student profile and generates an instant placement prediction through a simple and interactive interface.

🔗 **Live Application:** https://perceptron-3.onrender.com/

## Application Preview

![Live application interface](assets/application-preview.jpg)

## 🚀 Features

- **Placement Prediction:** Predicts placement outcomes using a trained Perceptron model.
- **Instant Results:** Generates predictions based on user input.
- **Simple Interface:** Clean, user-friendly, and responsive design.
- **Student Profile Analysis:** Uses the provided student details as model input.
- **Reset Option:** Easily clear inputs and make another prediction.
- **Machine Learning Integration:** Uses a trained Perceptron algorithm for prediction.

## 🧠 Machine Learning Model

This project uses the **Perceptron Algorithm**, a supervised Machine Learning algorithm used for binary classification.

The model is trained to learn patterns from student data and classify the placement outcome based on the input features.

## Inputs and evaluation

The trained scikit-learn Perceptron uses eight inputs: education level, CGPA, internships, projects, programming languages, certifications, experience years and skills score. It predicts a binary Placed / Not Placed label. The classifier does not provide probability estimates.

The education-level encoding must be verified against the training data. The training dataset source, train/test split and held-out performance metrics are not documented in this README. These should be recorded before relying on model performance. This educational model should not be used to screen candidates or make hiring decisions.

## 🛠️ Technologies Used

- **Python** – Core programming language
- **Scikit-learn** – Machine Learning model
- **Pandas** – Data manipulation
- **NumPy** – Numerical computations
- **Flask** – Web application framework

## ⚙️ How It Works

1. Enter the required student profile details.
2. Click on the **Predict Placement** button.
3. The trained Perceptron model processes the input.
4. The application displays the predicted placement outcome.
5. Use the Reset button to try another prediction.

## 🌐 Live Demo

Try the application here:

https://perceptron-3.onrender.com/

## 🎯 Project Objective

The main objective of this project is to understand and implement a basic Machine Learning classification algorithm in a real-world application. It demonstrates how a trained Perceptron model can be integrated into a web application to generate predictions.

## ⚠️ Disclaimer

The prediction is based on the trained Machine Learning model and the information provided by the user. It is intended for educational and informational purposes only and does not guarantee actual placement outcomes.

---

**Developed with 💚 using Machine Learning and Python.**
