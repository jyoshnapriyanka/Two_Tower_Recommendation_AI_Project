# RecoMind AI – Two-Tower Recommendation System

## 📌 Project Overview

RecoMind AI is a Deep Learning-based recommendation system that provides personalized product recommendations to users based on their preferences and previous interactions.

This project uses a **Two-Tower Neural Network Architecture** to learn user and product representations and recommend relevant products.

The application is developed using Python and Streamlit, with SQLite for user authentication and data storage.

## 🎯 Objectives

- Provide personalized product recommendations.
- Understand user preferences through interaction data.
- Implement a Two-Tower Deep Learning architecture.
- Build an interactive web application using Streamlit.
- Store user login information using SQLite.

## 🚀 Features

- User Registration and Login
- Personalized Product Recommendations
- Two-Tower Deep Learning Model
- User and Product Embeddings
- Product Recommendation Results
- Interactive Streamlit Dashboard
- SQLite Database Integration

## 🧠 Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| TensorFlow / Keras | Deep Learning |
| Pandas | Data Processing |
| NumPy | Numerical Operations |
| Streamlit | Web Application |
| SQLite | Database |
| Plotly | Data Visualization |
| Scikit-learn | Model Evaluation |

## 🏗️ Model Architecture

The project uses a Two-Tower Neural Network:

**1. User Tower**
- Takes user information as input.
- Learns user preferences.
- Generates user embeddings.

**2. Product Tower**
- Takes product information as input.
- Learns product characteristics.
- Generates product embeddings.

**3. Recommendation Layer**
- Compares user and product embeddings.
- Calculates similarity scores.
- Recommends products based on similarity.

## 📂 Project Structure

```text
TwoTowerRecommendationAI/
│
├── app.py
├── generate_data.py
├── train_model.py
├── auth_db.py
├── requirements.txt
│
├── data/
│   └── users.db
│
├── models/
│   └── recommendation_model files
│
└── .venv/
```

*Note: Adjust filenames and folders above to match your final project structure.*

## 📊 Dataset Information

The project uses a sample dataset containing:

- Total Products: 20
- Total Users: 100
- Total Interactions: 1,500

The dataset contains user-product interaction information used to train the recommendation model.

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to Project Folder

```bash
cd TwoTowerRecommendationAI
```

### Step 3: Create Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate Virtual Environment

Windows:

```bash
.venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Initialize Database

```bash
python auth_db.py
```

Step 7: Run the Application

streamlit run app.py

📈 Model Training

The recommendation model is trained using user-product interaction data.

The training process uses multiple epochs to learn meaningful user and product embeddings.

### Example Training Progress

| Epoch | Training Loss |
|:-----:|--------------:|
| 5     | 0.6426        |
| 10    | 0.5730        |
| 15    | 0.5630        |
| 20    | 0.5201        |
| 25    | 0.5294        |
| 30    | 0.4853        |

💡 Applications

E-commerce Product Recommendations

Personalized Shopping Platforms

Online Retail Applications

User Preference Analysis

Product Discovery Systems

🔮 Future Enhancements

Integration with real-world datasets.

Advanced recommendation algorithms.

Real-time recommendation updates.

Improved user preference tracking.

Cloud deployment.

Recommendation performance optimization.

👩‍💻 Author

Jyoshna Priyanka

📜 License

This project is developed for educational and learning purposes.