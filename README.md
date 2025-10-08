
# Credit Card Fraud Detection System with MLOps Integration

## Project Description
The **Credit Card Fraud Detection System** uses machine learning models to predict whether a given transaction is **fraudulent** or **non-fraudulent**. The system is designed to be scalable and deployable using **MLOps** principles. It includes multiple supervised machine learning models like **Logistic Regression**, **Random Forest**, and **XGBoost** to provide accurate fraud detection results. The project also integrates real-time monitoring and a user-friendly web interface using **Streamlit** for interactive use.

### Key Features:
- Real-time fraud detection with multiple models.
- Interactive dashboard to visualize fraud predictions.
- Easy deployment with **Docker**.
- **Prometheus** and **Grafana** for real-time monitoring and visualization of system performance.

---

## Project Requirements

### Hardware Requirements:
- **CPU**: Dual-core processor (Intel i5 or higher recommended).
- **RAM**: 8 GB minimum, 16 GB recommended for better performance.
- **Storage**: 50 GB of free disk space (100 GB or more recommended for datasets and models).
- **GPU**: Optional, but recommended for faster model training (especially for XGBoost).

### Software Requirements:
- **Operating System**: 
  - **Windows 10**, **Ubuntu 20.04+**, or **macOS Big Sur**.
- **Python Version**: Python **3.8** or higher (Python **3.10+** recommended).
- **Libraries**:
  - `streamlit`
  - `scikit-learn`
  - `XGBoost`
  - `pandas`
  - `numpy`
  - `flask`
  - `prometheus_client`
  - `grafana` (for monitoring)
  - `docker` (for containerization)
  
You can install the dependencies by using:
```bash
pip install -r requirements.txt
````

---

## Database Setup (In Short)

This project uses the dataset located at:

`D:\Machine Learning\creditCardFraudDetection-main\creditCardFraudDetection-main\data\raw\creditcard.csv`

### Steps for Dataset Setup:

1. **Prepare the Dataset**:

   * Ensure the dataset `creditcard.csv` is available at the specified path:
     `D:\Machine Learning\creditCardFraudDetection-main\creditCardFraudDetection-main\data\raw\creditcard.csv`.
   * The dataset contains features like **transaction amount**, **user ID**, **transaction time**, and **fraudulent labels**.

2. **Data Preprocessing**:

   * The dataset might need preprocessing (such as feature scaling, handling missing values, or encoding categorical variables) before feeding it into the machine learning models.
   * You can use `pandas` to load and process the data in `run_baseline.py` or `src/preprocessing.py`.

3. **Train the Models**:

   * Once the data is preprocessed, you can use it to train machine learning models (Logistic Regression, Random Forest, XGBoost) by running the `run_baseline.py` script.


---

## How to Run the Project Locally

### Step 1: Clone the Repository

Clone the repository to your local machine:

```bash
git clone <repository-url>
cd creditCardFraudDetection
```

### Step 2: Set Up the Virtual Environment

1. **Create a virtual environment** to isolate project dependencies:

   ```bash
   python -m venv venv
   ```

2. **Activate the virtual environment**:

   * **Windows**:

     ```bash
     venv\Scripts\activate
     ```
   * **Linux/macOS**:

     ```bash
     source venv/bin/activate
     ```

### Step 3: Install Dependencies

Install all required libraries by running:

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit Application

1. **Start the Flask app** (backend) for making predictions:

   ```bash
   python app.py
   ```

2. **Run the Streamlit application** to interact with the system:

   ```bash
   streamlit run app.py
   ```

   This will open the application at `http://localhost:8501`.

### Step 5: Access the Application

Open your browser and go to `http://localhost:8501` to interact with the web interface. You can:

* Input transaction data (amount, user ID, time, etc.).
* View fraud predictions from the models.
* Visualize the results on an interactive dashboard.

---

## Optional: Docker Containerization (For Deployment)

To run the project using Docker, follow these steps:

1. **Build the Docker image**:

   ```bash
   docker build -t fraud-detection-app .
   ```

2. **Run the Docker container**:

   ```bash
   docker run -d -p 8501:8501 fraud-detection-app
   ```

3. **Access the application** at `http://localhost:8501` via the Docker container.

---




