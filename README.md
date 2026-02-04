# Cyberbullying Detection System

A machine learning-powered web application that detects and classifies different types of cyberbullying in text using BERT (Bidirectional Encoder Representations from Transformers).

## 🎯 Features

- **Real-time Detection**: Analyze text instantly for cyberbullying content
- **Multi-class Classification**: Detects 6 different categories:
  - Age-based cyberbullying
  - Ethnicity-based cyberbullying
  - Gender-based cyberbullying
  - Religion-based cyberbullying
  - Other cyberbullying
  - Not cyberbullying
- **Confidence Scores**: Get prediction confidence for each classification
- **Modern Web Interface**: Clean, responsive UI built with HTML/CSS/JavaScript
- **REST API**: Easy-to-use API for integration with other applications

## 🛠️ Technology Stack

- **Backend**: Flask (Python)
- **Machine Learning**: 
  - PyTorch
  - Transformers (BERT)
  - scikit-learn
- **Frontend**: HTML, CSS, JavaScript
- **Model**: BERT-based sequence classification

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- 4GB+ RAM recommended (for BERT model)

## 🚀 Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd ml-project
   ```

2. **Create a virtual environment**
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**
   - Windows:
     ```bash
     .\venv\Scripts\activate
     ```
   - Linux/Mac:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

5. **Download the pre-trained model**
   
   > ⚠️ **Note**: The model files are too large for GitHub. You need to download them separately.
   
   Download the following files and place them in the project root directory:
   - `model.pth` - The trained BERT model weights
   - `label_encoder.pkl` - Label encoder for class mapping

   [Add your model download link here, e.g., Google Drive, Hugging Face, etc.]

## 🎮 Usage

### Running the Application

1. **Start the Flask server**
   ```bash
   python app.py
   ```

2. **Open your browser**
   
   Navigate to: `http://127.0.0.1:5000`

3. **Use the application**
   - Enter text in the textarea
   - Click "Check"
   - View the cyberbullying classification result

### Using the API

**Endpoint**: `POST /predict`

**Request**:
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "Your text here"}'
```

**Response**:
```json
{
  "prediction": "not_cyberbullying",
  "confidence": 0.95,
  "text": "Your text here"
}
```

**Health Check**: `GET /health`
```bash
curl http://127.0.0.1:5000/health
```

## 📁 Project Structure

```
ml-project/
│
├── app.py                      # Flask application
├── index.html                  # Frontend interface
├── style.css                   # Styling
├── requirements.txt            # Python dependencies
├── train_model.py              # Model training script (optional)
│
├── model.pth                   # Trained model (not in repo)
├── label_encoder.pkl           # Label encoder (not in repo)
│
├── venv/                       # Virtual environment (not in repo)
└── README.md                   # This file
```

## 🧪 Training Your Own Model

If you want to train your own model:

1. **Prepare your dataset**
   - Use the Kaggle dataset: [Cyberbullying Classification](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)

2. **Update the training script**
   ```python
   # Edit train_model.py with your dataset path
   ```

3. **Run training**
   ```bash
   python train_model.py
   ```

4. **Models will be saved as**:
   - `model.pth`
   - `label_encoder.pkl`

## 📊 Model Performance

The model is trained on a cyberbullying tweets dataset with the following characteristics:
- **Total Samples**: ~47,692 tweets
- **Classes**: 6 balanced classes
- **Model**: BERT-base-uncased fine-tuned for sequence classification
- **Test Accuracy**: [Add your accuracy here]

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Dataset: [Cyberbullying Classification - Kaggle](https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification)
- BERT Model: [Hugging Face Transformers](https://huggingface.co/bert-base-uncased)

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Note**: This project is for educational purposes. The model's predictions should not be the sole basis for any serious decisions regarding cyberbullying incidents.
