from flask import Flask, request, jsonify, send_from_directory
import pickle
import torch
import torch.nn as nn
from transformers import BertTokenizer, BertForSequenceClassification

# Initialize Flask app
app = Flask(__name__, static_folder='.')

# Check for GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("Loading label encoder...")
with open('label_encoder.pkl', 'rb') as f:
    label_encoder = pickle.load(f)
print("✓ Label encoder loaded")
print(f"  Classes: {label_encoder.classes_}")

print("Loading model... (this may take a minute, BERT is large)")

# Define the model class (must match training script)
class CyberbullyingClassifier(nn.Module):
    def __init__(self, num_classes):
        super(CyberbullyingClassifier, self).__init__()
        self.bert = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return outputs.logits

num_classes = len(label_encoder.classes_)

# Try loading from model.pth first (state dict)
try:
    print("  Attempting to load from model.pth...")
    model = CyberbullyingClassifier(num_classes).to(device)
    state_dict = torch.load('model.pth', map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    print("✓ Model loaded successfully from model.pth")
except FileNotFoundError:
    print("  model.pth not found, trying cyberbullying_model.pkl...")
    try:
        # Try loading the full pickled model
        with open('cyberbullying_model.pkl', 'rb') as f:
            model = torch.load(f, map_location=device)
        model.to(device)
        model.eval()
        print("✓ Model loaded successfully from cyberbullying_model.pkl")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        import traceback
        traceback.print_exc()
        raise
except Exception as e:
    print(f"❌ Failed to load model from model.pth: {e}")
    import traceback
    traceback.print_exc()
    raise

print("Loading BERT tokenizer...")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
print("✓ Tokenizer loaded")

def predict_text(text, model, tokenizer, label_encoder, device):
    """Predict cyberbullying type for input text"""
    model.eval()
    with torch.no_grad():
        encoding = tokenizer(text, padding="max_length", truncation=True, max_length=128, return_tensors="pt")
        input_ids = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        output = model(input_ids, attention_mask)
        probabilities = torch.softmax(output, dim=1)
        prediction = torch.argmax(output, dim=1).cpu().item()
        confidence = probabilities[0][prediction].cpu().item()

        predicted_label = label_encoder.inverse_transform([prediction])[0]
        return predicted_label, confidence

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        text = data.get('text', '')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400
        
        # Make prediction
        predicted_label, confidence = predict_text(text, model, tokenizer, label_encoder, device)
        
        response = {
            'prediction': predicted_label,
            'confidence': float(confidence),
            'text': text
        }
        
        return jsonify(response)
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'label_encoder_loaded': label_encoder is not None,
        'device': str(device),
        'classes': label_encoder.classes_.tolist()
    })

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/<path:path>')
def serve_static(path):
    return send_from_directory('.', path)

if __name__ == '__main__':
    print("\n" + "="*50)
    print("🚀 Cyberbullying Detection Server Ready!")
    print("="*50)
    print("📍 URL: http://127.0.0.1:5000")
    print("📊 Available classes:", ', '.join(label_encoder.classes_))
    print("="*50 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5000)