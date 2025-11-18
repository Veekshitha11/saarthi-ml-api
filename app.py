import joblib
import spacy
from flask import Flask, request, jsonify
import os
import voice_auth # Import our new voice auth logic

# 1. Initialize Flask App
app = Flask(__name__)

# --- 2. Load Models at Startup ---
print("Loading models... This may take a moment.")
try:
    # Load Intent Model (scikit-learn)
    intent_model_path = os.path.join("models", "intent_model.pkl")
    intent_model = joblib.load(intent_model_path)
    print(f"Successfully loaded intent model from {intent_model_path}")

    # Load NER Model (spaCy)
    ner_model_path = os.path.join("models", "ner_model", "model-best")
    ner_model = spacy.load(ner_model_path)
    print(f"Successfully loaded NER model from {ner_model_path}")

except FileNotFoundError as e:
    print(f"--- FATAL ERROR: Model file not found. {e} ---")
    print("Please make sure 'models/intent_model.pkl' and 'models/ner_model/model-best' exist.")
    exit()
except Exception as e:
    print(f"An error occurred loading models: {e}")
    exit()

print("All models loaded successfully. API is ready.")

# --- 3. NLP Endpoints ---

@app.route("/")
def home():
    """A simple route to show the API is online."""
    return "Saarthi AI/ML API is online and ready to serve."

@app.route("/predict", methods=['POST'])
def predict_full():
    """
    Main NLP endpoint. Receives a user query and returns both
    intent and extracted entities.
    """
    if not request.json or 'query' not in request.json:
        return jsonify({"error": "Missing 'query' in JSON payload"}), 400

    query_text = request.json['query']
    if not query_text:
        return jsonify({"error": "Missing 'query' value"}), 400

    try:
        # 1. Predict Intent
        intent_prediction = intent_model.predict([query_text])
        intent = intent_prediction[0]

        # 2. Extract Entities
        doc = ner_model(query_text)
        entities = []
        for ent in doc.ents:
            entities.append({
                "text": ent.text,
                "label": ent.label_
            })

        # 3. Format the response
        response = {
            "query": query_text,
            "intent": intent,
            "entities": entities
        }
        return jsonify(response), 200

    except Exception as e:
        print(f"Error during prediction: {e}")
        return jsonify({"error": "An internal error occurred during prediction."}), 500

# --- 4. Voice Biometrics Endpoints ---

@app.route("/enroll_voice", methods=['POST'])
def enroll_voice_endpoint():
    """
    Enrolls a user's voice.
    Expects 'user_id' in form-data and multiple 'audio_sample' files.
    """
    if 'user_id' not in request.form:
        return jsonify({"error": "Missing 'user_id' in form data"}), 400
    
    user_id = request.form['user_id']
    audio_files = request.files.getlist('audio_sample')
    
    if not audio_files:
        return jsonify({"error": "Missing 'audio_sample' files"}), 400

    temp_file_paths = []
    temp_dir = "temp_audio"
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)

    try:
        # Save temporary audio files to disk to be processed
        for audio_file in audio_files:
            temp_path = os.path.join(temp_dir, f"{user_id}_{audio_file.filename}")
            audio_file.save(temp_path)
            temp_file_paths.append(temp_path)

        # Call the enrollment logic from our utility file
        success, message = voice_auth.enroll_user(user_id, temp_file_paths)

        if success:
            return jsonify({"status": "success", "message": message}), 200
        else:
            return jsonify({"status": "error", "message": message}), 400

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
    finally:
        # Clean up temporary files
        for file_path in temp_file_paths:
            if os.path.exists(file_path):
                os.remove(file_path)

@app.route("/verify_voice", methods=['POST'])
def verify_voice_endpoint():
    """
    Verifies a user's voice for a sensitive action.
    Expects 'user_id' in form-data and a single 'audio_verification' file.
    """
    if 'user_id' not in request.form:
        return jsonify({"error": "Missing 'user_id' in form data"}), 400
    
    user_id = request.form['user_id']
    audio_file = request.files.get('audio_verification')
    
    if not audio_file:
        return jsonify({"error": "Missing 'audio_verification' file"}), 400

    temp_dir = "temp_audio"
    if not os.path.exists(temp_dir):
        os.makedirs(temp_dir)
        
    temp_path = os.path.join(temp_dir, f"{user_id}_verify.wav")

    try:
        audio_file.save(temp_path)

        # Call the verification logic
        verified, message = voice_auth.verify_user(user_id, temp_path)
        
        return jsonify({
            "status": "success",
            "user_id": user_id,
            "authenticated": verified,
            "message": message
        }), 200

    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
    finally:
        # Clean up temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)


# --- 5. Run the App ---
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)