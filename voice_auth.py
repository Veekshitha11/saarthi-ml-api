import librosa
import numpy as np
from scipy.spatial.distance import cosine
import os
import joblib

# Directory to store the saved voiceprints
VOICEPRINT_DIR = "voiceprints"
# We'll use 20 MFCC coefficients
N_MFCCS = 20
# Similarity threshold for verification (you'll need to tune this)
VERIFICATION_THRESHOLD = 0.85 # 85% similarity

def extract_features(audio_file_path):
    """
    Extracts MFCC features from an audio file.
    Returns a single, averaged feature vector.
    """
    try:
        # Load the audio file
        # sr=22050 is a standard sample rate for this
        y, sr = librosa.load(audio_file_path, sr=22050)
        
        # Extract MFCCs
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCCS)
        
        # To get a single feature vector for the entire clip,
        # we calculate the mean of the MFCCs over time.
        features = np.mean(mfccs.T, axis=0)
        return features
        
    except Exception as e:
        print(f"Error extracting features from {audio_file_path}: {e}")
        return None

def enroll_user(user_id, audio_file_paths):
    """
    Enrolls a new user by creating and saving their average voiceprint.
    - user_id: A unique ID for the user (e.g., 'veeksha')
    - audio_file_paths: A list of file paths to their audio samples (e.g., ['sample1.wav', 'sample2.wav'])
    """
    if not os.path.exists(VOICEPRINT_DIR):
        os.makedirs(VOICEPRINT_DIR)

    all_features = []
    print(f"Enrolling user {user_id}...")
    for file_path in audio_file_paths:
        features = extract_features(file_path)
        if features is not None:
            all_features.append(features)
    
    if not all_features:
        return False, "Failed to extract any features from the provided audio files."

    # Create the final voiceprint by averaging the features from all samples
    voiceprint = np.mean(all_features, axis=0)
    
    # Save the voiceprint
    out_path = os.path.join(VOICEPRINT_DIR, f"{user_id}.vpr")
    try:
        joblib.dump(voiceprint, out_path)
        print(f"Successfully enrolled user {user_id}. Voiceprint saved to {out_path}.")
        return True, f"User {user_id} enrolled successfully."
    except Exception as e:
        return False, f"Failed to save voiceprint: {e}"

def verify_user(user_id, verification_audio_path):
    """
    Verifies a user against their enrolled voiceprint.
    - user_id: The user's unique ID
    - verification_audio_path: File path to the new audio sample for verification
    """
    voiceprint_path = os.path.join(VOICEPRINT_DIR, f"{user_id}.vpr")
    
    # 1. Check if the user is enrolled
    if not os.path.exists(voiceprint_path):
        return False, "User is not enrolled."

    try:
        # 2. Load the user's enrolled voiceprint
        enrolled_voiceprint = joblib.load(voiceprint_path)
        
        # 3. Get features for the new verification audio
        verification_features = extract_features(verification_audio_path)
        if verification_features is None:
            return False, "Failed to extract features from verification audio."

        # 4. Compare them using cosine similarity
        # The 'cosine' function calculates distance (0.0 = identical, 1.0 = opposite)
        # So, similarity = 1 - distance
        distance = cosine(enrolled_voiceprint, verification_features)
        similarity = 1 - distance
        
        print(f"Verification attempt for {user_id}. Similarity: {similarity:.2f}")

        # 5. Check against the threshold
        if similarity > VERIFICATION_THRESHOLD:
            return True, f"User {user_id} verified. (Similarity: {similarity:.2f})"
        else:
            return False, f"Verification failed. (Similarity: {similarity:.2f})"
            
    except Exception as e:
        return False, f"An error occurred during verification: {e}"