import tensorflow as tf
import os

print("Starting Cureocity Model Conversion to TFLite...")

h5_model_path = 'cureocity_workout_model.h5'
tflite_model_path = 'cureocity_model.tflite'

if not os.path.exists(h5_model_path):
    print(f"ERROR: Could not find '{h5_model_path}' in the current directory.")
    print("Please ensure your trained Python model (.h5) is placed here before running this script.")
    exit(1)

try:
    # 1. Load the trained Cureocity model
    print("Loading Keras model...")
    model = tf.keras.models.load_model(h5_model_path)

    # 2. Convert to TFLite
    print("Converting to TFLite...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    tflite_model = converter.convert()

    # 3. Save the exported "Brain"
    with open(tflite_model_path, 'wb') as f:
        f.write(tflite_model)
        
    print(f"SUCCESS: Model successfully converted and saved to '{tflite_model_path}'.")
    print("Next step: Move this file to 'cureocity-app/assets/models/'")

except Exception as e:
    print(f"An error occurred during conversion: {e}")
