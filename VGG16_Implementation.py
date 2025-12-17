import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, applications, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

class PancreaticCancerClassifier:
    def __init__(self, img_size=(224, 224), batch_size=32):
        """
        Initialize the pancreatic cancer classifier with decision tree-like architecture
        
        Architecture:
        1. First binary classification: cancerous vs noncancerous
        2. If cancerous → Second binary classification: exocrinic vs neuroendocrinic
        3. If noncancerous → automatically healthy
        """
        self.img_size = img_size
        self.batch_size = batch_size
        self.num_channels = 3  # RGB images
        
        # Paths
        self.train_dir = 'converted_training_data'
        self.test_dir = 'test_data'
        
        # Categories
        self.cancerous_categories = ['exocrinic', 'neuroendocrinic']
        self.non_cancerous_categories = ['healthy']
        
        # Models
        self.cancer_detector = None  # Binary: cancerous vs noncancerous
        self.cancer_type_classifier = None  # Binary: exocrinic vs neuroendocrinic
        
        # History
        self.history1 = None
        self.history2 = None
        
    def create_data_generators(self):
        """Create data generators for training and validation"""
        
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2  # Using 20% for validation
        )
        
        # No augmentation for validation
        val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
        
        return train_datagen, val_datagen
    
    def load_training_data(self):
        """Load and organize training data for both classifiers"""
        
        print("Loading training data...")
        
        # Create data generators
        train_datagen, val_datagen = self.create_data_generators()
        
        # --- First Classifier: Cancerous vs Noncancerous ---
        print("\nSetting up first classifier: Cancerous vs Noncancerous")
        
        # Create a temporary directory structure for first classifier
        # We need to group exocrinic and neuroendocrinic as 'cancerous'
        # and healthy as 'noncancerous'
        
        # For simplicity, we'll use flow_from_directory with class_mode='binary'
        # and specify the directory structure
        
        # Training generator for first classifier
        train_generator1 = train_datagen.flow_from_directory(
            self.train_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',  # Binary classification
            subset='training',
            shuffle=True
        )
        
        # Validation generator for first classifier
        val_generator1 = val_datagen.flow_from_directory(
            self.train_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            subset='validation',
            shuffle=False
        )
        
        # --- Second Classifier: Exocrinic vs Neuroendocrinic ---
        print("\nSetting up second classifier: Exocrinic vs Neuroendocrinic")
        
        # Create a temporary directory for cancerous images only
        cancerous_dir = os.path.join(self.train_dir, 'cancerous')
        
        # Training generator for second classifier
        train_generator2 = train_datagen.flow_from_directory(
            cancerous_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            subset='training',
            shuffle=True
        )
        
        # Validation generator for second classifier
        val_generator2 = val_datagen.flow_from_directory(
            cancerous_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            subset='validation',
            shuffle=False
        )
        
        print(f"\nFirst classifier classes: {train_generator1.class_indices}")
        print(f"Second classifier classes: {train_generator2.class_indices}")
        
        return (train_generator1, val_generator1), (train_generator2, val_generator2)
    
    def build_cancer_detector(self):
        """Build first binary classifier: Cancerous vs Noncancerous"""
        print("\nBuilding Cancer Detector Model...")
        
        # Load pre-trained VGG16
        base_model = applications.VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(self.img_size[0], self.img_size[1], self.num_channels)
        )
        
        # Freeze the base model
        base_model.trainable = False
        
        # Create the model
        inputs = tf.keras.Input(shape=(self.img_size[0], self.img_size[1], self.num_channels))
        
        # Preprocess input for VGG16
        x = applications.vgg16.preprocess_input(inputs)
        
        # Base model
        x = base_model(x, training=False)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Dense layers
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        # Output layer (binary classification)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        
        model = models.Model(inputs, outputs)
        
        # Compile the model
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.0001),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        print("Cancer Detector Model Summary:")
        model.summary()
        
        return model
    
    def build_cancer_type_classifier(self):
        """Build second binary classifier: Exocrinic vs Neuroendocrinic"""
        print("\nBuilding Cancer Type Classifier Model...")
        
        # Load pre-trained VGG16
        base_model = applications.VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(self.img_size[0], self.img_size[1], self.num_channels)
        )
        
        # Freeze the base model
        base_model.trainable = False
        
        # Create the model
        inputs = tf.keras.Input(shape=(self.img_size[0], self.img_size[1], self.num_channels))
        
        # Preprocess input for VGG16
        x = applications.vgg16.preprocess_input(inputs)
        
        # Base model
        x = base_model(x, training=False)
        
        # Global average pooling
        x = layers.GlobalAveragePooling2D()(x)
        
        # Dense layers
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        
        # Output layer (binary classification)
        outputs = layers.Dense(1, activation='sigmoid')(x)
        
        model = models.Model(inputs, outputs)
        
        # Compile the model
        model.compile(
            optimizer=optimizers.Adam(learning_rate=0.0001),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        
        print("Cancer Type Classifier Model Summary:")
        model.summary()
        
        return model
    
    def train_models(self, epochs=20):
        """Train both models"""
        
        # Load data
        (train_gen1, val_gen1), (train_gen2, val_gen2) = self.load_training_data()
        
        # Build models
        self.cancer_detector = self.build_cancer_detector()
        self.cancer_type_classifier = self.build_cancer_type_classifier()
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
        
        model_checkpoint1 = ModelCheckpoint(
            'best_cancer_detector.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        
        model_checkpoint2 = ModelCheckpoint(
            'best_cancer_type_classifier.h5',
            monitor='val_accuracy',
            save_best_only=True,
            mode='max',
            verbose=1
        )
        
        # Train first model
        print("\n" + "="*50)
        print("TRAINING FIRST CLASSIFIER: Cancerous vs Noncancerous")
        print("="*50)
        
        self.history1 = self.cancer_detector.fit(
            train_gen1,
            steps_per_epoch=train_gen1.samples // self.batch_size,
            validation_data=val_gen1,
            validation_steps=val_gen1.samples // self.batch_size,
            epochs=epochs,
            callbacks=[early_stopping, reduce_lr, model_checkpoint1],
            verbose=1
        )
        
        # Train second model
        print("\n" + "="*50)
        print("TRAINING SECOND CLASSIFIER: Exocrinic vs Neuroendocrinic")
        print("="*50)
        
        self.history2 = self.cancer_type_classifier.fit(
            train_gen2,
            steps_per_epoch=train_gen2.samples // self.batch_size,
            validation_data=val_gen2,
            validation_steps=val_gen2.samples // self.batch_size,
            epochs=epochs,
            callbacks=[early_stopping, reduce_lr, model_checkpoint2],
            verbose=1
        )
        
        return self.history1, self.history2
    
    def predict_single_image(self, image_path):
        """Predict a single image"""
        # Load and preprocess image
        img = Image.open(image_path).convert('RGB')
        img = img.resize(self.img_size)
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        # First prediction: Cancerous vs Noncancerous
        cancer_prob = self.cancer_detector.predict(img_array, verbose=0)[0][0]
        
        if cancer_prob > 0.5:  # Cancerous
            # Second prediction: Exocrinic vs Neuroendocrinic
            type_prob = self.cancer_type_classifier.predict(img_array, verbose=0)[0][0]
            
            if type_prob > 0.5:
                final_class = "exocrinic"
                confidence = cancer_prob * type_prob
            else:
                final_class = "neuroendocrinic"
                confidence = cancer_prob * (1 - type_prob)
                
        else:  # Noncancerous
            final_class = "healthy"
            confidence = 1 - cancer_prob
        
        return {
            'class': final_class,
            'confidence': float(confidence),
            'cancer_probability': float(cancer_prob),
            'type_probability': float(type_prob) if cancer_prob > 0.5 else None
        }
    
    def predict_ct_scan_series(self, folder_path):
        """Predict a series of CT scan images (multiple slices)"""
        print(f"\nAnalyzing CT scan series from: {folder_path}")
        
        # Get all jpg files
        image_files = [f for f in os.listdir(folder_path) if f.lower().endswith('.jpg')]
        
        if not image_files:
            print("No JPG files found in the folder.")
            return None
        
        print(f"Found {len(image_files)} CT scan slices.")
        
        predictions = []
        confidences = []
        
        # Predict each slice
        for i, img_file in enumerate(image_files[:50]):  # Limit to first 50 for efficiency
            img_path = os.path.join(folder_path, img_file)
            
            if i % 10 == 0:  # Print progress
                print(f"  Processing slice {i+1}/{min(len(image_files), 50)}...")
            
            try:
                pred = self.predict_single_image(img_path)
                predictions.append(pred['class'])
                confidences.append(pred['confidence'])
            except Exception as e:
                print(f"  Error processing {img_file}: {e}")
                continue
        
        if not predictions:
            print("No valid predictions could be made.")
            return None
        
        # Aggregate predictions
        unique_classes, counts = np.unique(predictions, return_counts=True)
        total = len(predictions)
        
        print("\n" + "="*50)
        print("CT SCAN ANALYSIS RESULTS:")
        print("="*50)
        
        for cls, count in zip(unique_classes, counts):
            percentage = (count / total) * 100
            print(f"{cls.upper()}: {count}/{total} slices ({percentage:.1f}%)")
        
        # Final diagnosis based on majority vote and confidence
        final_diagnosis = max(set(predictions), key=predictions.count)
        avg_confidence = np.mean(confidences)
        
        print("\n" + "-"*30)
        print(f"FINAL DIAGNOSIS: {final_diagnosis.upper()}")
        print(f"Overall Confidence: {avg_confidence:.2%}")
        print("-"*30)
        
        return {
            'final_diagnosis': final_diagnosis,
            'predictions': predictions,
            'confidences': confidences,
            'slice_analysis': dict(zip(unique_classes, counts))
        }
    
    def plot_training_history(self):
        """Plot training history for both models"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # First model history
        axes[0, 0].plot(self.history1.history['accuracy'], label='Training Accuracy')
        axes[0, 0].plot(self.history1.history['val_accuracy'], label='Validation Accuracy')
        axes[0, 0].set_title('Cancer Detector - Accuracy')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].legend()
        axes[0, 0].grid(True)
        
        axes[0, 1].plot(self.history1.history['loss'], label='Training Loss')
        axes[0, 1].plot(self.history1.history['val_loss'], label='Validation Loss')
        axes[0, 1].set_title('Cancer Detector - Loss')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # Second model history
        axes[1, 0].plot(self.history2.history['accuracy'], label='Training Accuracy')
        axes[1, 0].plot(self.history2.history['val_accuracy'], label='Validation Accuracy')
        axes[1, 0].set_title('Cancer Type Classifier - Accuracy')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        axes[1, 1].plot(self.history2.history['loss'], label='Training Loss')
        axes[1, 1].plot(self.history2.history['val_loss'], label='Validation Loss')
        axes[1, 1].set_title('Cancer Type Classifier - Loss')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Loss')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
        plt.show()
    
    def save_models(self):
        """Save both models"""
        self.cancer_detector.save('cancer_detector_model.h5')
        self.cancer_type_classifier.save('cancer_type_classifier_model.h5')
        print("Models saved successfully!")
    
    def load_models(self):
        """Load pre-trained models"""
        self.cancer_detector = models.load_model('cancer_detector_model.h5')
        self.cancer_type_classifier = models.load_model('cancer_type_classifier_model.h5')
        print("Models loaded successfully!")

# Main execution
def main():
    # Initialize classifier
    print("Initializing Pancreatic Cancer Classifier...")
    classifier = PancreaticCancerClassifier(img_size=(224, 224), batch_size=16)
    
    # Check if data directory exists
    if not os.path.exists('converted_training_data'):
        print("ERROR: 'converted_training_data' directory not found!")
        print("Please ensure your directory structure is as follows:")
        print("""
        [Main folder]/
        ├── converted_training_data/
        │   ├── cancerous/
        │   │   ├── exocrinic/
        │   │   │   └── exocrinic_ct_scans.jpg
        │   │   └── neuroendocrinic/
        │   │       └── neuroendocrinic_ct_scans.jpg
        │   └── noncancerous/
        │       └── healthy/
        │           └── healthy_ct_scans.jpg
        └── test_data/
            └── test_ct_scans.jpg
        """)
        return
    
    # Check if models already exist
    if os.path.exists('cancer_detector_model.h5') and os.path.exists('cancer_type_classifier_model.h5'):
        print("\nPre-trained models found. Loading models...")
        classifier.load_models()
    else:
        print("\nNo pre-trained models found. Training new models...")
        classifier.train_models(epochs=20)
        classifier.save_models()
        classifier.plot_training_history()
    
    # Test the model
    print("\n" + "="*50)
    print("TESTING THE MODEL")
    print("="*50)
    
    # Check if test directory exists
    if os.path.exists('test_data'):
        # Test with single image
        test_files = [f for f in os.listdir('test_data') if f.lower().endswith('.jpg')]
        
        if test_files:
            test_image = os.path.join('test_data', test_files[0])
            print(f"\nTesting with single image: {test_files[0]}")
            prediction = classifier.predict_single_image(test_image)
            
            print(f"\nPrediction Results:")
            print(f"  Class: {prediction['class'].upper()}")
            print(f"  Confidence: {prediction['confidence']:.2%}")
            print(f"  Cancer Probability: {prediction['cancer_probability']:.2%}")
            if prediction['type_probability'] is not None:
                print(f"  Type Probability: {prediction['type_probability']:.2%}")
        
        # Test with folder of CT scan slices
        print("\nTesting with CT scan series...")
        # Assuming test_data might contain a folder with multiple slices
        subfolders = [f for f in os.listdir('test_data') if os.path.isdir(os.path.join('test_data', f))]
        
        if subfolders:
            for folder in subfolders:
                folder_path = os.path.join('test_data', folder)
                classifier.predict_ct_scan_series(folder_path)
        else:
            # Use the test_data folder itself if it contains images
            classifier.predict_ct_scan_series('test_data')
    else:
        print("Test directory not found. Creating sample test...")
        
        # Create a sample test with a random image
        print("\nCreating a sample test prediction...")
        # You would replace this with actual test images
        
        # Example of how to use with your own images:
        print("\nTo test with your own CT scans:")
        print("1. Place CT scan images in 'test_data' folder")
        print("2. Run: classifier.predict_ct_scan_series('test_data')")
        print("3. Or for single image: classifier.predict_single_image('path/to/image.jpg')")

if __name__ == "__main__":
    main()