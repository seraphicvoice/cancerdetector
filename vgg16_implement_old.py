import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, applications, optimizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)
tf.random.set_seed(42)

class PancreaticCancerClassifier:
    def __init__(self, img_size=(224, 224), batch_size=32):
        self.img_size = img_size
        self.batch_size = batch_size
        self.num_channels = 3
        self.train_dir = 'converted_training_data'
        self.test_dir = 'test_data'
        self.cancer_detector = None
        self.cancer_type_classifier = None
        self.history1 = None
        self.history2 = None

    def create_data_generators(self):
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2
        )
        val_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)
        return train_datagen, val_datagen

    def load_training_data(self):
        train_datagen, val_datagen = self.create_data_generators()

        train_generator1 = train_datagen.flow_from_directory(
            self.train_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            subset='training',
            shuffle=True
        )

        val_generator1 = val_datagen.flow_from_directory(
            self.train_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            subset='validation',
            shuffle=False
        )

        cancerous_dir = os.path.join(self.train_dir, 'cancerous')

        train_generator2 = train_datagen.flow_from_directory(
            cancerous_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            subset='training',
            shuffle=True
        )

        val_generator2 = val_datagen.flow_from_directory(
            cancerous_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='binary',
            subset='validation',
            shuffle=False
        )

        return (train_generator1, val_generator1), (train_generator2, val_generator2)

    def build_cancer_detector(self):
        base_model = applications.VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(self.img_size[0], self.img_size[1], self.num_channels)
        )
        base_model.trainable = False

        inputs = tf.keras.Input(shape=(self.img_size[0], self.img_size[1], self.num_channels))
        x = applications.vgg16.preprocess_input(inputs)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)

        model = models.Model(inputs, outputs)
        model.compile(
            optimizer=optimizers.Adam(learning_rate=1e-4),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        return model

    def build_cancer_type_classifier(self):
        base_model = applications.VGG16(
            weights='imagenet',
            include_top=False,
            input_shape=(self.img_size[0], self.img_size[1], self.num_channels)
        )
        base_model.trainable = False

        inputs = tf.keras.Input(shape=(self.img_size[0], self.img_size[1], self.num_channels))
        x = applications.vgg16.preprocess_input(inputs)
        x = base_model(x, training=False)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dense(512, activation='relu')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.Dropout(0.3)(x)
        outputs = layers.Dense(1, activation='sigmoid')(x)

        model = models.Model(inputs, outputs)
        model.compile(
            optimizer=optimizers.Adam(learning_rate=1e-4),
            loss='binary_crossentropy',
            metrics=['accuracy', tf.keras.metrics.AUC(name='auc')]
        )
        return model

    def train_models(self, epochs=20):
        (train_gen1, val_gen1), (train_gen2, val_gen2) = self.load_training_data()

        self.cancer_detector = self.build_cancer_detector()
        self.cancer_type_classifier = self.build_cancer_type_classifier()

        early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
        reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, min_lr=1e-7)

        checkpoint1 = ModelCheckpoint('best_cancer_detector.h5', monitor='val_accuracy', save_best_only=True, mode='max')
        checkpoint2 = ModelCheckpoint('best_cancer_type_classifier.h5', monitor='val_accuracy', save_best_only=True, mode='max')

        self.history1 = self.cancer_detector.fit(
            train_gen1,
            steps_per_epoch=train_gen1.samples // self.batch_size,
            validation_data=val_gen1,
            validation_steps=val_gen1.samples // self.batch_size,
            epochs=epochs,
            callbacks=[early_stopping, reduce_lr, checkpoint1]
        )

        self.history2 = self.cancer_type_classifier.fit(
            train_gen2,
            steps_per_epoch=train_gen2.samples // self.batch_size,
            validation_data=val_gen2,
            validation_steps=val_gen2.samples // self.batch_size,
            epochs=epochs,
            callbacks=[early_stopping, reduce_lr, checkpoint2]
        )

        return self.history1, self.history2

    def predict_single_image(self, image_path):
        img = Image.open(image_path).convert('RGB')
        img = img.resize(self.img_size)
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        cancer_prob = self.cancer_detector.predict(img_array, verbose=0)[0][0]

        if cancer_prob > 0.5:
            type_prob = self.cancer_type_classifier.predict(img_array, verbose=0)[0][0]
            if type_prob > 0.5:
                return {'class': 'exocrinic', 'confidence': float(cancer_prob * type_prob)}
            else:
                return {'class': 'neuroendocrinic', 'confidence': float(cancer_prob * (1 - type_prob))}
        else:
            return {'class': 'healthy', 'confidence': float(1 - cancer_prob)}

    def save_models(self):
        self.cancer_detector.save('cancer_detector_model.h5')
        self.cancer_type_classifier.save('cancer_type_classifier_model.h5')

    def load_models(self):
        self.cancer_detector = models.load_model('cancer_detector_model.h5')
        self.cancer_type_classifier = models.load_model('cancer_type_classifier_model.h5')


def main():
    classifier = PancreaticCancerClassifier(img_size=(224, 224), batch_size=16)

    if os.path.exists('cancer_detector_model.h5') and os.path.exists('cancer_type_classifier_model.h5'):
        classifier.load_models()
    else:
        classifier.train_models(epochs=20)
        classifier.save_models()

    if os.path.exists('test_data'):
        files = [f for f in os.listdir('test_data') if f.lower().endswith('.jpg')]
        if files:
            result = classifier.predict_single_image(os.path.join('test_data', files[0]))
            print(result)


if __name__ == '__main__':
    main()
