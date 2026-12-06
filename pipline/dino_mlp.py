import os
import numpy as np
from sklearn.preprocessing import LabelEncoder
from .dino import DINOFeatureExtractor

# ==========================================
# CITATION / SOURCE ATTRIBUTION
# Original code retrieved from: https://darkhelmet.github.io/cheats/python/tensorflow/
# Modified according to https://doi.org/10.3390/electronics15050952
# Adapted: paper did not specify certain hyperparameters,
# so standard recommendations from the original code source were retained.
# ==========================================

import tensorflow as tf
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import datetime


class DINOMLPClassifier:
    def __init__(self, checkpoint_path=None, classes=("glioma", "meningioma", "no_tumor", "pituitary"), extractor=None):
        self.extractor = extractor if extractor is not None else DINOFeatureExtractor()
        self.label_encoder = LabelEncoder().fit(list(classes))
        self.model = tf.keras.models.load_model(checkpoint_path) if checkpoint_path is not None else None

    def fit(self, X_train, y_train, checkpoint_dir, SEED=42):
        label_encoder = LabelEncoder()
        y_train_encoded = label_encoder.fit_transform(y_train)
        #########################
        # Stratified validtion split
        ##########################

        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train,
            y_train_encoded,
            test_size=0.20,
            stratify=y_train_encoded,
            random_state=SEED
        )

        ############################
        # FUNCTIONAL API FOR MLP
        ############################
        nfeatures = X_train.shape[1] # train data dimensions (5000, 384)
        num_classes = len(np.unique(y_fit)) # 4 classes

        inputs = layers.Input(shape=(nfeatures,))
        x = layers.Dense(100, activation='relu')(inputs)
        # x = layers.Dropout(0.2)(x) # might add later
        outputs = layers.Dense(num_classes)(x)

        model = tf.keras.Model(inputs=inputs, outputs=outputs)

        # Custom optimizer
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
            metrics=['accuracy']
        )

        ###############################
        # CONFIGURE CALLBACK SAFEGUARDS
        ###############################

        # best model dir
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_path = os.path.join(checkpoint_dir, 'best_DINO_MLP_model.keras')

        # backup model dir
        backup_dir = os.path.join(checkpoint_dir, 'backup_DINO_MLP_model')
        os.makedirs(backup_dir, exist_ok=True)

        # TensorBoard callback
        log_dir = "logs/fit/" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        tensorboard_callback = tf.keras.callbacks.TensorBoard(
            log_dir=log_dir,
            histogram_freq=1
        )

        callbacks = [
            # stops training when val loss stops improving
            tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=3, restore_best_weights=True),
            # lowers lr when val loss plateaus
            tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss',factor=0.2, patience=2,min_lr=1e-7,verbose=1),
            # saves the best current model during training
            tf.keras.callbacks.ModelCheckpoint(filepath=checkpoint_path,monitor='val_loss', save_best_only=True),
            # records train/eval metrics per epoch
            tf.keras.callbacks.CSVLogger(filename=os.path.join(checkpoint_dir,'training_history_DINO_MLP.csv'),append=False),
            tf.keras.callbacks.BackupAndRestore(backup_dir=backup_dir, save_freq='epoch', delete_checkpoint=True),
            tensorboard_callback
        ]
        print("ModelCheckpoint, EarlyStop, and  callback successfully configured.")
        print(f"Checkpoints will be saved to: {checkpoint_path}")

        model.summary()
        model.fit(
            X_fit, y_fit, batch_size=32, validation_data=(X_val, y_val),
            epochs=50, shuffle=True, callbacks=callbacks, verbose=2
        )
        self.model = tf.keras.models.load_model(checkpoint_path)
        self.label_encoder = label_encoder
        return self.model

    def predict_with_scores(self, image):
        if self.model is None:
            raise RuntimeError("Load or train the MLP first.")
        features = self.extractor.DINO_feature_extraction(image)
        single_prediction_logits = self.model.predict(tf.expand_dims(features, 0), verbose=0)
        single_prediction = tf.nn.softmax(single_prediction_logits)
        predicted_class = np.argmax(single_prediction, axis=1)
        predicted_label = self.label_encoder.inverse_transform(predicted_class)
        return {"label": str(predicted_label[0]), "probabilities": {str(c): float(p) for c, p in zip(self.label_encoder.classes_, single_prediction[0])}}

    def predict(self, image):
        return self.predict_with_scores(image)["label"]
