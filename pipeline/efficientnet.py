import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.layers import BatchNormalization, Dense, Dropout
from tensorflow.keras import regularizers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from PIL import Image

class EfficientNetB3Binary:
    def __init__(self, checkpoint_path=None, threshold=0.1):
        self.threshold = threshold
        self.model = tf.keras.models.load_model(checkpoint_path) if checkpoint_path is not None else None

    @staticmethod
    def build_model(img_shape=(224, 224, 3)):
        # entire layer is being fine tuned trainable = True
        efficientnet_backbone = tf.keras.applications.efficientnet.EfficientNetB3(
            include_top= False, weights= "imagenet",
            input_shape= img_shape, pooling= 'max')

        # Unfreeze only the last 10 layers for a fine-tuning speedup
        efficientnet_backbone.trainable = True
        for layer in efficientnet_backbone.layers[:-10]:
            layer.trainable = False

        # Keep all BatchNormalization layers frozen
        for layer in efficientnet_backbone.layers:
            if isinstance(layer, tf.keras.layers.BatchNormalization):
                layer.trainable = False

        # Build model
        inputs = tf.keras.Input(shape=img_shape)

        # dropout set to 0, batch norm uses running mean/var (not moving)
        # does not affect backprogation determined by layer.trainable=True
        x = efficientnet_backbone(inputs, training=False)

        x = BatchNormalization()(x)

        x = Dense(
            256,
            activation='relu',
            kernel_regularizer=regularizers.l2(0.0001)
        )(x)

        x = Dropout(0.45)(x)

        outputs = Dense(1, activation='sigmoid')(x)

        model = tf.keras.Model(inputs, outputs)

        # Compile
        model.compile(
            optimizer=tf.keras.optimizers.Adamax(
                learning_rate=1e-5
            ),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )

        model.summary()
        return model

    @staticmethod
    def prepare_binary_data(classification_df, classification_test_df, SEED=42):
        # Keep all the no_tumor images
        BINARY_no_tumor = classification_df[classification_df['labels'] == 'no_tumor'].copy()

        # Sample desired subsets of each tumor class
        BINARY_meningioma = classification_df[classification_df['labels'] == 'meningioma'].sample(n=355, random_state=SEED)
        BINARY_pituitary = classification_df[classification_df['labels'] == 'pituitary'].sample(n=356, random_state=SEED)
        BINARY_glioma = classification_df[classification_df['labels'] == 'glioma'].sample(n=356, random_state=SEED)

        # Combine samples
        binary_df = pd.concat([
            BINARY_no_tumor, BINARY_meningioma, BINARY_pituitary, BINARY_glioma
        ])

        # Change tumor labels to YES = 1 and no_tumor to NO = 0
        binary_df['labels'] = binary_df['labels'].replace({
            'meningioma': '1',
            'pituitary': '1',
            'glioma': '1',
            'no_tumor': '0'
        })

        # Stratify data into train using sklearn.model_selection
        strat = binary_df['labels']
        train_df, eval_df = train_test_split(binary_df,  train_size= 0.8, shuffle= True, random_state= SEED, stratify= strat)

        # Make binary test labels // .isin() makes boolean arr // astype maps to 1 / 0
        test_df = classification_test_df.copy()

        test_df['labels'] = test_df['labels'].isin(
            ['meningioma', 'pituitary', 'glioma']).astype(int).astype(str)


        # Print new data distribution
        print("_____________________________________________________")
        print("BINARY TRAIN / EVAL DATASET")
        print("_____________________________________________________")
        print(binary_df['labels'].value_counts())
        print()
        print()
        print("_____________________________________________________")
        print()
        print("BINARY TEST DATASET")
        print("_____________________________________________________")
        print(test_df['labels'].value_counts())

        return train_df, eval_df, test_df

    @staticmethod
    def data_generators(train_df, eval_df, test_df):
        batch_size = 8
        img_size = (224, 224)
        channels = 3

        # input channel dim last in tensorflow
        img_shape = (img_size[0], img_size[1], channels)

        tr_gen = ImageDataGenerator()
        ts_gen = ImageDataGenerator()

        train_gen = tr_gen.flow_from_dataframe(
            train_df, x_col= 'filepaths',
            y_col= 'labels',
            target_size= img_size,
            class_mode= 'binary',
            color_mode= 'rgb', shuffle= True, batch_size= batch_size)

        eval_gen = ts_gen.flow_from_dataframe(
            eval_df,
            x_col= 'filepaths',
            y_col= 'labels',
            target_size= img_size,
            class_mode= 'binary',
            color_mode= 'rgb', shuffle= False, batch_size= batch_size)

        test_gen = ts_gen.flow_from_dataframe(
            test_df,
            x_col='filepaths',
            y_col='labels',
            target_size=img_size,
            class_mode='binary',
            color_mode='rgb',shuffle=False,batch_size=batch_size
        )

        return train_gen, eval_gen, test_gen

    def predict_with_scores(self, image):
        if self.model is None:
            raise RuntimeError("Load a trained EfficientNet checkpoint first.")
        # Match ImageDataGenerator defaults: RGB, nearest resize, no rescale.
        image = image.convert("RGB").resize((224, 224), Image.Resampling.NEAREST)
        predictions = self.model.predict(np.expand_dims(np.asarray(image, dtype=np.float32), 0), verbose=0)
        score = float(np.asarray(predictions).reshape(-1)[0])
        return {"label": "tumor" if score > self.threshold else "no_tumor", "tumor_score": score, "threshold": self.threshold}

    def predict(self, image):
        return self.predict_with_scores(image)["label"]
