
import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.applications.efficientnet import preprocess_input


SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS_FEATURE = 5
EPOCHS_FINE = 10

tf.random.set_seed(SEED)



BASE_DIR = "/kaggle/input/datasets/shivamardeshna/real-and-fake-images-dataset-for-image-forensics"

DATASET_DIRS = [
    f"{BASE_DIR}/Data Set 1/Data Set 1",
    f"{BASE_DIR}/Data Set 2/Data Set 2",
    f"{BASE_DIR}/Data Set 3/Data Set 3",
    f"{BASE_DIR}/Data Set 4/Data Set 4",
]



def load_split(split_name):

    datasets = []

    for base in DATASET_DIRS:

        path = os.path.join(base, split_name)

        if not os.path.exists(path):
            continue

        ds = keras.utils.image_dataset_from_directory(
            path,
            labels="inferred",
            label_mode="binary",
            image_size=(IMG_SIZE, IMG_SIZE),
            batch_size=BATCH_SIZE,
            shuffle=True,
            seed=SEED
        )

        datasets.append(ds)

    final_ds = datasets[0]

    for ds in datasets[1:]:
        final_ds = final_ds.concatenate(ds)

    return final_ds


train_ds = load_split("train")
val_ds   = load_split("validation")
test_ds  = load_split("test")

print("Datasets Loaded Successfully")



AUTOTUNE = tf.data.AUTOTUNE

def preprocess(image, label):
    image = preprocess_input(image)
    return image, label

train_ds = train_ds.map(preprocess).prefetch(AUTOTUNE)
val_ds   = val_ds.map(preprocess).prefetch(AUTOTUNE)
test_ds  = test_ds.map(preprocess).prefetch(AUTOTUNE)



data_augmentation = keras.Sequential([
    keras.layers.RandomFlip("horizontal"),
    keras.layers.RandomRotation(0.1),
    keras.layers.RandomZoom(0.1),
    keras.layers.RandomContrast(0.1),
])



base_model = EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = data_augmentation(inputs)
x = base_model(x, training=False)

x = keras.layers.GlobalAveragePooling2D()(x)
x = keras.layers.BatchNormalization()(x)

x = keras.layers.Dense(128, activation="relu")(x)
x = keras.layers.Dropout(0.5)(x)

outputs = keras.layers.Dense(1, activation="sigmoid")(x)

model = keras.Model(inputs, outputs)

model.summary()



model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall")
    ]
)



callbacks = [

    keras.callbacks.ModelCheckpoint(
        "best_model.keras",
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=False
    ),

    keras.callbacks.ModelCheckpoint(
        "latest_model.keras",
        save_best_only=False,
        save_weights_only=False,
        save_freq="epoch"
    ),

    keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),

    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.3,
        patience=2,
        verbose=1
    )
]



history_feature = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FEATURE,
    callbacks=callbacks
)



base_model.trainable = True

for layer in base_model.layers[:-30]:
    layer.trainable = False

model.compile(
    optimizer=keras.optimizers.Adam(1e-5),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall")
    ]
)

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS_FINE,
    callbacks=callbacks
)



print("\n🔎 Test Evaluation:")

results = model.evaluate(test_ds)

for name, val in zip(model.metrics_names, results):
    print(f"{name}: {val:.4f}")



model.save("AI_vs_Human_EfficientNetB0.keras")

print("✅ Model Saved Successfully!")
