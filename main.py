import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks


df = pd.read_csv(r"D:\buffer\ECGCvdata.csv") 


df = df.drop(columns=["RECORD"])

X_df = df.drop(columns=["ECG_signal"])
y_series = df["ECG_signal"]


le = LabelEncoder()
y = le.fit_transform(y_series)
class_names = le.classes_
num_classes = len(class_names)

print("Classes:", class_names)


X_train, X_temp, y_train, y_temp = train_test_split(
    X_df, y, test_size=0.25, stratify=y, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)


X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test = X_test[..., np.newaxis]
input_shape = (X_train.shape[1], 1)


class_weights = compute_class_weight(
    "balanced", classes=np.unique(y_train), y=y_train
)
class_weight_dict = {i: w for i, w in enumerate(class_weights)}


def build_cnn(input_shape, num_classes):
    model = models.Sequential()
    model.add(layers.Input(shape=input_shape))
    model.add(layers.Conv1D(32, kernel_size=3, activation="relu", padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.MaxPooling1D(2))
    
    model.add(layers.Conv1D(64, kernel_size=3, activation="relu", padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.GlobalAveragePooling1D())
    
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(num_classes, activation="softmax"))
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

model = build_cnn(input_shape, num_classes)
model.summary()


checkpoint_cb = callbacks.ModelCheckpoint("ecg_best.h5", save_best_only=True, monitor="val_loss")
earlystop_cb = callbacks.EarlyStopping(patience=6, restore_best_weights=True)


history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=50,
    batch_size=32,
    class_weight=class_weight_dict,
    callbacks=[checkpoint_cb, earlystop_cb],
    verbose=2
)


test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")


y_pred_probs = model.predict(X_test)
y_pred = np.argmax(y_pred_probs, axis=1)

print("Classification report:")
print(classification_report(y_test, y_pred, target_names=class_names))

print("Confusion matrix:")
print(confusion_matrix(y_test, y_pred))


model.save("ecg_cnn_final.h5")
print("Model saved as ecg_cnn_final.h5")
