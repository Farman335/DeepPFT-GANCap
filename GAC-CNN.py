import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, roc_auc_score, roc_curve, \
    confusion_matrix, matthews_corrcoef
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Conv1D, Dense, Flatten, Multiply, Reshape
from tensorflow.keras.layers import LayerNormalization, Activation, Layer
from tensorflow.keras.callbacks import EarlyStopping


# Load data from CSV
def load_data(file_path):
    data = pd.read_csv(file_path)
    X = data.iloc[:, :-1].values  # Features
    y = data.iloc[:, -1].values   # Labels
    return X, y


# Normalize features
def preprocess_data(X):
    scaler = StandardScaler()
    return scaler.fit_transform(X)


# Feedback noise layer to simulate adversarial GAN input
class FeedbackNoiseLayer(Layer):
    def call(self, inputs):
        noise = tf.random.normal(shape=tf.shape(inputs))
        return inputs * noise


# Capsule-like CNN (simplified)
def capsule_block(x, filters, kernel_size=3):
    x = Conv1D(filters, kernel_size, padding='same', activation='relu')(x)
    x = LayerNormalization()(x)
    x = Conv1D(filters, kernel_size, padding='same', activation='relu')(x)
    x = LayerNormalization()(x)
    return x


# Build Generative Adversarial Capsule CNN (GAC-CNN)
def build_gac_cnn(input_shape):
    inputs = Input(shape=input_shape)

    # Simulated feedback noise (GAN-style)
    x = FeedbackNoiseLayer()(inputs)

    # Capsule-like block
    x = capsule_block(x, filters=64, kernel_size=5)
    x = capsule_block(x, filters=64, kernel_size=3)

    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    outputs = Dense(1, activation='sigmoid')(x)

    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


# Evaluation metrics
def evaluate_metrics(y_true, y_pred_prob):
    y_pred = (y_pred_prob > 0.5).astype(int)
    acc = accuracy_score(y_true, y_pred)
    sn = recall_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_pred_prob)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    sp = tn / (tn + fp)
    mcc = matthews_corrcoef(y_true, y_pred)
    return acc, sn, sp, prec, f1, auc, mcc


# Plot ROC Curve
def plot_roc_curve(y_true, y_pred_prob, fold_idx):
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    plt.plot(fpr, tpr, label=f"Fold {fold_idx} (AUC = {roc_auc_score(y_true, y_pred_prob):.2f})")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()


# Main training + evaluation with 5-fold cross-validation
def main(file_path):
    X, y = load_data(file_path)
    X = preprocess_data(X)
    X = X.reshape((X.shape[0], X.shape[1], 1))  # Reshape for Conv1D
    input_shape = (X.shape[1], 1)

    kfold = KFold(n_splits=5, shuffle=True, random_state=42)
    accs, sens, specs, precs, f1s, aucs, mccs = [], [], [], [], [], [], []

    model = build_gac_cnn(input_shape)

    plt.figure(figsize=(8, 6))

    for fold_idx, (train_idx, test_idx) in enumerate(kfold.split(X)):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        early_stop = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)

        model.fit(X_train, y_train, epochs=50, batch_size=100, verbose=1,
                  validation_data=(X_test, y_test), callbacks=[early_stop])

        y_pred_prob = model.predict(X_test)

        acc, sn, sp, prec, f1, auc, mcc = evaluate_metrics(y_test, y_pred_prob)
        accs.append(acc)
        sens.append(sn)
        specs.append(sp)
        precs.append(prec)
        f1s.append(f1)
        aucs.append(auc)
        mccs.append(mcc)

        plot_roc_curve(y_test, y_pred_prob, fold_idx)

    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.tight_layout()
    plt.show()

    # Save model
    model_json = model.to_json()
    with open("GAC_Capsule_CNN.json", "w") as json_file:
        json_file.write(model_json)
    model.save_weights("GAC_Capsule_CNN.weights.h5")

    # Print average results
    print(f"Accuracy:    {np.mean(accs):.4f}")
    print(f"Sensitivity: {np.mean(sens):.4f}")
    print(f"Specificity: {np.mean(specs):.4f}")
    print(f"Precision:   {np.mean(precs):.4f}")
    print(f"F1-score:    {np.mean(f1s):.4f}")
    print(f"AUC:         {np.mean(aucs):.4f}")
    print(f"MCC:         {np.mean(mccs):.4f}")


# Run the GAC-CNN
main("RMP-PSSM-train.csv")  # Replace with your dataset path
