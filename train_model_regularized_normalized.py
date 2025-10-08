"""
train_model_regularized_normalized.py
TP2 - Exercice 4 : Réseau de neurones avec régularisation (L2 + Dropout)
et normalisation par lot (Batch Normalization)
"""

import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import regularizers
import mlflow
import mlflow.keras

# ============================================================
# Chargement et préparation des données MNIST
# ============================================================
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

# Mise à l’échelle et aplatissement
x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
x_test = x_test.reshape(-1, 784).astype("float32") / 255.0

# Séparation train / validation
x_val = x_train[-6000:]
y_val = y_train[-6000:]
x_train = x_train[:-6000]
y_train = y_train[:-6000]

# Création du dossier pour les figures
os.makedirs("figures", exist_ok=True)

# ============================================================
# Définition du modèle avec Batch Normalization
# ============================================================
def build_model():
    model = keras.Sequential([
        keras.layers.Dense(
            512,
            input_shape=(784,),
            kernel_regularizer=regularizers.l2(0.001)
        ),
        keras.layers.BatchNormalization(),
        keras.layers.Activation('relu'),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(10, activation='softmax')
    ])
    return model

# ============================================================
# Paramètres d’entraînement
# ============================================================
EPOCHS = 5
BATCH_SIZE = 128
LEARNING_RATE = 0.001

optimizer = keras.optimizers.Adam(learning_rate=LEARNING_RATE)

# ============================================================
# Entraînement avec suivi MLflow
# ============================================================
with mlflow.start_run(run_name="BatchNorm_Adam_Run"):
    mlflow.log_param("optimizer", "Adam")
    mlflow.log_param("learning_rate", LEARNING_RATE)
    mlflow.log_param("regularization", "L2 + Dropout + BatchNorm")
    mlflow.log_param("epochs", EPOCHS)
    mlflow.log_param("batch_size", BATCH_SIZE)

    model = build_model()
    model.compile(
        optimizer=optimizer,
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    print("\n===== Entraînement du modèle régularisé et normalisé =====")
    history = model.fit(
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(x_val, y_val),
        verbose=2
    )

    # Évaluation sur le test
    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n✅ Précision sur le test : {test_acc:.4f}")
    print(f"✅ Perte sur le test : {test_loss:.4f}")

    # Logging MLflow
    mlflow.log_metric("train_acc", history.history['accuracy'][-1])
    mlflow.log_metric("val_acc", history.history['val_accuracy'][-1])
    mlflow.log_metric("test_acc", test_acc)
    mlflow.log_metric("train_loss", history.history['loss'][-1])
    mlflow.log_metric("val_loss", history.history['val_loss'][-1])
    mlflow.log_metric("test_loss", test_loss)

    # Tracé des courbes
    epochs_range = range(1, EPOCHS + 1)
    plt.figure(figsize=(10, 4))

    # Précision
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history.history['accuracy'], 'b-', label='Train')
    plt.plot(epochs_range, history.history['val_accuracy'], 'r--', label='Validation')
    plt.title('Évolution de la précision')
    plt.xlabel('Époques')
    plt.ylabel('Précision')
    plt.legend()

    # Perte
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history.history['loss'], 'b-', label='Train')
    plt.plot(epochs_range, history.history['val_loss'], 'r--', label='Validation')
    plt.title('Évolution de la perte')
    plt.xlabel('Époques')
    plt.ylabel('Perte')
    plt.legend()

    plt.tight_layout()
    fig_path = "figures/loss_accuracy_batchnorm.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()

    # Log de la figure dans MLflow
    mlflow.log_artifact(fig_path)

    # Enregistrement du modèle
    model.save("mnist_model_regularized_normalized.keras")
    mlflow.keras.log_model(model, artifact_path="mnist_model_regularized_normalized")
 
print("\n✅ Modèle entraîné, sauvegardé et loggé avec MLflow !")
