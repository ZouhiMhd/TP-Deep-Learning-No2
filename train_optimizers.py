import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import regularizers
import mlflow
import mlflow.tensorflow
import matplotlib.pyplot as plt
import os

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

x_train = x_train.reshape(-1, 784).astype("float32") / 255.0
x_test = x_test.reshape(-1, 784).astype("float32") / 255.0

x_val = x_train[-6000:]
y_val = y_train[-6000:]
x_train = x_train[:-6000]
y_train = y_train[:-6000]

os.makedirs("figures", exist_ok=True)

optimizers = {
    "SGD": keras.optimizers.SGD(learning_rate=0.01, momentum=0.9),
    "RMSprop": keras.optimizers.RMSprop(learning_rate=0.001),
    "Adam": keras.optimizers.Adam(learning_rate=0.001),
}

for name, opt in optimizers.items():
    print(f"\n===== Entraînement avec {name} =====")

    # Démarrage du suivi MLflow
    with mlflow.start_run(run_name=f"{name}_run"):
        # Log du nom de l’optimiseur
        mlflow.log_param("optimizer", name)
        mlflow.log_param("learning_rate", opt.learning_rate.numpy())

        # Création du modèle
        model = keras.Sequential([
            keras.layers.Dense(512, activation='relu', input_shape=(784,),
                               kernel_regularizer=regularizers.l2(0.001)),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(10, activation='softmax')
        ])

        model.compile(
            optimizer=opt,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        # Entraînement du modèle
        history = model.fit(
            x_train, y_train,
            epochs=5,
            batch_size=128,
            validation_data=(x_val, y_val),
            verbose=2
        )

        # Évaluation sur le test
        test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
        print(f"Précision test ({name}) : {test_acc:.4f}")

        # Log des métriques principales
        mlflow.log_metric("train_acc", history.history['accuracy'][-1])
        mlflow.log_metric("val_acc", history.history['val_accuracy'][-1])
        mlflow.log_metric("test_acc", test_acc)
        mlflow.log_metric("train_loss", history.history['loss'][-1])
        mlflow.log_metric("val_loss", history.history['val_loss'][-1])
        mlflow.log_metric("test_loss", test_loss)

        # Enregistrement du modèle
        mlflow.keras.log_model(model, artifact_path=f"model_{name.lower()}")

        # (Optionnel) Sauvegarde locale de la figure
        plt.figure(figsize=(10,4))
        plt.subplot(1,2,1)
        plt.plot(history.history['accuracy'], label='train')
        plt.plot(history.history['val_accuracy'], label='val')
        plt.title(f'Accuracy - {name}')
        plt.legend()

        plt.subplot(1,2,2)
        plt.plot(history.history['loss'], label='train')
        plt.plot(history.history['val_loss'], label='val')
        plt.title(f'Loss - {name}')
        plt.legend()

        plt.tight_layout()
        fig_path = f"figures/loss_accuracy_{name.lower()}.png"
        plt.savefig(fig_path, dpi=300)
        plt.close()

        # Log de la figure dans MLflow
        mlflow.log_artifact(fig_path)
