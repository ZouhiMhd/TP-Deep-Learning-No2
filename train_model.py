import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import regularizers
import numpy as np
import mlflow
import mlflow.tensorflow

#Chargement du jeu de donn es MNIST
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

#Use 90% for training and 10% for validation (dev)
x_val = x_train[54000:]
y_val = y_train[54000:]
x_train = x_train[:54000]
y_train = y_train[:54000]

#Normalisation des donn es
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_val = x_val.astype("float32") / 255.0
 
#Redimensionnement des images pour les r seaux fully-connected
x_train = x_train.reshape(-1, 784)
x_test = x_test.reshape(-1, 784)
x_val = x_val.reshape(-1, 784)



#Variables pour les param tres
EPOCHS = 5
BATCH_SIZE = 128
DROPOUT_RATE = 0.2
#Lancement de la session de suivi MLflow
with mlflow.start_run():
# Enregistrement des param tres
	mlflow.log_param("epochs", EPOCHS)
	mlflow.log_param("batch_size", BATCH_SIZE)
	mlflow.log_param("dropout_rate", DROPOUT_RATE)

#Construction du mod le

# model = keras.Sequential([
# 	keras.layers.Dense(512, activation='relu', input_shape=(784,)),
# 	keras.layers.Dropout(0.2),
# 	keras.layers.Dense(10, activation='softmax')
# ])

# Construction du modèle avec régularisation
model = keras.Sequential([
    keras.layers.Dense(
        512, 
        activation='relu', 
        input_shape=(784,),
        kernel_regularizer=regularizers.l2(0.001)  # régularisation L2
    ),
    keras.layers.Dropout(0.3),  # dropout renforcé après la couche cachée
    keras.layers.Dense(10, activation='softmax')
])

#Compilation du mod le
model.compile(
optimizer='adam',
loss='sparse_categorical_crossentropy',
metrics=['accuracy']
)
 
#Entrainement du mod le
history = model.fit(
x_train,
y_train,
epochs=5,
batch_size=128,
validation_data=(x_val, y_val) # Use the validation set
)
 
# valuation du mod le
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"Pr cision sur les donn es de test: {test_acc:.4f}")

 
#Sauvegarde du mod le
# model.save("mnist_model.h5")
model.save("mnist_model_regularized.h5")
print(" Mod le sauvegard sous mnist_model_regularized.h5")

# Enregistrement des m triques
mlflow.log_metric("test_accuracy", test_acc)

# Enregistrement du mod le complet
# mlflow.keras.log_model(model, "mnist-model")
mlflow.keras.log_model(model, "mnist-model-regularized")
