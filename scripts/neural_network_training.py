import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import keras
import tensorflow as tf
from keras.callbacks import EarlyStopping
import seaborn as sns

from residual_network import build_residual_mlp


def main():
    keras.utils.set_random_seed(42)
    os.environ["TF_DISABLE_MLIR_OPTIMIZATION"] = "1"

    data = pd.read_csv('./data/data_for_training_new.csv')

    # Possible feature vectors 
    columns = ['num_nodes', 'avg_degree', 'Ct', 'Cs', 'Cp']
    columns = ['num_nodes', 'Ct', 'Cs', 'Cp']
    #columns = ['num_nodes', 'avg_degree', 'tp1_t', 'tp1_s', 'tp1_p']
    #columns = ['num_nodes', 'avg_degree', 'Ct', 'Cs', 'Cp','tp1_t', 'tp1_s', 'tp1_p']

    X_train = data[columns]
    y_train = data['dim']
    y_train = y_train - 1  # Ensure 'dim' is zero-indexed

    # Number of classes
    N = len(np.unique(y_train))
    print(f"Number of classes: {N}")

    print(X_train.head())
    print(X_train.shape)

    # Normalization
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)

    
    model = build_residual_mlp(input_dim=len(columns), 
                               hidden_layer_sizes=[32, 64, 64, 128, 256, 512, 1024, 1024, 512, 
                                                   256, 128, 64, 64, 64, 32, 32, 16, 16, 16, 8, 8], 
                               output_dim=N, dropout_rate=0.5)
    
    optimizer = keras.optimizers.AdamW(learning_rate=0.0005)
    model.compile(optimizer=optimizer, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)  
    history = model.fit(X_train, y_train, epochs=300,  batch_size=64,  validation_split=0.2,
                        callbacks=[early_stopping],  verbose=2)

    loss, accuracy = model.evaluate(X_train, y_train)
    print(f"Train accuracy: {accuracy:.4f}")
    
    
    model.save('./NN_models/residual_polygon.keras')

if __name__ == '__main__':
    main()