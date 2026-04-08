import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import keras
import tensorflow as tf
from keras.callbacks import EarlyStopping
import seaborn as sns

from residual_network import build_residual_mlp

gpus = tf.config.list_physical_devices('GPU')
if gpus:
  # Restrict TensorFlow to only use the first GPU
  try:
    tf.config.set_visible_devices(gpus[0], 'GPU')
    logical_gpus = tf.config.list_logical_devices('GPU')
    print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPU")
  except RuntimeError as e:
    # Visible devices must be set before GPUs have been initialized
    print(e)

def main():
    keras.utils.set_random_seed(42)

    data = pd.read_csv('../data/data_for_training_large.csv')
    #data2 = pd.read_csv('./data/training_synthetic_networks.csv', index_col=0)

    #data = pd.concat([data, data2], ignore_index=True)

    # Possible feature vectors 
    columns = ['num_nodes', 'avg_degree', 'Ct', 'Cs', 'Cp']
    columns = ['num_nodes', 'avg_degree', 'tp1_t', 'tp1_s', 'tp1_p']
    columns = ['num_nodes', 'avg_degree', 'Ct', 'Cs', 'Cp','tp1_t', 'tp1_s', 'tp1_p']
    y_train_phase_1 = data[['gamma', 'beta']]
    y_train_phase_2 = data['dim'] - 1 # Ensure 'dim' is zero-indexed
    X_train_phase_1 = data[columns]
    X_train_phase_2 = data[columns + ['gamma', 'beta']]

    # Number of classes of phase 2
    N = len(np.unique(y_train_phase_2))
    print(f"Number of classes: {N}")

    # For test
    X_test = pd.read_csv('../data/test_real_networks.csv', index_col=0)
    X_test = X_test[columns]

    # Normalization
    scaler_phase_1 = StandardScaler()
    scaler_phase_2 = StandardScaler()
    X_train_phase_1 = scaler_phase_1.fit_transform(X_train_phase_1)
    X_train_phase_2 = scaler_phase_2.fit_transform(X_train_phase_2)
    
    model_phase_1 = build_residual_mlp(input_dim=len(columns), 
                               hidden_layer_sizes=[32, 64, 64, 128, 256, 512, 1024, 1024, 512, 
                                                   256, 128, 64, 64, 64, 32, 32, 16, 16, 16, 8, 8], 
                               output_dim=2, dropout_rate=0.5)
    
    model_phase_2 = build_residual_mlp(input_dim=len(columns) + 2, 
                               hidden_layer_sizes=[32, 64, 64, 128, 256, 512, 1024, 1024, 512, 
                                                   256, 128, 64, 64, 64, 32, 32, 16, 16, 16, 8, 8], 
                               output_dim=N, dropout_rate=0.5, output_activation='linear')
    
    optimizer_phase_1 = keras.optimizers.AdamW(learning_rate=0.0005)

    model_phase_1.compile(optimizer=optimizer_phase_1, loss='mse', metrics=['mae'])
    early_stopping_phase_1 = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)  
    history = model_phase_1.fit(X_train_phase_1, y_train_phase_1, epochs=200,  batch_size=64,  validation_split=0.2,
                        callbacks=[early_stopping_phase_1],  verbose=2)

    loss, mae = model_phase_1.evaluate(X_train_phase_1, y_train_phase_1)
    print(f"Train mae: {mae:.4f}")

    model_phase_1.save('base_NN_model_residual_phase_1.keras')
    
    # Train phase 2
    optimizer_phase_2 = keras.optimizers.AdamW(learning_rate=0.0005)
    model_phase_2.compile(optimizer=optimizer_phase_2, loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    early_stopping_phase_2 = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    history = model_phase_2.fit(X_train_phase_2, y_train_phase_2, epochs=200,  batch_size=64,  validation_split=0.2,
                        callbacks=[early_stopping_phase_2],  verbose=2)
    loss, accuracy = model_phase_2.evaluate(X_train_phase_2, y_train_phase_2)
    print(f"Train accuracy: {accuracy:.4f}")

    model_phase_2.save('base_NN_model_residual_phase_2.keras')

    # Perform predictions
    X_test_phase_1 = scaler_phase_1.transform(X_test)
    predictions_phase_1 = model_phase_1.predict(X_test_phase_1)
    # Concatenate predictions with previous X_test on columns
    X_test_phase_2 = pd.concat([X_test, pd.DataFrame(predictions_phase_1, columns=['gamma', 'beta'])], axis=1)
    X_test_phase_2 = scaler_phase_2.transform(X_test_phase_2)
    predictions_phase_2 = model_phase_2.predict(X_test_phase_2)
    y_hat = np.argmax(predictions_phase_2, axis=1)
    y_hat = y_hat + 1

    test_networks = pd.read_csv('../data/test_real_networks.csv', index_col=0)
    for i, name in enumerate(test_networks['name']):
        print("Network "+name)
        print("Inferred dimension: "+str(y_hat[i]))
        print("Probability: "+format(predictions_phase_2[i][y_hat[i]-1], '.4f'))


if __name__ == '__main__':
    main()