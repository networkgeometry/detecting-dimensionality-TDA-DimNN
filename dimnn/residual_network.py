from tensorflow.keras.layers import Input, Dense, Add, Activation, Dropout
from tensorflow.keras.models import Model


def residual_block(x, units, activation='relu', dropout_rate=0.0):
    """
    Constructs a residual block with two Dense layers and dropout applied on the main branch.
    
    Parameters:
    - x: Input tensor.
    - units: Number of neurons in the block.
    - activation: Activation function to use.
    - dropout_rate: Float between 0 and 1, fraction of the input units to drop.
    
    Returns:
    - Output tensor after applying the residual block.
    """
    # Save the original input to use as the shortcut connection.
    shortcut = x
    # If dimensions don't match, project the shortcut to the desired number of units.
    if x.shape[-1] != units:
        shortcut = Dense(units, activation=None)(shortcut)
    
    # Main branch: First Dense layer with activation.
    out = Dense(units, activation=activation)(x)
    if dropout_rate > 0:
        out = Dropout(dropout_rate)(out)
    
    # Second Dense layer without activation.
    out = Dense(units, activation=None)(out)
    if dropout_rate > 0:
        out = Dropout(dropout_rate)(out)
    
    # Add the shortcut connection.
    out = Add()([out, shortcut])
    # Apply activation after the addition.
    out = Activation(activation)(out)
    return out

def build_residual_mlp(input_dim, hidden_layer_sizes, output_dim, 
                       hidden_activation='relu', output_activation='softmax',
                       dropout_rate=0.0):
    """
    Builds a residual MLP model with dropout.
    
    Parameters:
    - input_dim: int, the number of features in the input.
    - hidden_layer_sizes: list of ints, each representing the number of neurons in each residual block.
    - output_dim: int, the number of output units (e.g., number of classes).
    - hidden_activation: str, activation function for hidden layers.
    - output_activation: str, activation function for the output layer.
    - dropout_rate: float between 0 and 1, dropout rate applied in the residual blocks.
    
    Returns:
    - model: A compiled Keras model.
    """
    # Define the input layer.
    inputs = Input(shape=(input_dim,))
    x = inputs
    
    # Stack residual blocks as specified by hidden_layer_sizes.
    for units in hidden_layer_sizes:
        x = residual_block(x, units, activation=hidden_activation, dropout_rate=dropout_rate)
    
    # Final output layer.
    outputs = Dense(output_dim, activation=output_activation)(x)
    
    # Create and compile the model.
    model = Model(inputs=inputs, outputs=outputs)
    return model


def build_plain_mlp(
    input_dim,
    hidden_layer_sizes,
    output_dim,
    dropout_rate=0.0,
    activation='relu',
    final_activation='softmax',
):
    inputs = Input(shape=(input_dim,))
    x = inputs

    for index, width in enumerate(hidden_layer_sizes):
        x = Dense(width, activation=activation, name=f"dense_{index}")(x)
        if dropout_rate > 0.0:
            x = Dropout(dropout_rate, name=f"drop_{index}")(x)

    outputs = Dense(output_dim, activation=final_activation, name="logits")(x)
    return Model(inputs=inputs, outputs=outputs, name="plain_mlp")
