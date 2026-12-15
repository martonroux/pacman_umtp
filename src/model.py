from tensorflow.keras import Input, Model
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam


def define_model(input_dim, num_classes, learning_rate=1e-3):
    inputs = Input(shape=(input_dim,), name="input")
    x = Dense(32, activation="relu", name="h1")(inputs)
    x = Dense(32, activation="relu", name="h2")(x)
    outputs = Dense(num_classes, activation="softmax", name="output")(x)
    model = Model(inputs, outputs, name="mlp_simple")
    model.compile(
        optimizer=Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
