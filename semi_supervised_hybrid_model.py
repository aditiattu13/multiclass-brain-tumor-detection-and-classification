# semi_supervised_hybrid_model.py

import tensorflow as tf

from tensorflow.keras.applications import ResNet50, DenseNet121

from tensorflow.keras.layers import (
    Input,
    GlobalAveragePooling2D,
    Dense,
    Dropout,
    BatchNormalization,
    Concatenate,
    Multiply,
    Lambda
)

from tensorflow.keras.models import Model

from tensorflow.keras.optimizers import Adam

from config import (
    IMG_SIZE,
    NUM_CLASSES,
    LEARNING_RATE,
    FINE_TUNE_LEARNING_RATE
)


# ============================================================
# RESNET50 BACKBONE
# ============================================================

def create_resnet50():

    inputs = Input(
        shape=(IMG_SIZE, IMG_SIZE, 3),
        name="resnet_input"
    )

    base = ResNet50(
        weights="imagenet",
        include_top=False
    )

    base.trainable = False

    features = base(inputs)

    features = GlobalAveragePooling2D(
        name="resnet_gap"
    )(features)

    model = Model(
        inputs=inputs,
        outputs=features,
        name="ResNet50_Backbone"
    )

    return model


# ============================================================
# DENSENET121 BACKBONE
# ============================================================

def create_densenet121():

    inputs = Input(
        shape=(IMG_SIZE, IMG_SIZE, 3),
        name="densenet_input"
    )

    base = DenseNet121(
        weights="imagenet",
        include_top=False
    )

    base.trainable = False

    features = base(inputs)

    features = GlobalAveragePooling2D(
        name="densenet_gap"
    )(features)

    model = Model(
        inputs=inputs,
        outputs=features,
        name="DenseNet121_Backbone"
    )

    return model


# ============================================================
# ATTENTION FUSION
# ============================================================

def attention_fusion(
    resnet_features,
    densenet_features
):

    combined = Concatenate(
        name="fusion_features"
    )([
        resnet_features,
        densenet_features
    ])

    attention = Dense(
        256,
        activation="relu",
        name="attention_hidden"
    )(combined)

    attention = Dense(
        2,
        activation="softmax",
        name="attention_weights"
    )(attention)

    resnet_weight = Lambda(
        lambda x: x[:, 0:1],
        name="resnet_weight"
    )(attention)

    densenet_weight = Lambda(
        lambda x: x[:, 1:2],
        name="densenet_weight"
    )(attention)

    weighted_resnet = Multiply(
        name="weighted_resnet"
    )([
        resnet_features,
        resnet_weight
    ])

    weighted_densenet = Multiply(
        name="weighted_densenet"
    )([
        densenet_features,
        densenet_weight
    ])

    fused = Concatenate(
        name="attention_fused_features"
    )([
        weighted_resnet,
        weighted_densenet
    ])

    return fused


# ============================================================
# CLASSIFICATION HEAD
# ============================================================

def classification_head(
    fused_features
):

    x = Dense(
        512,
        activation="relu",
        name="classifier_512"
    )(fused_features)

    x = BatchNormalization(
        name="classifier_bn_512"
    )(x)

    x = Dropout(
        0.5,
        name="classifier_dropout_512"
    )(x)

    x = Dense(
        256,
        activation="relu",
        name="classifier_256"
    )(x)

    x = BatchNormalization(
        name="classifier_bn_256"
    )(x)

    x = Dropout(
        0.3,
        name="classifier_dropout_256"
    )(x)

    outputs = Dense(
        NUM_CLASSES,
        activation="softmax",
        name="classification"
    )(x)

    return outputs


# ============================================================
# COMPLETE HYBRID MODEL
# ============================================================

def build_hybrid_4class_model(
    num_classes=NUM_CLASSES,
    trainable_backbones=False
):

    # --------------------------------------------------------
    # Input
    # --------------------------------------------------------

    inputs = Input(
        shape=(IMG_SIZE, IMG_SIZE, 3),
        name="mri_image"
    )


    # --------------------------------------------------------
    # Create backbones
    # --------------------------------------------------------

    resnet_model = create_resnet50()

    densenet_model = create_densenet121()


    # --------------------------------------------------------
    # Set trainable status
    # --------------------------------------------------------

    resnet_model.trainable = trainable_backbones

    densenet_model.trainable = trainable_backbones


    # --------------------------------------------------------
    # Extract features
    # --------------------------------------------------------

    resnet_features = resnet_model(
        inputs
    )

    densenet_features = densenet_model(
        inputs
    )


    # --------------------------------------------------------
    # Attention fusion
    # --------------------------------------------------------

    fused_features = attention_fusion(
        resnet_features,
        densenet_features
    )


    # --------------------------------------------------------
    # Classification
    # --------------------------------------------------------

    outputs = classification_head(
        fused_features
    )


    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="Hybrid_ResNet50_DenseNet121"
    )


    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------

    model.compile(
        optimizer=Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )


    return model


# ============================================================
# FINE-TUNING
# ============================================================

def unfreeze_top_layers(
    model,
    num_layers=20
):

    # --------------------------------------------------------
    # ResNet50
    # --------------------------------------------------------

    try:

        resnet = model.get_layer(
            "ResNet50_Backbone"
        )

        resnet.trainable = True

        for layer in resnet.layers:
            layer.trainable = False

        for layer in resnet.layers[-num_layers:]:
            layer.trainable = True

    except ValueError:

        print(
            "WARNING: ResNet50 backbone not found."
        )


    # --------------------------------------------------------
    # DenseNet121
    # --------------------------------------------------------

    try:

        densenet = model.get_layer(
            "DenseNet121_Backbone"
        )

        densenet.trainable = True

        for layer in densenet.layers:
            layer.trainable = False

        for layer in densenet.layers[-num_layers:]:
            layer.trainable = True

    except ValueError:

        print(
            "WARNING: DenseNet121 backbone not found."
        )


    # --------------------------------------------------------
    # Recompile
    # --------------------------------------------------------

    model.compile(
        optimizer=Adam(
            learning_rate=FINE_TUNE_LEARNING_RATE
        ),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model