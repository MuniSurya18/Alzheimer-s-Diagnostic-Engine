import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import layers, Model

# ==========================================
# 1. TEACHER MODELS (Cloud / Research Phase)
# ==========================================
def build_vit_teacher(input_shape=(224, 224, 3), num_classes=4):
    \"\"\"
    Teacher 1: Vision Transformer (ViT)
    Captures global self-attention across the MRI slice.
    \"\"\"
    # Normally imported via pip install vit-keras or HuggingFace transformers
    print("Initializing Pre-trained Vision Transformer (ViT-Base)...")
    inputs = layers.Input(shape=input_shape)
    
    # Placeholder for ViT embedding & self-attention blocks
    x = layers.GlobalAveragePooling2D()(inputs) # Simplified for structure
    x = layers.Dense(512, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation=None)(x) # Raw Logits for KD
    
    return Model(inputs, outputs, name="Teacher_ViT")

def build_swin_teacher(input_shape=(224, 224, 3), num_classes=4):
    \"\"\"
    Teacher 2: Swin Transformer
    Captures hierarchical, local-to-global spatial features.
    \"\"\"
    print("Initializing Pre-trained Swin Transformer...")
    inputs = layers.Input(shape=input_shape)
    
    # Placeholder for Swin Shifted Window blocks
    x = layers.GlobalAveragePooling2D()(inputs) # Simplified for structure
    x = layers.Dense(512, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation=None)(x) # Raw Logits for KD
    
    return Model(inputs, outputs, name="Teacher_Swin")

# ==========================================
# 2. STUDENT MODEL (Production Deployment Phase)
# ==========================================
def cbam_block(input_feature, ratio=8):
    \"\"\"
    Convolutional Block Attention Module (CBAM).
    Forces the ResNet Student to focus on critical MRI regions like the Hippocampus.
    \"\"\"
    # Channel Attention
    channel_axis = 1 if tf.keras.backend.image_data_format() == "channels_first" else -1
    filters = input_feature.shape[channel_axis]
    
    shared_layer_one = layers.Dense(filters // ratio, activation='relu', kernel_initializer='he_normal', use_bias=True, bias_initializer='zeros')
    shared_layer_two = layers.Dense(filters, kernel_initializer='he_normal', use_bias=True, bias_initializer='zeros')
    
    avg_pool = layers.GlobalAveragePooling2D()(input_feature)
    avg_pool = layers.Reshape((1, 1, filters))(avg_pool)
    assert avg_pool.shape[1:] == (1, 1, filters)
    avg_pool = shared_layer_one(avg_pool)
    avg_pool = shared_layer_two(avg_pool)
    
    max_pool = layers.GlobalMaxPooling2D()(input_feature)
    max_pool = layers.Reshape((1, 1, filters))(max_pool)
    assert max_pool.shape[1:] == (1, 1, filters)
    max_pool = shared_layer_one(max_pool)
    max_pool = shared_layer_two(max_pool)
    
    cbam_feature = layers.Add()([avg_pool, max_pool])
    cbam_feature = layers.Activation('sigmoid')(cbam_feature)
    channel_attention_feature = layers.Multiply()([input_feature, cbam_feature])
    
    # Spatial Attention
    avg_pool_sp = tf.reduce_mean(channel_attention_feature, axis=-1, keepdims=True)
    max_pool_sp = tf.reduce_max(channel_attention_feature, axis=-1, keepdims=True)
    concat_sp = layers.Concatenate(axis=-1)([avg_pool_sp, max_pool_sp])
    
    cbam_feature_sp = layers.Conv2D(filters=1, kernel_size=7, strides=1, padding='same', activation='sigmoid', kernel_initializer='he_normal', use_bias=False)(concat_sp)
    spatial_attention_feature = layers.Multiply()([channel_attention_feature, cbam_feature_sp])
    
    return spatial_attention_feature

def build_attention_student(input_shape=(224, 224, 3), num_classes=4):
    \"\"\"
    Student Model: ResNet50 augmented with Spatial/Channel Attention.
    \"\"\"
    print("Initializing Lightweight ResNet50 Student Model...")
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)
    
    x = base_model.output
    # Inject Attention Mechanism
    x = cbam_block(x)
    
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation=None)(x) # Raw Logits
    
    return Model(inputs=base_model.input, outputs=outputs, name="Student_Attention_ResNet")
