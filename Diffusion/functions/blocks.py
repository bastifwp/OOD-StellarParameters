import tensorflow as tf
from keras import layers


#Sinousidal embedding for time 
class SinusoidalEmbedding(layers.Layer):
    def __init__(self, embedding_dim, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = embedding_dim
    
    def call(self, x):
        half_dim = self.embedding_dim // 2
        constante = -tf.math.log(10000.0) / half_dim
        i = tf.range(half_dim, dtype=tf.float32)

        exp_const = tf.exp(i * constante)
        args = x * exp_const

        emb = tf.concat([tf.cos(args), tf.sin(args)], axis=-1) 
        return emb

    def get_config(self):
        config = super().get_config()
        config.update({"embedding_dim": self.embedding_dim})
        return config

#Basic block
#    |----x       t_emb
#    |   norm    act
#    |   act     dense
#    |   conv      |
#    |    |        |
#    |    -----|----
#    |         |
#    |        norm
#    |        act
#    |        conv
#    |         |      
#    |---------|
#            output
def res_block(x, t_embs, filters):
    h = x

    h = layers.LayerNormalization()(h)
    h = layers.Activation('swish')(h)
    h = layers.Conv1D(filters, kernel_size=3, padding="same")(h)

    t_emb_proy = layers.Activation('swish')(t_embs)
    t_emb_proy = layers.Dense(filters)(t_emb_proy)
    t_emb_proy = layers.Reshape((1, filters))(t_emb_proy)

    h = h + t_emb_proy

    h = layers.LayerNormalization()(h)
    h = layers.Activation('swish')(h)
    h = layers.Conv1D(filters, kernel_size=3, padding="same", kernel_initializer='zeros', bias_initializer='zeros')(h)

    if x.shape[-1] != filters:
        x = layers.Conv1D(filters, kernel_size=1, padding='same')(x)
    
    return x + h


#Posiblemente esto lo cambie por MultiHeadAttention de keras
def simple_attention_block(x):
    C = x.shape[-1]
    h = layers.LayerNormalization()(x)
    
    q = layers.Conv1D(C, kernel_size=1, padding='same')(h)
    k = layers.Conv1D(C, kernel_size=1, padding='same')(h)
    v = layers.Conv1D(C, kernel_size=1, padding='same')(h)

    def compute_sequence_attention(inputs):
        Q, K, V = inputs
        scale = tf.cast(C, tf.float32) ** (-0.5)
        w = tf.einsum('blc,bmc->blm', Q, K) * scale
        w = tf.nn.softmax(w, axis=-1)
        out = tf.einsum('blm,bmc->blc', w, V)
        return out

    h = layers.Lambda(compute_sequence_attention)([q, k, v])
    h = layers.Conv1D(C, kernel_size=1, padding='same', kernel_initializer='zeros', bias_initializer='zeros')(h)
    
    return x + h
    