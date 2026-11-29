import numpy as np
import tensorflow as tf
import keras 
from keras import layers, Model
from blocks import SinusoidalEmbedding, res_block, simple_attention_block

def base_arch(input_shape=(200, 11), time_emb_dim=32*4, filters=[32,64,128,128]):
    #Inputs
    inputs_x = layers.Input(shape=input_shape, name="input_x") 
    inputs_t = layers.Input(shape=(1,), name="input_t")

    #List to make skip connections
    skips = []

    #Pass the time through sinusodial embedding
    t_emb = SinusoidalEmbedding(embedding_dim=time_emb_dim)(inputs_t)
    t_emb = layers.Dense(time_emb_dim, activation="swish")(t_emb)

    #Encoder
    #--- Encoder block 1 ----
    x = res_block(inputs_x, t_emb, filters=filters[0])
    skips.append(x)
    x = res_block(x, t_emb, filters=filters[0])
    skips.append(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    #--- Encoder block 2 ----
    x = res_block(x, t_emb, filters=filters[1]) 
    skips.append(x)
    x = simple_attention_block(x)
    x = res_block(x, t_emb, filters=filters[1]) 
    skips.append(x)
    x = simple_attention_block(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    #--- Encoder block 3 ----
    x = res_block(x, t_emb, filters=filters[2])
    skips.append(x)
    x = simple_attention_block(x)
    x = res_block(x, t_emb, filters=filters[2])
    skips.append(x)
    x = simple_attention_block(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    #Bootleneck
    x = res_block(x, t_emb, filters=filters[3])
    x = simple_attention_block(x)
    x = res_block(x, t_emb, filters=filters[3])
    x = simple_attention_block(x)

    #Decoder
    #--- Decoder block 1 ----
    x = layers.UpSampling1D(size=2)(x)
    x = layers.Concatenate()([x, skips.pop()])
    x = res_block(x, t_emb, filters=filters[2])
    x = layers.Concatenate()([x, skips.pop()])
    x = res_block(x, t_emb, filters=filters[2])

    #--- Decoder block 2 ----
    x = layers.UpSampling1D(size=2)(x)
    x = layers.Concatenate()([x, skips.pop()]) 
    x = res_block(x, t_emb, filters=filters[1])
    x = layers.Concatenate()([x, skips.pop()])
    x = res_block(x, t_emb, filters=filters[1])

    #--- Decoder block 3 ----
    x = layers.UpSampling1D(size=2)(x)
    x = layers.Concatenate()([x, skips.pop()]) 
    x = res_block(x, t_emb, filters=filters[0])
    x = simple_attention_block(x)
    x = layers.Concatenate()([x, skips.pop()])
    x = res_block(x, t_emb, filters=filters[0])
    x = simple_attention_block(x)

    #Out layers
    x = layers.LayerNormalization()(x)
    x = layers.Activation('swish')(x)
    outputs = layers.Conv1D(filters=input_shape[-1], kernel_size=3, padding='same', name="eps_pred")(x)

    model = Model(inputs=[inputs_x, inputs_t], outputs=outputs, name="Diffusion_UNet_1D")
    return model


#clase de un modelo de difusión
class DiscreteDiffusionModel(keras.Model):
    def __init__(self, unet_model, timesteps=1000, scheduler='linear', **kwargs):
        super().__init__(**kwargs)
        self.unet = unet_model 
        self.timesteps = timesteps
        self.scheduler = scheduler

        if self.scheduler == 'linear':
            self.betas = self.linear_beta_scheduler(timesteps)
        elif self.scheduler == 'cosine':
            self.betas = self. cosine_beta_schedule(timesteps)
        else:
            raise ValueError(f"Scheduler '{scheduler}' not implemented in models.py")  

        self.betas = tf.cast(self.betas, tf.float32)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = tf.math.cumprod(self.alphas)

    def _extract(self, a, t, x_start):
        """
        Extract diffusion coefficients and adapts them to realice operations with x
        """
       
        #Extrameos valores del timestep
        out = tf.gather(a, t)

        num_dims = len(x_start.shape)

        for _ in range(num_dims-1):
            out = tf.expand_dims(out, axis=-1)

        # Añade dimensiones extra (1) para hacer broadcasting con x_shape
        return out 


    #Forward pass function
    def forward_pass(self, x_start, t, noise=None):
        """
            Add nois to x_start until timestep t
            Formula: xt = sqrt(alpha_cumprod)*x0 + sqrt(1-alpha_cumprod)*eps
        """
        x_start = tf.cast(x_start, tf.float32)


        #If noise is not passed as a parameter
        if noise is None:
            noise = tf.random.normal(shape=tf.shape(x_start))

        #Configure diffusion parameters to correctly sum with x_start
        a = self._extract(tf.sqrt(self.alphas_cumprod), t, x_start) 
        one_minus_a = self._extract(tf.sqrt(1.0 - self.alphas_cumprod), t, x_start)

        return a*x_start + one_minus_a*noise



    #------- Scheduler functions ---------
    def linear_beta_scheduler(self, timesteps):
        """
            Original scheduler of DDPM
            Linear noise incremetation

        """
        beta_start = 1e-4
        beta_end = 0.02

        return np.linspace(beta_start, beta_end, timesteps, dtype=np.float32)

    def cosine_beta_schedule(self, timesteps, s=0.008):
        """
            Cosine Scheduler
            Avoid the data to be destroy quickly
        """
        steps = timesteps + 1
        x = np.linspace(0, timesteps, steps)
        alphas_cumprod = np.cos(((x / timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])

        #Clip to avoid insestability        
        return np.clip(betas, 0.0001, 0.999).astype(np.float32)

    #------- Saving the model ----------
    def get_config(self):
        """
            allows to use model.save()
        """
        config = super().get_config()
        config.update({
            "timesteps": self.timesteps,
            "scheduler": self.scheduler
        })
        return config
        

'''
Not used 
#Following CoordConvs Ideas now we will use
#-> Positional embeddings
def pos_emb_arch(input_shape=(200, 11), time_emb_dim=32*4, filters=[32,64,128,128], wl_norm=None):
    #Inputs
    inputs_x = layers.Input(shape=input_shape, name="input_x") 
    inputs_t = layers.Input(shape=(1,), name="input_t")

    #List to make skip connections
    skips = []

    #Pass the time through sinusodial embedding
    t_emb = SinusoidalEmbedding(embedding_dim=time_emb_dim)(inputs_t)
    t_emb = layers.Dense(time_emb_dim, activation="swish")(t_emb)

    #Initial spectra processing
    x = layers.Conv1D(filters=filters[0], kernel_size=3, padding='same', name="initial_conv")(inputs_x)

    def inject_wavelength(tensor_x):
        batch_size = tf.shape(tensor_x)[0]
        wl_tensor = tf.constant(wl_norm, dtype=tf.float32)
        wl_expanded = tf.expand_dims(wl_tensor, axis=0)  
        return tf.tile(wl_expanded, [batch_size, 1,1])

    wl_tiled = layers.Lambda(inject_wavelength, name="wl_injector")(inputs_x)

    #Positional Embeddings
    wl_emb = layers.Dense(filters[0], activation="swish", name="wl_emb_1")(wl_tiled)
    wl_emb = layers.Dense(filters[0], name="wl_emb_2")(wl_emb)

    #Addition to spectra
    x = layers.Add(name="spatial_fusion")([x, wl_emb])

    #Encoder
    #--- Encoder block 1 ----
    x = res_block(inputs_x, t_emb, filters=filters[0])
    skips.append(x)
    x = res_block(x, t_emb, filters=filters[0])
    skips.append(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    #--- Encoder block 2 ----
    x = res_block(x, t_emb, filters=filters[1]) 
    skips.append(x)
    x = simple_attention_block(x)
    x = res_block(x, t_emb, filters=filters[1]) 
    skips.append(x)
    x = simple_attention_block(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    #--- Encoder block 3 ----
    x = res_block(x, t_emb, filters=filters[2])
    skips.append(x)
    x = simple_attention_block(x)
    x = res_block(x, t_emb, filters=filters[2])
    skips.append(x)
    x = simple_attention_block(x)
    x = layers.MaxPooling1D(pool_size=2)(x)

    #Bootleneck
    x = res_block(x, t_emb, filters=filters[3])
    x = simple_attention_block(x)
    x = res_block(x, t_emb, filters=filters[3])
    x = simple_attention_block(x)

    #Decoder
    #--- Decoder block 1 ----
    x = layers.UpSampling1D(size=2)(x)
    x = layers.Concatenate()([x, skips.pop()])
    x = res_block(x, t_emb, filters=filters[2])
    x = layers.Concatenate()([x, skips.pop()])
    x = res_block(x, t_emb, filters=filters[2])

    #--- Decoder block 2 ----
    x = layers.UpSampling1D(size=2)(x)
    x = layers.Concatenate()([x, skips.pop()]) 
    x = res_block(x, t_emb, filters=filters[1])
    x = layers.Concatenate()([x, skips.pop()])
    x = res_block(x, t_emb, filters=filters[1])

    #--- Decoder block 3 ----
    x = layers.UpSampling1D(size=2)(x)
    x = layers.Concatenate()([x, skips.pop()]) 
    x = res_block(x, t_emb, filters=filters[0])
    x = simple_attention_block(x)
    x = layers.Concatenate()([x, skips.pop()])
    x = res_block(x, t_emb, filters=filters[0])
    x = simple_attention_block(x)

    #Out layers
    x = layers.LayerNormalization()(x)
    x = layers.Activation('swish')(x)
    outputs = layers.Conv1D(filters=input_shape[-1], kernel_size=3, padding='same', name="eps_pred")(x)

    model = Model(inputs=[inputs_x, inputs_t], outputs=outputs, name="Diffusion_UNet_1D")
    return model




'''