import tensorflow as tf
import keras
from models import DiscreteDiffusionModel

class DiffusionTrainer(keras.Model):
    def __init__(self, diffModel: DiscreteDiffusionModel, **kwargs):
        super().__init__(**kwargs)
        self.diffModel = diffModel
        self.unet = diffModel.unet
        self.timesteps = diffModel.timesteps
        self.alphas_cumprod = diffModel.alphas_cumprod

    def compile(self, optimizer, loss_fn):
        super().compile()
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.loss_tracker = keras.metrics.Mean(name="loss")
        self.val_loss_tracker = keras.metrics.Mean(name="val_loss")

    @property
    def metrics(self):
        return [self.loss_tracker, self.val_loss_tracker]

    def train_step(self, data):
        
        #Data umpacking 
        x = data if isinstance(data, tf.Tensor) else data[0]
        batch_size = tf.shape(x)[0]

        #Random t for each element in the batch
        t = tf.random.uniform(minval=0, maxval=self.timesteps, shape=(batch_size,), dtype=tf.int32)
        
        #Generate noise and apply forward pass
        noise = tf.random.normal(shape=tf.shape(x))
        x_noisy = self.diffModel.forward_pass(x_start=x, t=t, noise=noise)

        #Predict noise with unet
        with tf.GradientTape() as tape:
            noise_pred = self.unet([x_noisy, tf.cast(t, tf.float32)], training=True)
            loss = self.loss_fn(noise, noise_pred)

        #Gradient and optimization
        gradients = tape.gradient(loss, self.unet.trainable_weights)
        self.optimizer.apply_gradients(zip(gradients, self.unet.trainable_weights))

        #Update trackers
        self.loss_tracker.update_state(loss)
        return {"loss": self.loss_tracker.result()}

    #To use validation data
    def test_step(self, data):
        x = data if isinstance(data, tf.Tensor) else data[0]
        batch_size = tf.shape(x)[0]

        t = tf.random.uniform(minval=0, maxval=self.timesteps, shape=(batch_size,), dtype=tf.int32)
        
        noise = tf.random.normal(shape=tf.shape(x))
        x_noisy = self.diffModel.forward_pass(x_start=x, t=t, noise=noise)

        #Predict withouth updating weights
        noise_pred = self.unet([x_noisy, tf.cast(t, tf.float32)], training=False)
        val_loss = self.loss_fn(noise, noise_pred)

        self.val_loss_tracker.update_state(val_loss)
        return {"loss": self.val_loss_tracker.result()}


