import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import roc_auc_score, log_loss


class FGNN(tf.keras.Model):

    def __init__(self, args, feature_size, run_cnt=1):
        super().__init__()

        self.feature_size = feature_size
        self.field_size = args.field_size
        self.embedding_size = args.embedding_size
        self.blocks = args.blocks
        self.heads = args.heads
        self.has_residual = args.has_residual

        self.batch_size = args.batch_size
        self.learning_rate = args.learning_rate
        self.epoch = args.epoch

        self.save_path = args.save_path + str(run_cnt) + "/"
        os.makedirs(self.save_path, exist_ok=True)

        # ================================
        # Embedding
        # ================================
        self.embedding = tf.keras.layers.Embedding(
            input_dim=self.feature_size,
            output_dim=self.embedding_size
        )

        # ================================
        # Attention Projection (Q,K,V)
        # ================================
        self.W_q = tf.keras.layers.Dense(self.embedding_size)
        self.W_k = tf.keras.layers.Dense(self.embedding_size)
        self.W_v = tf.keras.layers.Dense(self.embedding_size)

        # ================================
        # GRU Cell for Node Update
        # ================================
        self.gru_cell = tf.keras.layers.GRUCell(self.embedding_size)

        # ================================
        # Output
        # ================================
        self.flatten = tf.keras.layers.Flatten()
        self.output_layer = tf.keras.layers.Dense(1)

        self.optimizer = tf.keras.optimizers.Adam(
            learning_rate=self.learning_rate
        )

        self.loss_fn = tf.keras.losses.BinaryCrossentropy()

        self.best_metric = 0.0

        # Force build
        dummy_i = tf.zeros((1, self.field_size), dtype=tf.int32)
        dummy_x = tf.zeros((1, self.field_size), dtype=tf.float32)
        self((dummy_i, dummy_x))

    # =====================================================
    # Message Passing Layer
    # =====================================================
    def message_passing(self, h):

        # h shape: (B, F, D)

        Q = self.W_q(h)   # (B, F, D)
        K = self.W_k(h)   # (B, F, D)
        V = self.W_v(h)   # (B, F, D)

        # Attention scores
        scores = tf.matmul(Q, K, transpose_b=True)
        scores = scores / tf.math.sqrt(
            tf.cast(self.embedding_size, tf.float32)
        )

        alpha = tf.nn.softmax(scores, axis=-1)  # (B, F, F)

        # Message aggregation
        messages = tf.matmul(alpha, V)  # (B, F, D)

        # GRU update per node
        B = tf.shape(h)[0]
        F = self.field_size

        h_new = []

        for i in range(F):
            hi = h[:, i, :]
            mi = messages[:, i, :]
            output, _ = self.gru_cell(mi, [hi])
            h_new.append(output)

        h_new = tf.stack(h_new, axis=1)

        if self.has_residual:
            h_new = h_new + h

        return h_new

    # =====================================================
    # Forward Pass
    # =====================================================
    def call(self, inputs, training=False):

        Xi, Xv = inputs

        h = self.embedding(Xi)          # (B, F, D)
        h = h * tf.expand_dims(Xv, -1)

        # Multiple GNN blocks
        for _ in range(self.blocks):
            h = self.message_passing(h)

        h = self.flatten(h)
        logits = self.output_layer(h)

        return tf.nn.sigmoid(logits)

    # =====================================================
    # Training
    # =====================================================
    def train_batch(self, Xi, Xv, y):

        Xi = tf.convert_to_tensor(Xi, dtype=tf.int32)
        Xv = tf.convert_to_tensor(Xv, dtype=tf.float32)
        y = tf.convert_to_tensor(y, dtype=tf.float32)
        y = tf.expand_dims(y, axis=1)

        with tf.GradientTape() as tape:
            preds = self((Xi, Xv), training=True)
            loss = self.loss_fn(y, preds)

        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.trainable_variables)
        )

        return loss

    def fit_once(self, Xi_train, Xv_train, y_train,
                 epoch, file_count,
                 Xi_valid, Xv_valid, y_valid,
                 early_stopping=True):

        total_batch = len(y_train) // self.batch_size

        for i in range(total_batch):
            start = i * self.batch_size
            end = start + self.batch_size
            self.train_batch(
                Xi_train[start:end],
                Xv_train[start:end],
                y_train[start:end]
            )

        auc, val_loss = self.evaluate(Xi_valid, Xv_valid, y_valid)

        print(f"FGNN Fit_Once epoch {epoch} file {file_count}")
        print(f"FGNN Fit_Once epoch AUC={auc:.4f}, LOGLOSS={val_loss:.4f}")
        
        if auc > self.best_metric:
            self.best_metric = auc
            self.save()
            return True
        else:
            return not early_stopping

    # =====================================================
    # Prediction
    # =====================================================
    def predict(self, Xi, Xv):

        dataset = tf.data.Dataset.from_tensor_slices((Xi, Xv))
        dataset = dataset.batch(self.batch_size)

        preds = []

        for Xi_batch, Xv_batch in dataset:
            batch_pred = self(
                (Xi_batch, Xv_batch),
                training=False
            )
            preds.append(batch_pred)

        preds = tf.concat(preds, axis=0)
        return preds.numpy().reshape(-1)

    def evaluate(self, Xi, Xv, y):

        y_pred = self.predict(Xi, Xv)
        y_pred = np.clip(y_pred, 1e-6, 1 - 1e-6)

        auc = roc_auc_score(y, y_pred)
        loss = log_loss(y, y_pred)

        return auc, loss

    def save(self):
        self.save_weights(self.save_path + "model.weights.h5")

    def restore(self):
        self.load_weights(self.save_path + "model.weights.h5")

