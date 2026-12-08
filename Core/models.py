"""Model definitions for stDGRN."""

import tensorflow.compat.v1 as tf
from Core.layers import (
    DualBranchEncoder, DirectionalDecoder, AsymmetricDecoder, Decoder,
    reset_layer_uids
)
from Core.metrics import masked_loss, masked_loss_pu, masked_accuracy


class Model:
    """Base model class."""

    def __init__(self, name=None):
        self.name = name or self.__class__.__name__.lower()
        self.vars = {}
        self.layers = []
        self.activations = []
        self.inputs = None
        self.outputs = None
        self.hid = None
        self.loss = 0
        self.accuracy = 0
        self.optimizer = None
        self.opt_op = None

    def build(self):
        reset_layer_uids()
        with tf.variable_scope(self.name):
            self._build()

        self.activations = [self.inputs]
        for layer in self.layers:
            self.activations.append(layer(self.activations[-1]))
        self.outputs = self.activations[-1]
        self.hid = self.activations[-2] if len(self.activations) > 1 else self.inputs

        self.vars = {v.name: v
                     for v in tf.get_collection(tf.GraphKeys.GLOBAL_VARIABLES,
                                                scope=self.name)}
        self._loss()
        self._accuracy()
        self.opt_op = self.optimizer.minimize(self.loss)

    def _build(self):
        raise NotImplementedError

    def _loss(self):
        raise NotImplementedError

    def _accuracy(self):
        raise NotImplementedError


def _l2_regularization(scope_name, weight_decay, exclude_keywords=('bias', 'temperature', 'gate')):
    """Compute scoped L2 regularization excluding bias, temperature, and gate parameters."""
    reg = 0.0
    vars_in_scope = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES, scope=scope_name)

    n_regularized = 0
    for var in vars_in_scope:
        if any(kw in var.name.lower() for kw in exclude_keywords):
            continue
        reg += weight_decay * tf.nn.l2_loss(var)
        n_regularized += 1

    return reg


class DeepRIG_Directed_PU(Model):
    """Primary stDGRN model with directed decoding, PU loss, auxiliary decoders, and gate regularization."""

    def __init__(self, placeholders, input_dim, size_gene, latent_factor_num,
                 fusion_method='hierarchical', score_function='bilinear',
                 learning_rate=0.001, weight_decay=1e-4,
                 hidden1=200, dropout=0.3,
                 pos_weight=1.0,
                 aux_weight=0.2, gate_anti_collapse_weight=0.05,
                 **kwargs):
        super().__init__()
        self.inputs = placeholders['features']
        self.placeholders = placeholders
        self.size_gene = size_gene
        self.input_dim = input_dim
        self.latent_factor_num = latent_factor_num
        self.fusion_method = fusion_method
        self.score_function = score_function
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.hidden1 = hidden1
        self.dropout = dropout
        self.pos_weight = pos_weight
        self.aux_weight = aux_weight
        self.gate_anti_collapse_weight = gate_anti_collapse_weight

        self.optimizer = tf.train.AdamOptimizer(learning_rate=self.learning_rate)
        self.build()

    def _build(self):
        self.encoder = DualBranchEncoder(
            input_dim=self.input_dim,
            hidden1=self.hidden1,
            hidden2=self.latent_factor_num,
            placeholders=self.placeholders,
            num_heads1=4, num_heads2=4,
            fusion_method=self.fusion_method,
            dropout=self.dropout)
        self.layers.append(self.encoder)

        self.layers.append(DirectionalDecoder(
            size_gene=self.size_gene,
            latent_dim=self.encoder.output_dim,
            score_function=self.score_function))

        # Auxiliary branch decoders evaluated directly on pre-fusion embeddings during training
        if self.aux_weight > 0:
            self.aux_decoder_expr = DirectionalDecoder(
                size_gene=self.size_gene,
                latent_dim=self.latent_factor_num,
                score_function=self.score_function,
                name='aux_decoder_expr')
            self.aux_decoder_sp = DirectionalDecoder(
                size_gene=self.size_gene,
                latent_dim=self.latent_factor_num,
                score_function=self.score_function,
                name='aux_decoder_sp')

    def _loss(self):
        self.loss = _l2_regularization(self.name, self.weight_decay)

        self.main_loss = masked_loss_pu(
            self.outputs,
            self.placeholders['labels'],
            self.placeholders['labels_mask'],
            self.placeholders['negative_mask'],
            self.placeholders['sample_weights'],
            pos_weight=self.pos_weight)
        self.loss += self.main_loss

        if self.aux_weight > 0:
            aux_logits_expr = self.aux_decoder_expr(self.encoder.z_expr)
            aux_logits_sp = self.aux_decoder_sp(self.encoder.z_sp)

            self.aux_loss_expr = masked_loss_pu(
                aux_logits_expr,
                self.placeholders['labels'],
                self.placeholders['labels_mask'],
                self.placeholders['negative_mask'],
                self.placeholders['sample_weights'],
                pos_weight=self.pos_weight)
            self.aux_loss_sp = masked_loss_pu(
                aux_logits_sp,
                self.placeholders['labels'],
                self.placeholders['labels_mask'],
                self.placeholders['negative_mask'],
                self.placeholders['sample_weights'],
                pos_weight=self.pos_weight)

            self.loss += self.aux_weight * (self.aux_loss_expr + self.aux_loss_sp)

        if self.gate_anti_collapse_weight > 0:
            gate_tensor = self._get_gate_tensor()
            if gate_tensor is not None:
                self.gate_mean = tf.reduce_mean(gate_tensor)
                self.gate_penalty = tf.reduce_mean(tf.square(gate_tensor - 0.5))
                self.loss += self.gate_anti_collapse_weight * self.gate_penalty

    def _get_gate_tensor(self):
        """Return the fusion gate tensor if present."""
        fusion = self.encoder.fusion
        if fusion is None:
            return None
        if hasattr(fusion, 'gate'):
            return fusion.gate
        if hasattr(fusion, 'gate_fusion') and hasattr(fusion.gate_fusion, 'gate'):
            return fusion.gate_fusion.gate
        return None

    def _accuracy(self):
        self.accuracy = masked_accuracy(
            self.outputs,
            self.placeholders['labels'],
            self.placeholders['labels_mask'],
            self.placeholders['negative_mask'])


class DeepRIG_Directed(Model):
    """Directed dual-branch model without PU learning."""

    def __init__(self, placeholders, input_dim, size_gene, latent_factor_num,
                 fusion_method='hierarchical', score_function='bilinear',
                 learning_rate=0.001, weight_decay=1e-4,
                 hidden1=200, dropout=0.3,
                 pos_weight=10.0, **kwargs):
        super().__init__()
        self.inputs = placeholders['features']
        self.placeholders = placeholders
        self.size_gene = size_gene
        self.input_dim = input_dim
        self.latent_factor_num = latent_factor_num
        self.fusion_method = fusion_method
        self.score_function = score_function
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.hidden1 = hidden1
        self.dropout = dropout
        self.pos_weight = pos_weight

        self.optimizer = tf.train.AdamOptimizer(learning_rate=self.learning_rate)
        self.build()

    def _build(self):
        encoder = DualBranchEncoder(
            input_dim=self.input_dim,
            hidden1=self.hidden1,
            hidden2=self.latent_factor_num,
            placeholders=self.placeholders,
            fusion_method=self.fusion_method,
            dropout=self.dropout)
        self.layers.append(encoder)
        self.layers.append(DirectionalDecoder(
            size_gene=self.size_gene,
            latent_dim=encoder.output_dim,
            score_function=self.score_function))

    def _loss(self):
        self.loss = _l2_regularization(self.name, self.weight_decay)
        self.loss += masked_loss(
            self.outputs,
            self.placeholders['labels'],
            self.placeholders['labels_mask'],
            self.placeholders['negative_mask'],
            pos_weight=self.pos_weight)

    def _accuracy(self):
        self.accuracy = masked_accuracy(
            self.outputs,
            self.placeholders['labels'],
            self.placeholders['labels_mask'],
            self.placeholders['negative_mask'])


class DeepRIG(Model):
    """Symmetric-decoder baseline variant without PU learning."""

    def __init__(self, placeholders, input_dim, size_gene, latent_factor_num,
                 learning_rate=0.001, weight_decay=1e-4,
                 hidden1=200, dropout=0.3,
                 pos_weight=10.0, **kwargs):
        super().__init__()
        self.inputs = placeholders['features']
        self.placeholders = placeholders
        self.size_gene = size_gene
        self.input_dim = input_dim
        self.latent_factor_num = latent_factor_num
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.hidden1 = hidden1
        self.dropout = dropout
        self.pos_weight = pos_weight

        self.optimizer = tf.train.AdamOptimizer(learning_rate=self.learning_rate)
        self.build()

    def _build(self):
        encoder = DualBranchEncoder(
            input_dim=self.input_dim,
            hidden1=self.hidden1,
            hidden2=self.latent_factor_num,
            placeholders=self.placeholders,
            fusion_method='concat',
            dropout=self.dropout)
        self.layers.append(encoder)
        self.layers.append(Decoder(
            size_gene=self.size_gene,
            latent_dim=encoder.output_dim))

    def _loss(self):
        self.loss = _l2_regularization(self.name, self.weight_decay)
        self.loss += masked_loss(
            self.outputs,
            self.placeholders['labels'],
            self.placeholders['labels_mask'],
            self.placeholders['negative_mask'],
            pos_weight=self.pos_weight)

    def _accuracy(self):
        self.accuracy = masked_accuracy(
            self.outputs,
            self.placeholders['labels'],
            self.placeholders['labels_mask'],
            self.placeholders['negative_mask'])


_MODEL_REGISTRY = {
    'DeepRIG': DeepRIG,
    'DeepRIG_Directed': DeepRIG_Directed,
    'DeepRIG_Directed_PU': DeepRIG_Directed_PU,
}


def get_model(model_name, placeholders, input_dim, size_gene, latent_factor_num,
              use_pu_learning=False, **kwargs):
    """Instantiate a registered stDGRN model variant."""
    if use_pu_learning and model_name == 'DeepRIG_Directed':
        print("[INFO] Upgrading to PU-learning directed stDGRN model")
        model_name = 'DeepRIG_Directed_PU'

    if model_name not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name}. Available: {list(_MODEL_REGISTRY)}")

    kwargs.pop('use_pu_learning', None)
    kwargs.pop('ratio', None)

    return _MODEL_REGISTRY[model_name](
        placeholders=placeholders,
        input_dim=input_dim,
        size_gene=size_gene,
        latent_factor_num=latent_factor_num,
        **kwargs)
