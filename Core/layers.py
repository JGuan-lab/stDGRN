"""Neural network layers for stDGRN."""

import tensorflow.compat.v1 as tf
import numpy as np
from Core.inits import glorot, zeros

_LAYER_UIDS = {}


def get_layer_uid(layer_name=''):
    if layer_name not in _LAYER_UIDS:
        _LAYER_UIDS[layer_name] = 1
        return 1
    _LAYER_UIDS[layer_name] += 1
    return _LAYER_UIDS[layer_name]


def reset_layer_uids():
    global _LAYER_UIDS
    _LAYER_UIDS = {}


def dot(x, y, sparse=False):
    x = tf.cast(x, tf.float32)
    y = tf.cast(y, tf.float32)
    if sparse:
        return tf.sparse_tensor_dense_matmul(x, y)
    return tf.matmul(x, y)


def tf1_dropout(x, rate):
    """TensorFlow 1.x compatible dropout."""
    if rate <= 0.0:
        return x
    if rate >= 1.0:
        return tf.zeros_like(x)
    return tf.nn.dropout(x, keep_prob=1.0 - rate)


class Layer:
    """Base layer class."""

    def __init__(self, **kwargs):
        name = kwargs.get('name')
        if not name:
            name = self.__class__.__name__.lower() + '_' + str(
                get_layer_uid(self.__class__.__name__.lower()))
        self.name = name
        self.vars = {}

    def _call(self, inputs):
        return inputs

    def __call__(self, inputs):
        with tf.name_scope(self.name):
            return self._call(inputs)


class EdgeAwareGATHead(Layer):
    """Single-head graph attention layer with gated edge-weight bias."""

    def __init__(self, input_dim, output_dim, adj_key, placeholders,
                 alpha=0.2, dropout=0.0, act=tf.nn.elu,
                 use_edge_weights=True, **kwargs):
        super().__init__(**kwargs)
        self.adj = placeholders[adj_key]
        self.alpha = alpha
        self.dropout = dropout
        self.act = act
        self.use_edge_weights = use_edge_weights

        with tf.variable_scope(self.name + '_vars'):
            self.vars['W'] = glorot([input_dim, output_dim])
            self.vars['a1'] = glorot([output_dim, 1])
            self.vars['a2'] = glorot([output_dim, 1])
            if use_edge_weights:
                self.vars['edge_proj'] = tf.Variable(
                    tf.ones([1], dtype=tf.float32) * 0.5, name='edge_proj')
                self.vars['edge_gate'] = tf.Variable(
                    tf.zeros([1], dtype=tf.float32), name='edge_gate')

    def _call(self, inputs):
        h = dot(inputs, self.vars['W'])

        f1 = dot(h, self.vars['a1'])
        f2 = dot(h, self.vars['a2'])
        e = tf.nn.leaky_relu(f1 + tf.transpose(f2), alpha=self.alpha)

        if self.use_edge_weights:
            edge_signal = tf.tanh(self.vars['edge_proj'] * self.adj)
            gate = tf.sigmoid(self.vars['edge_gate'])
            e = e + gate * edge_signal

        zero_mask = tf.equal(self.adj, 0.0)
        e = tf.where(zero_mask, tf.fill(tf.shape(e), -1e9), e)

        att = tf.nn.softmax(e, axis=1)
        att = tf1_dropout(att, self.dropout)
        return self.act(dot(att, h))


class SignedEdgeGATHead(Layer):
    """Dual-channel GAT head separating positive and negative edge neighborhoods."""

    def __init__(self, input_dim, output_dim, adj_key, placeholders,
                 alpha=0.2, dropout=0.0, act=tf.nn.elu,
                 use_edge_weights=True, edge_weight_scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.adj = placeholders[adj_key]
        self.alpha = alpha
        self.dropout = dropout
        self.act = act

        with tf.variable_scope(self.name + '_vars'):
            self.vars['W'] = glorot([input_dim, output_dim])
            self.vars['a1_pos'] = glorot([output_dim, 1])
            self.vars['a2_pos'] = glorot([output_dim, 1])
            self.vars['a1_neg'] = glorot([output_dim, 1])
            self.vars['a2_neg'] = glorot([output_dim, 1])
            self.vars['W_fuse'] = glorot([output_dim * 2, output_dim])
            self.vars['b_fuse'] = zeros([output_dim])

    def _channel_attention(self, h, a1, a2, adj_channel):
        """Compute attention over a single edge-sign channel, zeroing isolated nodes."""
        f1 = dot(h, a1)
        f2 = dot(h, a2)
        e = tf.nn.leaky_relu(f1 + tf.transpose(f2), alpha=self.alpha)

        zero_mask = tf.equal(adj_channel, 0.0)
        e = tf.where(zero_mask, tf.fill(tf.shape(e), -1e9), e)
        att = tf.nn.softmax(e, axis=1)
        att = tf1_dropout(att, self.dropout)
        out = dot(att, h)

        has_edge = tf.reduce_any(tf.not_equal(adj_channel, 0.0), axis=1, keepdims=True)
        has_edge = tf.cast(has_edge, tf.float32)
        return out * has_edge

    def _call(self, inputs):
        h = dot(inputs, self.vars['W'])

        adj_pos = tf.nn.relu(self.adj)
        adj_neg = tf.nn.relu(-self.adj)

        h_pos = self._channel_attention(h, self.vars['a1_pos'], self.vars['a2_pos'], adj_pos)
        h_neg = self._channel_attention(h, self.vars['a1_neg'], self.vars['a2_neg'], adj_neg)

        h_concat = tf.concat([h_pos, h_neg], axis=1)
        h_fused = dot(h_concat, self.vars['W_fuse']) + self.vars['b_fuse']
        return self.act(h_fused)


class MultiHeadGAT(Layer):
    """Multi-head GAT layer supporting concatenation or averaging across heads."""

    def __init__(self, input_dim, output_dim, adj_key, placeholders,
                 num_heads=4, reduction='concat', alpha=0.2, dropout=0.3,
                 act=tf.nn.elu, use_signed_edges=False,
                 use_edge_weights=True, edge_weight_scale=1.0, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.reduction = reduction

        if reduction == 'concat':
            if output_dim % num_heads != 0:
                print(f"  [WARN] output_dim={output_dim} not divisible by "
                      f"num_heads={num_heads}, falling back to mean reduction")
                reduction = 'mean'
                self.reduction = 'mean'

        head_dim = output_dim // num_heads if reduction == 'concat' else output_dim
        HeadClass = SignedEdgeGATHead if use_signed_edges else EdgeAwareGATHead

        self.heads = [
            HeadClass(input_dim, head_dim, adj_key, placeholders,
                      alpha=alpha, dropout=dropout, act=act,
                      use_edge_weights=use_edge_weights,
                      name=f'{self.name}_head_{i}')
            for i in range(num_heads)
        ]

    def _call(self, inputs):
        outs = [head(inputs) for head in self.heads]
        if self.reduction == 'concat':
            return tf.concat(outs, axis=1)
        return tf.add_n(outs) / float(self.num_heads)


class GatedFusion(Layer):
    """Element-wise gated fusion layer with exposed gate tensor for regularization."""

    def __init__(self, input_dim, output_dim, gate_bias_init=-0.2, **kwargs):
        super().__init__(**kwargs)
        with tf.variable_scope(self.name + '_vars'):
            self.vars['W_gate'] = glorot([input_dim * 2, input_dim])
            self.vars['b_gate'] = tf.Variable(
                tf.constant(gate_bias_init, dtype=tf.float32, shape=[input_dim]),
                name='b_gate')
            self.vars['W_out'] = glorot([input_dim, output_dim])
            self.vars['b_out'] = zeros([output_dim])

    def _call(self, inputs):
        z_expr, z_sp = inputs
        self.gate = tf.sigmoid(dot(tf.concat([z_expr, z_sp], 1),
                                   self.vars['W_gate']) + self.vars['b_gate'])
        z_fused = self.gate * z_expr + (1 - self.gate) * z_sp
        return tf.nn.elu(dot(z_fused, self.vars['W_out']) + self.vars['b_out'])


class CrossModalAttention(Layer):
    """Bidirectional multi-head cross-modal attention between expression and spatial embeddings."""

    def __init__(self, input_dim, output_dim, num_heads=4, dropout=0.1, **kwargs):
        super().__init__(**kwargs)
        self.num_heads = num_heads
        self.head_dim = output_dim // num_heads
        self.dropout = dropout
        self.scale = tf.sqrt(tf.cast(self.head_dim, tf.float32))

        with tf.variable_scope(self.name + '_vars'):
            for prefix in ('expr', 'sp'):
                self.vars[f'W_q_{prefix}'] = glorot([input_dim, output_dim])
                self.vars[f'W_k_{prefix}'] = glorot([input_dim, output_dim])
                self.vars[f'W_v_{prefix}'] = glorot([input_dim, output_dim])
            self.vars['W_out'] = glorot([output_dim * 2, output_dim])
            self.vars['b_out'] = zeros([output_dim])

    def _mha(self, Q, K, V):
        N = tf.shape(Q)[0]
        Q = tf.reshape(Q, [N, self.num_heads, self.head_dim])
        K = tf.reshape(K, [N, self.num_heads, self.head_dim])
        V = tf.reshape(V, [N, self.num_heads, self.head_dim])
        scores = tf.einsum('nhd,mhd->nmh', Q, K) / self.scale
        att = tf.nn.softmax(scores, axis=1)
        att = tf1_dropout(att, self.dropout)
        out = tf.einsum('nmh,mhd->nhd', att, V)
        return tf.reshape(out, [N, self.num_heads * self.head_dim])

    def _call(self, inputs):
        z_expr, z_sp = inputs
        cross_e2s = self._mha(
            dot(z_expr, self.vars['W_q_expr']),
            dot(z_sp, self.vars['W_k_sp']),
            dot(z_sp, self.vars['W_v_sp']))
        cross_s2e = self._mha(
            dot(z_sp, self.vars['W_q_sp']),
            dot(z_expr, self.vars['W_k_expr']),
            dot(z_expr, self.vars['W_v_expr']))
        out = tf.concat([cross_e2s, cross_s2e], axis=1)
        return tf.nn.elu(dot(out, self.vars['W_out']) + self.vars['b_out'])


class HierarchicalFusion(Layer):
    """Hierarchical fusion combining bidirectional cross-modal attention with gated mean residual."""

    def __init__(self, input_dim, output_dim, num_heads=4, **kwargs):
        super().__init__(**kwargs)
        self.cross_attn = CrossModalAttention(
            input_dim, output_dim, num_heads=num_heads,
            name=f'{self.name}_cross_attn')
        self.gate_fusion = GatedFusion(
            output_dim, output_dim, name=f'{self.name}_gate')

    def _call(self, inputs):
        z_expr, z_sp = inputs
        z_cross = self.cross_attn((z_expr, z_sp))
        z_residual = (z_expr + z_sp) / 2.0
        return self.gate_fusion((z_cross, z_residual))


class DualBranchEncoder(Layer):
    """Dual-branch two-layer GAT encoder over expression and spatial association graphs."""

    def __init__(self, input_dim, hidden1, hidden2, placeholders,
                 num_heads1=4, num_heads2=4,
                 fusion_method='hierarchical',
                 alpha=0.2, dropout=0.3,
                 use_signed_expr=True, use_signed_sp=False,
                 use_edge_weights=True, **kwargs):
        super().__init__(**kwargs)
        self.fusion_method = fusion_method

        # Layer 1
        self.gat1_expr = MultiHeadGAT(
            input_dim, hidden1, 'adjacency_matrix_expr', placeholders,
            num_heads=num_heads1, reduction='concat', alpha=alpha, dropout=dropout,
            use_signed_edges=use_signed_expr, use_edge_weights=use_edge_weights,
            name=f'{self.name}_gat1_expr')

        self.gat1_sp = MultiHeadGAT(
            input_dim, hidden1, 'adjacency_matrix_sp', placeholders,
            num_heads=num_heads1, reduction='concat', alpha=alpha, dropout=dropout,
            use_signed_edges=use_signed_sp, use_edge_weights=use_edge_weights,
            name=f'{self.name}_gat1_sp')

        # Layer 2
        self.gat2_expr = MultiHeadGAT(
            hidden1, hidden2, 'adjacency_matrix_expr', placeholders,
            num_heads=num_heads2, reduction='mean', alpha=alpha, dropout=dropout,
            use_signed_edges=use_signed_expr, use_edge_weights=use_edge_weights,
            name=f'{self.name}_gat2_expr')

        self.gat2_sp = MultiHeadGAT(
            hidden1, hidden2, 'adjacency_matrix_sp', placeholders,
            num_heads=num_heads2, reduction='mean', alpha=alpha, dropout=dropout,
            use_signed_edges=use_signed_sp, use_edge_weights=use_edge_weights,
            name=f'{self.name}_gat2_sp')

        # Cross-modal fusion
        if fusion_method == 'concat':
            self.fusion = None
            self.output_dim = hidden2 * 2
        elif fusion_method == 'gated':
            self.fusion = GatedFusion(hidden2, hidden2, name=f'{self.name}_fusion')
            self.output_dim = hidden2
        elif fusion_method == 'cross_attention':
            self.fusion = CrossModalAttention(hidden2, hidden2, num_heads=4,
                                              name=f'{self.name}_fusion')
            self.output_dim = hidden2
        elif fusion_method == 'hierarchical':
            self.fusion = HierarchicalFusion(hidden2, hidden2, num_heads=4,
                                             name=f'{self.name}_fusion')
            self.output_dim = hidden2
        else:
            raise ValueError(f"Unknown fusion method: {fusion_method}")

    def _call(self, inputs):
        h1_e = self.gat1_expr(inputs)
        h2_e = self.gat2_expr(h1_e)
        h1_s = self.gat1_sp(inputs)
        h2_s = self.gat2_sp(h1_s)

        # Expose branch embeddings for auxiliary supervision
        self.z_expr = h2_e
        self.z_sp = h2_s

        if self.fusion is not None:
            return self.fusion((h2_e, h2_s))
        return tf.concat([h2_e, h2_s], axis=1)


class DirectionalDecoder(Layer):
    """Directional edge decoder with separate L2-normalized source/target projections."""

    def __init__(self, size_gene, latent_dim, score_function='bilinear', **kwargs):
        super().__init__(**kwargs)
        self.size_gene = size_gene
        self.latent_dim = latent_dim
        self.score_function = score_function

        with tf.variable_scope(self.name + '_vars'):
            self.vars['W_source'] = glorot([latent_dim, latent_dim])
            self.vars['b_source'] = zeros([latent_dim])
            self.vars['W_target'] = glorot([latent_dim, latent_dim])
            self.vars['b_target'] = zeros([latent_dim])

            if score_function == 'bilinear':
                self.vars['W_score'] = glorot([latent_dim, latent_dim])

            self.vars['temperature'] = tf.Variable(
                0.54, dtype=tf.float32, name='temperature')

    def _call(self, hidden):
        h_src = tf.nn.elu(dot(hidden, self.vars['W_source']) + self.vars['b_source'])
        h_tgt = tf.nn.elu(dot(hidden, self.vars['W_target']) + self.vars['b_target'])

        h_src = tf.nn.l2_normalize(h_src, axis=1)
        h_tgt = tf.nn.l2_normalize(h_tgt, axis=1)

        if self.score_function == 'bilinear':
            M = dot(dot(h_src, self.vars['W_score']), tf.transpose(h_tgt))
        else:
            M = dot(h_src, tf.transpose(h_tgt))

        temp = tf.nn.softplus(self.vars['temperature']) + 1e-4
        M = M / temp
        return tf.reshape(M, [-1, 1])


class AsymmetricDecoder(Layer):
    """Asymmetric bilinear decoder with L2-normalized gene embeddings."""

    def __init__(self, size_gene, latent_dim, **kwargs):
        super().__init__(**kwargs)
        with tf.variable_scope(self.name + '_vars'):
            self.vars['W'] = glorot([latent_dim, latent_dim])
            self.vars['temperature'] = tf.Variable(
                np.sqrt(float(latent_dim)), dtype=tf.float32, name='temperature')

    def _call(self, hidden):
        hidden_norm = tf.nn.l2_normalize(hidden, axis=1)
        h_t = dot(hidden_norm, self.vars['W'])
        M = dot(h_t, tf.transpose(hidden_norm))
        temp = tf.nn.softplus(self.vars['temperature']) + 1e-4
        M = M / temp
        return tf.reshape(M, [-1, 1])


class Decoder(Layer):
    """Symmetric bilinear decoder."""

    def __init__(self, size_gene, latent_dim, **kwargs):
        super().__init__(**kwargs)
        with tf.variable_scope(self.name + '_vars'):
            self.vars['W'] = glorot([latent_dim, latent_dim])

    def _call(self, hidden):
        d = tf.cast(tf.shape(hidden)[1], tf.float32)
        M = dot(dot(hidden, self.vars['W']), tf.transpose(hidden)) / tf.sqrt(d)
        return tf.reshape(M, [-1, 1])


DualBranchGAT = DualBranchEncoder
DualBranchEdgeAwareGAT = DualBranchEncoder
