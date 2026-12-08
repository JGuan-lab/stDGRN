"""Weight initializers for stDGRN."""

import tensorflow.compat.v1 as tf
import numpy as np
import scipy.sparse as sp


def glorot(shape, name=None):
    """Glorot/Xavier uniform initializer."""
    init_range = np.sqrt(6.0 / (shape[0] + shape[1]))
    initial = tf.random_uniform(shape, minval=-init_range, maxval=init_range, dtype=tf.float32)
    return tf.Variable(initial, name=name)


def he_normal(shape, name=None):
    """He normal initializer."""
    stddev = np.sqrt(2.0 / shape[0])
    initial = tf.random_normal(shape, stddev=stddev, dtype=tf.float32)
    return tf.Variable(initial, name=name)


def zeros(shape, name=None):
    return tf.Variable(tf.zeros(shape, dtype=tf.float32), name=name)


def ones(shape, name=None):
    return tf.Variable(tf.ones(shape, dtype=tf.float32), name=name)
