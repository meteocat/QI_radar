import numpy as np

NO_ECHO = -32 # Reflectivity code (dBZ) of a non-detection. It is a label, not a measurement

def detection_aware_mean(Z, Q, w=1.0):
    ''' Quality-weighted mean of reflectivity and quality along the last axis, in which 
    non-detections (Z = -32 dBZ) never enter the average as if they were a measurement.

    A sample has echo if Z is neither -32 nor NaN. The result has echo if any sample with echo
    has Q > 0, or if all samples have Q = 0 and any of them has echo. Then:
        - With echo:    Z = sum(w*Q*Z) / sum(w*Q) and Q = sum(w*Q) / sum(w), only over samples with echo.
                        If all samples have Q = 0, Z = sum(w*Z) / sum(w) over samples with echo, and Q = 0.
        - Without echo: Z = -32 and Q = sum(w*Q) / sum(w), only over samples without echo.

    :param Z: array of reflectivity values (dBZ), with the samples to combine in the last axis
    :param Q: array of quality index values, with the same shape as Z and without NaN values
    :param w: geometric weights, broadcastable to the shape of Z (default: equal weights)

    :return: Z and Q arrays of the combined values, without the last axis
    '''

    Z, Q = np.asarray(Z, dtype=float), np.asarray(Q, dtype=float)
    w = np.broadcast_to(w, Z.shape)

    undet = Z == NO_ECHO
    echo = ~undet & ~np.isnan(Z)

    # Decide if the result has echo and select the samples that contribute to it
    all_Q0 = np.all(Q == 0, axis=-1)
    has_echo = np.any(echo & (Q > 0), axis=-1) | (all_Q0 & np.any(echo, axis=-1))
    used = np.where(has_echo[..., np.newaxis], echo, undet)

    # Reflectivity weights: quality and geometry, or only geometry if all samples have Q = 0
    w_Z = np.where(all_Q0[..., np.newaxis], w, w * Q) * used
    Z_used = np.where(used, Z, 0)

    with np.errstate(divide='ignore', invalid='ignore'):
        Z_mean = np.sum(Z_used * w_Z, axis=-1) / np.sum(w_Z, axis=-1)
        Q_mean = np.sum(w * Q * used, axis=-1) / np.sum(w * used, axis=-1)

    return np.where(has_echo, Z_mean, NO_ECHO), Q_mean
