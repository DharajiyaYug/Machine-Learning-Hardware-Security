import numpy as np
import time as tm

# ============================================================
# 1. APUF forward model (provided)
# ============================================================
def get_APUF_model(p, q, r, s):
    p = np.maximum(p, 0)
    q = np.maximum(q, 0)
    r = np.maximum(r, 0)
    s = np.maximum(s, 0)
    d = p - q
    c = r - s
    alpha = (d + c) / 2
    beta  = (d - c) / 2
    w = np.zeros((len(alpha) + 1,))
    w[:-1] += alpha
    w[1:] += beta
    return w

def get_XOR_APUF_model(a, b, c, d, p, q, r, s):
    return np.kron(get_APUF_model(a, b, c, d),
                   get_APUF_model(p, q, r, s))


# ============================================================
# 2. Build A-matrix for arbiter PUF (deterministic, sparse)
# ============================================================
def build_A():
    A = np.zeros((33, 256))
    for i in range(33):
        if i > 0:
            A[i, 8 * (i - 1) : 8 * (i - 1) + 8] = 1.0
    return A

A = build_A()
A_pinv = np.linalg.pinv(A)  # precompute for speed


# ============================================================
# 3. Main inversion function required by assignment
# ============================================================
def my_decode(model1089):

    # reshape 1089 → 33×33
    M = model1089.reshape(33, 33)

    # ultra-fast de-Kronecker
    # Fix w1[0] = 1, so w2 = first row M[0,:]
    w2 = M[0, :].copy()

    # Compute w1 using first column
    if w2[0] == 0:
        w2[0] = 1e-12  # avoid divide-by-zero
    w1 = M[:, 0] / w2[0]

    # Solve A d = w using pseudo-inverse
    d1 = A_pinv @ w1   # 256 delays
    d2 = A_pinv @ w2   # 256 delays

    # non-negativity
    d1 = np.maximum(d1, 0)
    d2 = np.maximum(d2, 0)

    # Split into 4×32 chunks each
    a = d1[0:32]
    b = d1[32:64]
    c = d1[64:96]
    d = d1[96:128]

    p = d2[0:32]
    q = d2[32:64]
    r = d2[64:96]
    s = d2[96:128]

    return a, b, c, d, p, q, r, s



# ============================================================
# 4. Evaluation loop (as in assignment)
# ============================================================
if __name__ == "__main__":
    print("Loading secret models...")
    W = np.loadtxt("dummy/secret_mod.txt")
    (n_models, dims) = W.shape

    n_trials = 5
    t_decode = 0.0
    m_dist = 0.0

    print("Running evaluation...")

    for t in range(n_trials):
        for itr in range(n_models):

            w = W[itr, :]

            tic = tm.perf_counter()
            a_hat, b_hat, c_hat, d_hat, p_hat, q_hat, r_hat, s_hat = my_decode(w)
            toc = tm.perf_counter()

            t_decode += (toc - tic)

            # Reconstruct model
            w_hat = get_XOR_APUF_model(a_hat, b_hat, c_hat, d_hat,
                                       p_hat, q_hat, r_hat, s_hat)

            # Euclidean distance
            m_dist += np.linalg.norm(w - w_hat)

    # averages
    t_decode /= (n_trials * n_models)
    m_dist  /= (n_trials * n_models)

    print("\n======================== RESULTS ========================")
    print(f"Average decode time (sec):   {t_decode:.6f}")
    print(f"Average model distance:      {m_dist:.6f}")
    print("=========================================================\n")
