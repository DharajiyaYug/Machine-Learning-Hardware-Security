import numpy as np
import time as tm
from sklearn.kernel_ridge import KernelRidge


# ============================================================
# 1. My Proposed Kernel (Q1)
# ============================================================
# Kernel:    K((x,z),(x',z')) = x x' · (z^T z' + c)^d + 1
#
# Final chosen hyperparameters:
#       d = 2
#       c = 0.1
#
# This must be BLISTERING FAST → NO LOOPS.
# ============================================================

def my_kernel(X1, Z1, X2, Z2, d=2, c=0.1):
    """
    Compute Gram matrix K̃(X1,Z1 ; X2,Z2)
    X1 : (n1, 1)
    Z1 : (n1, 2)
    X2 : (n2, 1)
    Z2 : (n2, 2)
    Returns:
        G : (n1, n2) Gram matrix
    """

    # (n1×1) @ (1×n2) → (n1×n2)
    XX = X1 @ X2.T

    # (n1×2) @ (2×n2) → (n1×n2)
    G = Z1 @ Z2.T

    # polynomial kernel part
    K_poly = (G + c)**d

    # final kernel
    return XX * K_poly + 1.0



# ============================================================
# 2. Load SECRET dataset
# ============================================================

def load_secret():
    n_train = 4000
    n_test = 1000

    x_train = np.loadtxt("dummy/secret_x_trn.txt").reshape((n_train,1))
    x_test  = np.loadtxt("dummy/secret_x_tst.txt").reshape((n_test,1))

    Z_train = np.loadtxt("dummy/secret_Z_trn.txt")
    Z_test  = np.loadtxt("dummy/secret_Z_tst.txt")

    y_train = np.loadtxt("dummy/secret_y_trn.txt").reshape((n_train,1))
    y_test  = np.loadtxt("dummy/secret_y_tst.txt").reshape((n_test,1))

    return (x_train, Z_train, y_train, x_test, Z_test, y_test)



# ============================================================
# 3. EVALUATION LOOP (exact same structure as grader)
# ============================================================

def evaluate():
    x_train, Z_train, y_train, x_test, Z_test, y_test = load_secret()
    n_trials = 5

    t_kernel = 0.0
    t_train  = 0.0
    R_score  = 0.0

    model = KernelRidge(alpha=1e-4, kernel="precomputed")

    print("Running evaluation across 5 trials...")

    for t in range(n_trials):

        # -------------------------------
        # Compute train & test Gram matrices
        # -------------------------------
        tic = tm.perf_counter()
        G_train = my_kernel(x_train, Z_train, x_train, Z_train)
        G_test  = my_kernel(x_test,  Z_test,  x_train, Z_train)
        toc = tm.perf_counter()

        t_kernel += (toc - tic)

        # -------------------------------
        # Train kernel ridge
        # -------------------------------
        tic = tm.perf_counter()
        model.fit(G_train, y_train)
        toc = tm.perf_counter()

        t_train += (toc - tic)

        # -------------------------------
        # Compute R2 score
        # -------------------------------
        R_score += model.score(G_test, y_test)


    # Averages
    t_kernel /= n_trials
    t_train  /= n_trials
    R_score  /= n_trials

    print("\n================ RESULTS (Q1) ================")
    print(f"Avg kernel compute time :  {t_kernel:.6f} sec")
    print(f"Avg KRR training time   :  {t_train:.6f} sec")
    print(f"Avg R² score            :  {R_score:.6f}")
    print("================================================\n")



# ============================================================
# 4. Main
# ============================================================

if __name__ == "__main__":
    evaluate()
