import numpy as np
import sklearn
from sklearn.metrics.pairwise import polynomial_kernel

# You are allowed to import any submodules of sklearn e.g. metrics.pairwise to construct kernel Gram matrices
# You are not allowed to use other libraries such as scipy, keras, tensorflow etc

# SUBMIT YOUR CODE AS A SINGLE PYTHON (.PY) FILE INSIDE A ZIP ARCHIVE
# THE NAME OF THE PYTHON FILE MUST BE submit.py

# DO NOT CHANGE THE NAME OF THE METHODS my_kernel, my_decode etc BELOW
# THESE WILL BE INVOKED BY THE EVALUATION SCRIPT3. CHANGING THESE NAMES WILL CAUSE EVALUATION FAILURE

# You may define any new functions, variables, classes here

################################
# Non Editable Region Starting #
################################
def my_kernel( X1, Z1, X2, Z2 ):
################################
#  Non Editable Region Ending  #
################################
    
    d = 2
    c = 0.2
    
    XX = X1 @ X2.T

    G = Z1 @ Z2.T

    G += c
    G *= G

    G = XX * G + 1.0
	
    return G


################################
# Non Editable Region Starting #
################################
def my_decode( w ):
################################
#  Non Editable Region Ending  #
################################


    M = w.reshape(33, 33)

    w2 = M[0,:].copy()

    if w2[0] == 0:
        w2[0] == 1e-12

    w1 = M[:, 0] / w2[0]

    def decode_single_apuf(w):
        n = len(w) - 1  # 33 → 32 stages
        alpha = np.zeros(n)
        beta  = np.zeros(n)

        beta[:-1] = 0.0 
        beta[-1] = w[-1]
        
        alpha[0] = w[0]
        alpha[1:] = w[1:n]

        d = alpha + beta
        c = alpha - beta

        p = np.maximum(d , 0)
        q = np.maximum(-d,0)
        
        r = np.maximum(c,0)
        s = np.maximum(-c,0)

        return p, q, r, s

    a, b, c, d = decode_single_apuf(w1)
    p, q, r, s = decode_single_apuf(w2)

    return a, b, c, d, p, q, r, s