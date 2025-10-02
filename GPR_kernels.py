"""
This document will contain different kernels and their approximation using several methods.
We will start with the exponential squared gaussian kernel and then we will implement 
the approxmation using fourier features, also a Hilbert space approximation and a new approximation
we are propossing based on Gauss Hermite quadrature.
"""

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from numpy.polynomial.legendre import leggauss
from scipy.special import erf
import scipy

def gaussian_kernel( X1, X2, alpha, scale):
    """ 
    returns the NxM kernel matrix between the two sets of input X1 and X2 
    
    arguments:
    X1    -- NxD matrix
    X2    -- MxD matrix
    alpha -- scalar 
    scale -- scalar
    
    returns NxM matrix    
    """

    d2 = np.sum((X1[:,None,:]-X2[None,:,:])**2, axis=-1)
    K = alpha*np.exp(-0.5*d2/scale**2)
    #K = alpha*(1+(d2/(scale**2)))**(-1)
    #K = alpha * (1 + np.sqrt(3*d2)/scale) * np.exp(-np.sqrt(3*d2)/scale)

    return K

def spectral_density(t, alpha, scale):
    """
    Evaluates the spectral density of the exponential kernel ar the point t.
    """
    ## Spectral density of the Gaussian Kernel
    s = alpha * np.sqrt(2*np.pi*scale**2) * np.exp(-0.5*(scale*t)**2)
    #s = scale * np.exp(-(scale*t))
    ## mattern 3/2 spectral density
    #s = alpha* (4*3**(3/2)/scale**3) * (3/scale**2 + t**2)**(-2)
    return s

def LG_approximation(X1, X2, alpha, scale, M, samples):
    """ 
    returns the NxM kernel matrix between the two sets of input X1 and X2 
    
    arguments:
    X1    -- NxD matrix
    X2    -- MxD matrix

    returns NxM matrix    
    """

    d = np.sum((X1[:,None,:]-X2[None,:,:]), axis=-1)

    k = 0
    for sr in samples:
        Knew =  np.cos(2*np.pi*sr*d)
        k = Knew + k
    K =  k * alpha/M
    return K

## This is the eigenfunction used in this example, but a different set can be proposed
def sine_eigenfunc(x, lam_j, L):
    """
    returns the eigenfunction j evaluated ax the point x.
    """
    return np.sin((lam_j)*(x+L))/(np.sqrt(L))

def Hilbert_space_approximation(X1, X2, alpha, scale, M, L):
    """ 
    returns the NxM kernel matrix between the two sets of input X1 and X2 
    
    arguments:
    X1    -- NxD matrix
    X2    -- MxD matrix

    returns NxM matrix    
    """

    k = 0
    for j in range(M):

        lam_j = np.pi*(j+1)/(2*L)
        Phi_x1 = sine_eigenfunc(X1,lam_j,L)
        Phi_x2 = sine_eigenfunc(X2,lam_j,L)
        s_j = spectral_density(lam_j, alpha, scale)

        k = s_j * Phi_x1 * Phi_x2.T + k
    
    return k

## Gauss Hermite approximation of the kernel
def Gauss_Hermite_approximation(X1, X2, alpha, scale, order):
    """
    returns the NxM kernel matrix between the two sets of input X1 and X2 
    
    arguments:
    X1    -- NxD matrix
    X2    -- MxD matrix
    alpha -- scalar 
    scale -- scalar
    order -- scalar

    returns NxM matrix    
    """
    unit_sigma_points, hermite_weights = scipy.special.roots_hermite(order)  # 1D points
    hermite_weights = hermite_weights / hermite_weights.sum()

    d = np.sum((X1[:,None,:]-X2[None,:,:]), axis=-1)
    k = 0

    idx = np.where(unit_sigma_points>=0)
    xi_nodes, weights = unit_sigma_points[idx] * np.sqrt(2), 2 * hermite_weights[idx]
    
    if xi_nodes[0] == 0:
        weights[0] = weights[0]/2

    cos_term = np.cos(np.outer(xi_nodes, d/scale))       # (M, N)
    K = weights[:, None] * cos_term              # (M, N)
    K = K.sum(axis=0)  * alpha 
    return K
    # if order%2 == 0:
    #     positive_sigma_points = unit_sigma_points[int(order/2):]
    #     hermite_weights_positive = hermite_weights[int(order/2):]
    #     for i in range(len(positive_sigma_points)):
    #         Knew = hermite_weights_positive[i] * np.cos(positive_sigma_points[i]*d/scale)
    #         k = Knew + k
    #     K = 2 * k * alpha
    #     return K
    # else:
    #     for i in range(len(unit_sigma_points)):
    #         Knew = hermite_weights[i] * np.cos(unit_sigma_points[i]*d/scale)
    #         k = Knew + k
    #     K =  k * alpha
    #     return K
    
def Gauss_Legendre_approximation(X1, X2, alpha, scale, truncation, order):
    """
    returns the NxM kernel matrix between the two sets of input X1 and X2 
    
    arguments:
    X1    -- NxD matrix
    X2    -- MxD matrix
    alpha -- scalar 
    scale -- scalar
    order -- scalar

    returns NxM matrix    
    """
    unit_sigma_points, gl_weights = leggauss(order)

    unit_sigma_points = unit_sigma_points * truncation
    gl_weights = gl_weights * truncation

    d = np.sum((X1[:,None,:]-X2[None,:,:]), axis=-1)
    k = 0
    
    idx = np.where(unit_sigma_points>=0)
    unit_sigma_points, gl_weights = unit_sigma_points[idx], 2 * gl_weights[idx]
    if unit_sigma_points[0] == 0:
        gl_weights[0] = gl_weights[0]/2
    phi = probability_density(unit_sigma_points)                  # (M,)
    cos_term = np.cos(np.outer(unit_sigma_points/scale, d))       # (M, N)
    K = (gl_weights * phi)[:, None] * cos_term              # (M,N)
    K = K.sum(axis=0) *  alpha / np.sqrt(2*np.pi)
    return K


def k_Qmu_vector(r, domain, alpha_q, scale_q):
    """
    K_mu verctor for the kernel variable k_mu evaluated at each of the points in Xi_nodes.
    This corresponds to the integral of one variable of the covariance funciton.
    """
    a = domain[0]
    b = domain[1]

    k_Qmu = np.sqrt(np.pi/2)* alpha_q * scale_q * (erf(( r - a )/(np.sqrt(2)*scale_q)) - erf(( r - b )/(np.sqrt(2)*scale_q)))
    
    return k_Qmu
def mu_k_Qmu(domain, alpha_q, scale_q):
    """
    returns the mean of the kernel variable k_mu integrating the free variable.
    """
    a = domain[0]
    b = domain[1]
    return 2*alpha_q * scale_q * (scale_q * (np.exp(-0.5*(a-b)**2/scale_q**2) - 1) + np.sqrt(np.pi/2)*(a-b) * erf((a-b)/(scale_q*np.sqrt(2))))
    
def gaussian_kernel_quadrature(Xi_1, Xi_2, alpha_q, scale_q):
    """ 
    returns the NxM kernel matrix between the two sets of input X1 and X2 
    This is the kernel used for the Bayessian quadrature that approximated the GPR kernel.
    
    arguments:
    X1    -- NxD matrix
    X2    -- MxD matrix
    alpha -- scalar 
    scale -- scalar
    
    returns NxM matrix    
    """
    d2 = np.sum((Xi_1[:,None,:]-Xi_2[None,:,:])**2, axis=-1)
    K_q = alpha_q*np.exp(-0.5*d2/scale_q**2)
    return K_q

def quadrature_weights(domain, xi_nodes, alpha_q, scale_q, nodes_type="gamma"):

    """
    returns the quadrature weights of to approximate the kernel using Bayesian quadrature.
    """
    kernel_q = gaussian_kernel_quadrature

    jitter = 1e-6
    
    #print("domain: ", domain)
    k_mu = k_Qmu_vector(xi_nodes, domain, alpha_q, scale_q)
    #print("k_mu: ", k_mu)
    K = kernel_q(xi_nodes,xi_nodes, alpha_q, scale_q) + jitter*np.identity(len(xi_nodes))
    #print("K: ", K)
    weights = k_mu.T @ np.linalg.inv(K) 
    return weights

def probability_density(omega):
    """
    Probability function independet of the kernel scale parameter for the squared exponential kernel.
    Following the truncation notation at Li2024.
    """
    p = np.exp(-0.5*(omega)**2)
    
    return p

    
def BQ_approximation(X1, X2, alpha, scale, gamma, scale_q, M, node_type="gamma"):
    """ 
    Returns the NxM kernel matrix between X1 and X2 using Bayesian Quadrature.
    
    Arguments:
    X1        -- NxD array
    X2        -- MxD array
    alpha     -- scalar
    scale     -- scalar
    gamma     -- truncation parameter
    M         -- number of quadrature nodes
    node_type -- type of quadrature nodes: "gamma", "equidistant", "gauss"
    
    Returns:
    K -- NxM kernel matrix
    """
    
    alpha_q = spectral_density(0, alpha, scale) * 2
    scale_q = scale_q
    d = np.sum((X1[:, None, :] - X2[None, :, :]), axis=-1)
    
    # Initialize kernel
    k = 0
    M = 2*M
    # --- Choose nodes and weights based on node_type ---
    if node_type == "gamma":

        ## M nodes at xk = pi*cos(2k+1*pi/(2M)), k=0,...,M-1 take the first half
        domain = [-np.pi, np.pi]
        xi_nodes = np.pi * np.cos((2*np.arange(M)[::-1] +1)*np.pi/(2*M))
        weights = quadrature_weights(domain, xi_nodes[:,None], alpha_q, scale_q, nodes_type = node_type).flatten()
        ## take the nodes greater than 0
        xi_nodes = np.round(xi_nodes, 14)
        idx = np.where(xi_nodes>=0)
        xi_nodes, weights = xi_nodes[idx], 2 * weights[idx]
        if xi_nodes[0] <= 1e-13:
            weights[0] = weights[0]/2
            xi_nodes[0] = 0.0

        phi = gamma * probability_density(gamma * xi_nodes)   # shape (M,)
        cos_term = np.cos(np.outer(gamma * xi_nodes / scale, d))  # shape (M, N)
        K = (weights * phi)[:, None] * cos_term
        K = K.sum(axis=0) * alpha / np.sqrt(2*np.pi)

    elif node_type == "equidistant":
        # Following truncation using equidistant grid in a bounded domain.
        eps = 1e-6
        g = np.sqrt(abs(2*np.log(eps/(alpha*scale*np.sqrt(2*np.pi)))/scale**2))
        g = 12
        domain = [-g, g]

        # spaced grid nodes
        xi_nodes = np.linspace(domain[0], domain[1], M)
        weights = quadrature_weights(domain, xi_nodes[:,None], alpha_q, scale_q, nodes_type = node_type).flatten()

        idx = np.where(xi_nodes>=0)
        xi_nodes, weights = xi_nodes[idx], 2*weights[idx]
        if xi_nodes[0] == 0:
            weights[0] = weights[0]/2
        phi = probability_density(xi_nodes)          # shape (M,)
        cos_term = np.cos(np.outer(xi_nodes, d/scale))  # shape (M, N)
        Knew = (weights * phi)[:, None] * cos_term      # shape (M, N)
        k = Knew.sum(axis=0)     
        K = k * alpha /np.sqrt(2*np.pi)

    elif node_type == "gh":
        #nodes, _ = hermegauss(M)
        nodes, _ = scipy.special.roots_hermite(M)
        xi_nodes = nodes * np.sqrt(2)
        domain = [-np.inf, np.inf]
        weights = quadrature_weights(domain, xi_nodes[:,None], alpha_q, scale_q, nodes_type = node_type).flatten()
        idx = np.where(xi_nodes>=0)
        xi_nodes, weights =  xi_nodes[idx], 2 * weights[idx]
        if xi_nodes[0] == 0:
            weights[0] = weights[0]/2
        phi = probability_density(xi_nodes)                  # (M,)
        cos_term = np.cos(np.outer(xi_nodes/scale, d))       # (M, N)
        K = (weights * phi)[:, None] * cos_term              # (M, N)
        K = K.sum(axis=0) *  alpha / np.sqrt(2*np.pi)

    elif node_type == "gl":
        nodes, glw = leggauss(M)
        truncation = 8
        xi_nodes = nodes * truncation
        domain = [-np.inf, np.inf]
        weights = quadrature_weights(domain, xi_nodes[:,None], alpha_q, scale_q, nodes_type = node_type).flatten()
        idx = np.where(xi_nodes>=0)
        xi_nodes, weights = xi_nodes[idx], 2 * weights[idx]
        if xi_nodes[0] == 0:
            weights[0] = weights[0]/2
        phi = probability_density(xi_nodes)                  # (M,)

        cos_term = np.cos(np.outer(xi_nodes/scale, d))       # (M, N)
        K = (weights * phi)[:, None] * cos_term              # (M,N)
        K = K.sum(axis=0) *  alpha / np.sqrt(2*np.pi)

    else:
        raise ValueError("node_type must be 'gamma', 'equidistant', 'gh', or 'gl'")
    var = mu_k_Qmu(domain, alpha_q, scale_q)
    print("var: ", var)
    print("weights shape: ", weights.shape)
    k_Qmu_vector(xi_nodes, domain, alpha_q, scale_q)
    print("k_Qmu_vector shape: ", k_Qmu_vector(xi_nodes, domain, alpha_q, scale_q).shape)
    Covar_k = var - weights@ k_Qmu_vector(xi_nodes, domain, alpha_q, scale_q)
    return K, Covar_k

import numpy as np
from scipy.special import kv, gamma

def matern_kernel(X1, X2, alpha, scale, nu):
    """ 
    Returns the NxM Matérn kernel matrix between two sets of inputs.
    
    Arguments:
    X1    -- NxD matrix
    X2    -- MxD matrix
    alpha -- scalar amplitude
    scale -- lengthscale (ℓ)
    nu    -- smoothness parameter (e.g. 0.5, 1.5, 2.5, …)

    Returns:
    K -- NxM kernel matrix
    """
    # pairwise Euclidean distances
    d = np.sqrt(np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=-1))
    
    if nu == 0.5:
        # Exponential kernel
        K = alpha * np.exp(-d / scale)
    elif nu == 1.5:
        sqrt3 = np.sqrt(3)
        K = alpha * (1 + sqrt3 * d / scale) * np.exp(-sqrt3 * d / scale)
    elif nu == 2.5:
        sqrt5 = np.sqrt(5)
        K = alpha * (1 + sqrt5 * d / scale + 5 * d**2 / (3 * scale**2)) * np.exp(-sqrt5 * d / scale)
    else:
        # General Matérn (uses Bessel Kν)
        d = d + 1e-12  # avoid division by zero
        factor = np.sqrt(2 * nu) * d / scale
        K = alpha * (2**(1-nu) / gamma(nu)) * (factor**nu) * kv(nu, factor)
    
    return K

import numpy as np
from scipy.special import gamma

def matern_spectral_density_1d(omega, alpha, scale, nu):
    """
    Spectral density of the Matérn kernel in 1D.

    Arguments:
    omega -- 1D array of frequencies
    alpha -- kernel variance amplitude
    scale -- lengthscale (ℓ)
    nu    -- smoothness parameter

    Returns:
    S(omega) -- spectral density evaluated at omega (same shape as omega)
    """
    omega = np.asarray(omega).ravel()
    
    coeff = alpha * (2 * np.sqrt(np.pi) * gamma(nu + 0.5) * (2*nu)**nu) \
                  / (gamma(nu) * scale**(2*nu))
    
    S = coeff * ( (2*nu)/(scale**2) + omega**2 )**(-(nu + 0.5))
    return S

