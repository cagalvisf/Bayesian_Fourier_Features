
from __future__ import annotations
from platform import node
from GPR_kernels import probability_density
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from numpy.polynomial.legendre import leggauss
from scipy.special import erf, roots_hermite
from scipy.linalg import cholesky, cho_solve
import scipy



import logging
from enum import Enum
from typing import Tuple, Optional



logger = logging.getLogger(__name__)

class Gaussian_kernel_GPR():

    """
    Gaussian Process Regression with a squared exponential (Gaussian/RBF) kernel.
    """

    def __init__(
        self,
        data: Tuple[np.ndarray, np.ndarray],
        sigma2: float,
        alpha: float = 1.0,
        scale: float = 1.0,
        jitter: float = 1e-10,
    ) -> None:
        """
        Initialize the GP model.

        Parameters
        ----------
        data : Tuple[np.ndarray, np.ndarray]
            Training data as (X, y) where
            - X : array of shape (N, D)
            - y : array of shape (N,)
        sigma2 : float
            Likelihood variance.
        alpha : float, optional
            Amplitude (variance) of the kernel. Default = 1.0.
        scale : float, optional
            Lengthscale of the kernel. Default = 1.0.
        jitter : float, optional
            Small diagonal correction for numerical stability. Default = 1e-10.
        """
        self.x_train, self.y_train = data
        self.sigma2 = sigma2
        self.alpha = alpha
        self.scale = scale
        self.jitter = jitter

        # Normalize input shapes
        self.x_train = np.atleast_2d(self.x_train)
        self.y_train = np.atleast_1d(self.y_train)

    def gaussian_kernel(self, X1: np.ndarray, X2: np.ndarray) -> np.ndarray:
        """
        Squared exponential kernel.

        Parameters
        ----------
        X1 : np.ndarray, shape (N, D)
        X2 : np.ndarray, shape (M, D)

        Returns
        -------
        K : np.ndarray, shape (N, M)
            Kernel matrix.
        """
        X1 = np.atleast_2d(X1)
        X2 = np.atleast_2d(X2)

        d2 = np.sum((X1[:, None, :] - X2[None, :, :]) ** 2, axis=-1)
        K = self.alpha * np.exp(-0.5 * d2 / self.scale**2)
        return K

    def posterior(self, Xp: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute the posterior mean and covariance at test points Xp.

        Parameters
        ----------
        Xp : np.ndarray, shape (N*, D)
            Test input points.

        Returns
        -------
        mu : np.ndarray, shape (N*, 1)
            Posterior mean.
        Sigma : np.ndarray, shape (N*, N*)
            Posterior covariance matrix.
        """
        Xp = np.atleast_2d(Xp)

        Kff = self.gaussian_kernel(self.x_train, self.x_train)
        Ksf = self.gaussian_kernel(Xp, self.x_train)
        Kss = self.gaussian_kernel(Xp, Xp)

        n_train = len(self.x_train)
        Ky = Kff + (self.jitter + self.sigma2) * np.eye(n_train)

        print("Matrix inversion size GPR: ", Ky.shape)
        # Cholesky-based solver for stability
        L = np.linalg.cholesky(Ky)
        alpha_ = np.linalg.solve(L.T, np.linalg.solve(L, self.y_train[:, None]))

        mu = Ksf @ alpha_
        v = np.linalg.solve(L, Ksf.T)
        Sigma = Kss - v.T @ v

        return mu, Sigma

    def spectral_density(self, t: float) -> float:
        """
        Spectral density of the Gaussian kernel at frequency t.

        Parameters
        ----------
        t : float

        Returns
        -------
        s : float
            Spectral density.
        """
        s = self.alpha * np.sqrt(2 * np.pi * self.scale**2) * np.exp(-0.5 * (self.scale * t) ** 2)
        return s


class LP_approx_GPR():
    
    """
    Class for a GP model approximating the kernel as Lazaro-Gradilla paper
    (2010) http://jmlr.org/papers/v11/lazaro-gredilla10a.html
    """
    def __init__(self, data, sigma2, M, alpha=1, scale=1):
        """
        Initialize your GP class.
        Parameters
        ----------
        data : Tuple of regression data input and observation e.g. (x, y).
        sigma2 : Float of likelihood variance.
        alpha: Amplitude of the kernel.
        scale: Float for kernel lengthscale.
        M: Approximation degree.
        samples: random samples from the spectral density of the Gaussian Kernel.
        """
        self.data = data
        self.sigma2 = sigma2
        self.alpha = alpha
        self.scale = scale
        self.M = M
        self.samples = np.random.normal(loc=0, scale=(1/(2*np.pi*scale)), size=M)
    
    def kernel_approx(self, X1, X2):
        """ 
        returns the NxM kernel matrix between the two sets of input X1 and X2 
        
        arguments:
        X1    -- NxD matrix
        X2    -- MxD matrix
    
        returns NxM matrix    
        """
    
        M = self.M
        samples = self.samples
        sigma02 = self.alpha

        d = np.sum((X1[:,None,:]-X2[None,:,:]), axis=-1)

        k = 0
        for sr in samples:
            Knew =  np.cos(2*np.pi*sr*d)
            k = Knew + k
        
        return k * sigma02/M

    def phi_vector(self, x, samples):
        """
        returns the vector of the trigonometric functions evaluated at x.
        """
        phi = None

        for sr in samples:
            phi = np.append(phi, np.array([np.cos(2*np.pi*sr*x), np.sin(2*np.pi*sr*x)]))
        phi = phi[1:]
        
        return phi[:,None]

    def Phi_matrix(self, X, samples):
        """
        returns the matrix of the trigonometric functions evaluated at each of the points in X.
        """
        phi_vector = self.phi_vector

        return (np.reshape(np.apply_along_axis(phi_vector, 1, X, samples), (len(X) , 2*len(samples))).T).astype('float64')

    def posterior(self, Xp):
        """ 
        returns the posterior distribution of f evaluated at each of the points in Xp conditioned on (X, y)
        using the approximated squared exponential kernel and the reduced notation.
        """
                
        np.random.seed(123)

        x_train, y_train = self.data
        sigma2 = self.sigma2
        alpha = self.alpha
        M = self.M

        samples = self.samples
        jitter = 1.0E-10




        phisf = self.Phi_matrix(Xp, samples)
        Phif = self.Phi_matrix(x_train, samples)
        
        A = (alpha * Phif @ Phif.T + (jitter + M * sigma2) * np.identity(2 * M)) / alpha
        print("Matrix inversion size RFF: ", A.shape)
        A_1 = np.linalg.inv(A)
        mu = phisf.T @ A_1 @ Phif @ y_train
        
        Var = sigma2 * phisf.T @ A_1 @ phisf
        
        return mu, Var

class HS_approx_GPR():
    """
    Class for Hilbert Space approximation of the GPR based on the paper
    from Solin and Särkkä (2020) https://link.springer.com/article/10.1007/s11222-019-09886-w
    """
    def __init__(self, data, sigma2, M, L, alpha=1, scale=1):
        """
        Initialize the Hilbert Space approximation GP class.
        Parameters
        ----------
        data : Tuple of regression data input and observation e.g. (x, y).
        sigma2 : Float of likelihood variance.
        alpha: Amplitude of the kernel.
        scale: Float for kernel lengthscale.
        M: Approximation degree.
        """
        self.data = data
        self.sigma2 = sigma2
        self.alpha = alpha
        self.scale = scale
        self.M = M
        self.L = L

    def phi_j(self, lam_j, x):
        """
        returns the eigenfunction j evaluated ax the point x.
        """
        L = self.L
        return np.sin((lam_j)*(x+L))/(np.sqrt(L))
    
    def spectral_density(self, t):
        """
        Evaluates the spectral density of the exponential kernel ar the point t.
        """
        ## Spectral density of the Gaussian Kernel
        alpha = self.alpha
        scale = self.scale

        s = alpha * np.sqrt(2*np.pi*scale**2) * np.exp(-0.5*(scale*t)**2)
        return s
    
    def kernel_approx(self, X1, X2):
        """ 
        returns the NxM kernel matrix between the two sets of input X1 and X2 
        
        arguments:
        X1    -- NxD matrix
        X2    -- MxD matrix
    
        returns NxM matrix    
        """
    
        M = self.M
        alpha = self.alpha
        scale = self.scale
        L = self.L
        spectral_density = self.spectral_density
        phi_j = self.phi_j


        k = 0
        for j in range(M):
            lam_j = np.pi*(j+1)/(2*L)
            Phi_x1 = phi_j(lam_j, X1)
            Phi_x2 = phi_j(lam_j, X2)

            s_j = spectral_density(lam_j)
            Knew = s_j * np.kron(Phi_x1, Phi_x2.T)
            k = Knew + k
        
        return k

    def phi_vector(self, x):
        """
        Returns the vector of x evaluated at each of the eigenfunctions from 1 to M.
        """
        M = self.M
        L = self.L
        phi_j = self.phi_j

        phi = None
        for j in range(M):
            lam_j = np.pi*(j+1)/(2*L)
            phi = np.append(phi, phi_j(lam_j, x))
        phi = phi[1:]
        
        return phi[:,None].astype('float64')

    def Phi_matrix(self, X):
        """
        returns the data matrix of the input points X evaluated at each of the eigenfunctions from 1 to M.
        """
        M = self.M
        phi_vector = self.phi_vector
        
        return np.reshape(np.apply_along_axis(phi_vector, 1, X), (len(X) , M))
    
    
    def Lambda(self):
        """
        returns the diagonal matrix of the eigenvalues.
        """
        M = self.M
        L = self.L
        spectral_density = self.spectral_density

        lams = []
        for j in range(M):
            lam_j = np.pi*(j+1)/(2*L)
            lams.append(lam_j)
        lams = np.array(lams)

        Lambda = np.diag(spectral_density(lams))
        return Lambda
    

    def posterior(self, Xp):
        """ 
        returns the posterior distribution of f evaluated at each of the points in Xp conditioned on (X, y)
        using the approximated squared exponential kernel using the Hilbert Space approximation.
        """
                
        np.random.seed(123)

        x_train, y_train = self.data
        sigma2 = self.sigma2
        M = self.M
        Phi_matrix = self.Phi_matrix

        jitter = 1.0E-10


        phisf = Phi_matrix(Xp).T
        Phif = Phi_matrix(x_train)


        Lambda = self.Lambda()
        X = Phif@np.sqrt(Lambda)
        X_s = np.sqrt(Lambda)@phisf
        
        y_train = y_train[:,None]       
        
        B = X.T @ X + (jitter +  sigma2)*np.identity(M)
        B_1 = np.linalg.inv(B)
        print("Matrix inversion size HS: ", B.shape)
        mu = X_s.T @ B_1 @ X.T @ y_train      
        Var = sigma2 * X_s.T @ B_1 @ X_s
        
        return mu, Var

class GH_approx_GPR():
    """
    Class for the Gauss-Hermite approximation of the GPR.
    """
    def __init__(self, data, sigma2, order, alpha=1, scale=1):
        """
        Initialize the Hilbert Space approximation GP class.
        Parameters
        ----------
        data : Tuple of regression data input and observation e.g. (x, y).
        sigma2 : Float of likelihood variance.
        alpha: Amplitude of the kernel.
        scale: Float for kernel lengthscale.
        order: Approximation degree.
        """
        self.data = data
        self.sigma2 = sigma2
        self.alpha = alpha
        self.scale = scale
        self.order = order
        
        self.unit_sigma_points, hw = hermegauss(order)
        self.hermite_weights = hw / hw.sum()


    def phi_vector(self, x):
        """
        Returns the vector of x evaluated at each of the trigonometric functions
        """
        order = self.order
        scale = self.scale
        unit_sigma_points = self.unit_sigma_points
        positive_sigma_points = unit_sigma_points[int(order/2):]


        phi_cos = np.cos(positive_sigma_points*x/scale)
        phi_sin = np.sin(positive_sigma_points*x/scale)
        phi = np.concatenate((phi_cos, phi_sin))

        return phi

    def Lambda(self):
        """

        returns the diagonal matrix of the eigenvalues.
        """
        order = self.order
        hermite_weights = self.hermite_weights
        positive_hermite_weights = hermite_weights[int(order/2):]
        alpha = self.alpha

        ## create a diagonal matrix with the hermite_weights in the diagonal two times
        Lambda = np.diag(np.concatenate((positive_hermite_weights, positive_hermite_weights)))
        return 2 *alpha*Lambda
    
    def kernel_approx(self, X1, X2):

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
        phi_x1 = self.Phi_matrix(X1)
        phi_x2 = self.Phi_matrix(X2)
        Lambda = self.Lambda()

        K = phi_x1 @ Lambda @ phi_x2.T
        return K

    def Phi_matrix(self, X):
        """
        returns the data matrix of the input points X evaluated at each of the eigenfunctions from 1 to M.
        """
        order = self.order
        phi_vector = self.phi_vector
        
        return np.reshape(np.apply_along_axis(phi_vector, 1, X), (len(X) , order))
    
    def posterior(self, Xp):
        """ 
        returns the posterior distribution of f evaluated at each of the points in Xp conditioned on (X, y)
        using the approximated squared exponential kernel using the Hilbert Space approximation.
        """

        x_train, y_train = self.data
        sigma2 = self.sigma2
        order = self.order
        Phi_matrix = self.Phi_matrix

        jitter = 1.0E-10


        phisf = Phi_matrix(Xp).T
        Phif = Phi_matrix(x_train)


        Lambda = self.Lambda()
        X = Phif@np.sqrt(Lambda)
        X_s = np.sqrt(Lambda)@phisf
        
        y_train = y_train[:,None]       
        
        B = X.T @ X + (jitter +  sigma2)*np.identity(order)
        B_1 = np.linalg.inv(B)        
        
        print("Matrix inversion size GH: ", B.shape)
        mu = X_s.T @ B_1 @ X.T @ y_train      
        Var = sigma2 * X_s.T @ B_1 @ X_s
        
        return mu, Var

class GL_approx_GPR():
    """
    Class for the Gauss-Legendre approximation of the GPR.
    """
    def __init__(self, data, sigma2, order, truncation, alpha=1, scale=1):
        """
        Initialize the Hilbert Space approximation GP class.
        Parameters
        ----------
        data : Tuple of regression data input and observation e.g. (x, y).
        sigma2 : Float of likelihood variance.
        alpha: Amplitude of the kernel.
        scale: Float for kernel lengthscale.
        order: Approximation degree.
        """
        self.data = data
        self.sigma2 = sigma2
        self.alpha = alpha
        self.scale = scale
        self.order = order
        self.truncation = truncation
        self.unit_sigma_points, self.legendre_weights = leggauss(order)
        self.legendre_weights = self.legendre_weights * truncation
        self.unit_sigma_points = self.unit_sigma_points * truncation

    def phi_vector(self, x):
        """
        Returns the vector of x evaluated at each of the trigonometric functions
        """
        order = self.order
        scale = self.scale
        unit_sigma_points = self.unit_sigma_points
        positive_sigma_points = unit_sigma_points[int(order/2):]

        phi_cos = np.cos(positive_sigma_points*x/scale)
        phi_sin = np.sin(positive_sigma_points*x/scale)
        phi = np.concatenate((phi_cos, phi_sin))

        return phi

    def Lambda(self):
        """

        returns the diagonal matrix of the eigenvalues.
        """
        alpha = self.alpha
        unit_sigma_points = self.unit_sigma_points
        gl_weights = self.legendre_weights
        idx = np.where(unit_sigma_points>=0)
        unit_sigma_points, gl_weights = unit_sigma_points[idx], 2 * gl_weights[idx]
        if unit_sigma_points[0] == 0:
            gl_weights[0] = gl_weights[0]/2
        prob = self.probability_density(unit_sigma_points)   

        ## create a diagonal matrix with the legendre_weights in the diagonal two times multiplied by the probability density
        Lambda = np.diag(np.concatenate((gl_weights * prob, gl_weights * prob)))
        return  alpha*Lambda/ np.sqrt(2*np.pi)
    
    def kernel_approx(self, X1, X2):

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
        phi_x1 = self.Phi_matrix(X1)
        phi_x2 = self.Phi_matrix(X2)
        Lambda = self.Lambda()

        K = phi_x1 @ Lambda @ phi_x2.T
        return K
    
    def Phi_matrix(self, X):
        """
        returns the data matrix of the input points X evaluated at each of the eigenfunctions from 1 to M.
        """
        order = self.order
        phi_vector = self.phi_vector
        
        return np.reshape(np.apply_along_axis(phi_vector, 1, X), (len(X) , order))
    
    def probability_density(self, omega):
        """
        Probability function independet of the kernel scale parameter for the squared exponential kernel.
        Following the truncation notation at Li2024.
        """
        p = np.exp(-0.5*(omega)**2)
        return p
    def posterior(self, Xp):
        """ 
        returns the posterior distribution of f evaluated at each of the points in Xp conditioned on (X, y)
        using the approximated squared exponential kernel using the Hilbert Space approximation.
        """

        x_train, y_train = self.data
        Phi_matrix = self.Phi_matrix

        jitter = 1.0E-10


        phisf = Phi_matrix(Xp).T
        Phif = Phi_matrix(x_train)

        Lambda_diag = np.diag(self.Lambda())
        Lambda_inv = 1 / Lambda_diag

        y = y_train.reshape(-1, 1)
        B = Phif.T @ Phif + (jitter + self.sigma2) * np.diag(Lambda_inv)

        # stable inversion/solve
        B_inv = np.linalg.solve(B, np.eye(B.shape[0]))
        
        mu = (phisf.T @ B_inv @ Phif.T @ y).reshape(len(Xp), 1)
        print("Matrix inversion size GL: ", B.shape)
        Sigma = self.sigma2 * (phisf.T @ B_inv @ phisf)

        return mu, Sigma


## old version of the BQ class with errors
class BQ_approx_GPR():
    """
    Class for the Bayessian quadrature approximation of the squared exponential kernel
    """
    def __init__(self, data, sigma2, M, gamma = 1, alpha=1, scale=1, scale_q = 0.5, node_type = "gamma"):
        """
        Initialize the Bayesian quadrature approximation GP class.
        Parameters
        ----------
        data : Tuple of regression data input and observation e.g. (x, y).
        sigma2 : Float of likelihood variance for GPR.
        alpha: Amplitude of the kernel.
        scale: Float for kernel lengthscale.
        M: Approximation degree.
        gamma: Float for the truncation of the domain of the quadrature approximation.

        alpha_q: Amplitude of the quadrature kernel k_q.
        scale_q: Float for kernel lengthscale of the quadrature kernel k_q.
        domain: Array of the domain of the quadrature approximation.
        """
        print("Init started with node_type =", node_type)
        self.data = data
        self.sigma2 = sigma2
        self.alpha = alpha
        self.scale = scale
        self.M = M
        self.gamma = gamma
        self.scale_q = scale_q
        self.node_type = node_type
        
        if node_type == "gamma":
            domain = [-np.pi, np.pi]
        elif node_type == ("equidistant"):
            domain= [-np.inf, np.inf]

        elif node_type == ("gh"):
            domain= [-np.inf, np.inf]
        elif node_type == "gl":
            domain =  [-np.inf, np.inf]
            

        self.domain = domain
        alpha_q = self.spectral_density(0)*1.5
        self.alpha_q = alpha_q
        nodes, weights = self.quadrature_nodes_weights()
        self.nodes = nodes
        self.weights = weights


    def spectral_density(self, t):
        """
        Evaluates the spectral density of the squared exponential kernel ar the point t.
        """
        ## Spectral density of the Gaussian Kernel
        scale = self.scale

        #s = alpha * np.sqrt(2*np.pi*scale**2) * np.exp(-0.5*(scale*t)**2)
        p = self.probability_density
        s = np.sqrt(2*np.pi*scale**2)*p(scale*t) 

        return s
    
    def probability_density(self, omega):
        """
        Probability function independet of the kernel scale parameter for the squared exponential kernel.
        Following the truncation notation at Li2024.
        """
        p = np.exp(-0.5*(omega)**2)
        return p

    def gaussian_kernel_quadrature(self, Xi_1, Xi_2):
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
        ## Kernel Q for the quadrature approximation
        alpha_q = self.alpha_q
        scale_q = self.scale_q

        d2 = np.sum((Xi_1[:,None,:]-Xi_2[None,:,:])**2, axis=-1)
        K_q = alpha_q*np.exp(-0.5*d2/scale_q**2)
        return K_q
    
    def k_Qmu_vector(self, r):
        """
        K_mu verctor for the kernel variable k_mu evaluated at each of the points in Xi_nodes.
        This corresponds to the integral of one variable of the covariance funciton.
        """

        alpha_q = self.alpha_q
        scale_q = self.scale_q

        a = self.domain[0]
        b = self.domain[1]
        
        k_Qmu = np.sqrt(np.pi/2)* alpha_q * scale_q * (erf(( r - a )/(np.sqrt(2)*scale_q)) - erf(( r - b )/(np.sqrt(2)*scale_q)))
        
        return k_Qmu
    
    def mu_k_Qmu(self):
        """
        returns the mean of the kernel variable k_mu integrating the free variable.
        """
        alpha_q = self.alpha_q
        scale_q = self.scale_q
        a = self.domain[0]
        b = self.domain[1]
        return 2*alpha_q * scale_q * (scale_q * (np.exp(-0.5*(a-b)**2/scale_q**2) - 1) + np.sqrt(np.pi/2)*(a-b) * erf((a-b)/(scale_q*np.sqrt(2))))
    
    def quadrature_weights(self, xi_nodes, node_type):
    
        """
        returns the quadrature weights of to approximate the kernel using Bayesian quadrature.
        """
        kernel_q = self.gaussian_kernel_quadrature
        k_Qmu_vector = self.k_Qmu_vector
        xi_nodes = xi_nodes[:,None]
        jitter = 1e-6
        k_mu = k_Qmu_vector(xi_nodes)
        K = kernel_q(xi_nodes,xi_nodes) + jitter*np.identity(len(xi_nodes))

        weights = k_mu.T @ np.linalg.inv(K) 
        return weights
    
    def quadrature_nodes_weights(self):
        """
        returns the quadrature nodes and weights to approximate the kernel using Bayesian quadrature.
        """

        jitter = 1e-6
        #print("xi_nodes: ", xi_nodes)
        alpha_q = self.alpha_q
        scale_q = self.scale_q
        node_type = self.node_type
        M = 2*self.M
        quadrature_weights = self.quadrature_weights
        if node_type == "gamma":
    
            ## M nodes at xk = pi*cos(2k+1*pi/(2M)), k=0,...,M-1 take the first half
            ## This is the quadrature rule for the integral in the domain [-pi, pi]
            xi_nodes = np.pi * np.cos((2*np.arange(M)[::-1] +1)*np.pi/(2*M))
            ## compute the weights
            print("Computing weights...")
            print("node type: ", node_type)
            weights = quadrature_weights(xi_nodes, node_type).flatten()
            ## take the nodes greater than 0
            xi_nodes = np.round(xi_nodes, 14)
            idx = np.where(xi_nodes>=0)
            xi_nodes, weights = xi_nodes[idx], 2 * weights[idx]
            if xi_nodes[0] <= 1e-13:
                weights[0] = weights[0]/2
                xi_nodes[0] = 0.0

        elif node_type == "equidistant":
            # Following truncation using equidistant grid in a bounded domain.
            g = 12
            domain = [-g, g]

            # spaced grid nodes
            xi_nodes = np.linspace(domain[0], domain[1], M)
            weights = quadrature_weights(xi_nodes, node_type).flatten()

            idx = np.where(xi_nodes>=0)
            xi_nodes, weights = xi_nodes[idx], 2*weights[idx]
            if xi_nodes[0] == 0:
                weights[0] = weights[0]/2


        elif node_type == "gh":
            #nodes, _ = hermegauss(M)
            nodes, _ = scipy.special.roots_hermite(M)
            xi_nodes = nodes * np.sqrt(2)
            weights = quadrature_weights(xi_nodes, node_type).flatten()
            idx = np.where(xi_nodes>=0)
            xi_nodes, weights =  xi_nodes[idx], 2 * weights[idx]
            if xi_nodes[0] == 0:
                weights[0] = weights[0]/2


        elif node_type == "gl":
            nodes, glw = leggauss(M)
            truncation = 8
            xi_nodes = nodes * truncation
            weights = quadrature_weights(xi_nodes, node_type).flatten()
            idx = np.where(xi_nodes>=0)
            xi_nodes, weights = xi_nodes[idx], 2*weights[idx]
            if xi_nodes[0] == 0:
                weights[0] = weights[0]/2

        else:
            raise ValueError("node_type must be 'gamma', 'equidistant', 'gh', or 'gl'")

        return xi_nodes[:,None], weights[:,None]

    def phi_vector(self, x):
        """
        Returns the vector of cosine and sine basis functions (no weights applied).
        """
        gamma = self.gamma
        scale = self.scale
        node_type = self.node_type

        xi_nodes = self.nodes.flatten()

        if node_type == "gamma":
            arg = gamma * xi_nodes * x / scale
        elif node_type in ("equidistant", "gh", "gl"):
            arg = xi_nodes * x / scale
        else:
            raise ValueError(f"Unknown node_type: {node_type}")

        phi_cos = np.cos(arg)
        phi_sin = np.sin(arg)

        phi = np.concatenate((phi_cos, phi_sin))
        return phi


    def Lambda(self):
        """
        Construct diagonal Lambda matrix with weights and scaling.
        """
        probability_density = self.probability_density
        gamma = self.gamma
        alpha = self.alpha
        node_type = self.node_type

        xi_nodes = self.nodes.flatten()
        weights = self.weights.flatten()

        if node_type == "gamma":
            vals = alpha * weights * gamma * probability_density(gamma * xi_nodes) / np.sqrt(2 * np.pi)
        elif node_type in ("equidistant", "gh", "gl"):
            vals = alpha * weights * probability_density(xi_nodes) / np.sqrt(2 * np.pi)
        else:
            raise ValueError(f"Unknown node_type: {node_type}")

        diag_entries = np.concatenate((vals, vals))  # same for cos and sin
        return np.diag(diag_entries)


    def kernel_approx(self, X1, X2):
        """
        Approximate kernel matrix using explicit Gamma matrix: K = Φ Γ Φᵀ.
        """
        phi_x1 = self.Phi_matrix(X1)
        phi_x2 = self.Phi_matrix(X2)
        Lambda = self.Lambda()

        K = phi_x1 @ Lambda @ phi_x2.T
        return K

    def Phi_matrix(self, X):
        """
        returns the data matrix of the input points X using the phi vectors used for the low rank method
        """
        M = self.M
        phi_vector = self.phi_vector
        
        return np.reshape(np.apply_along_axis(phi_vector, 1, X), (len(X) , 2*M))

    def posterior(self, Xp):
        """ 
        returns the posterior distribution of f evaluated at each of the points in Xp conditioned on (X, y)
        using the Bayesian approximation of the squared exponential kernel 
        """
        alpha = self.alpha
        x_train, y_train = self.data
        sigma2 = self.sigma2
        order = self.M
        Phi_matrix = self.Phi_matrix

        jitter = 1.0E-10


        phisf = Phi_matrix(Xp).T
        Phif = Phi_matrix(x_train)
        
        Lambda_diag = np.diag(self.Lambda())
        Lambda_1 = 1 /Lambda_diag 

        y_train = y_train[:, None]

        B = Phif.T @ Phif + (jitter + sigma2)  * np.diag(Lambda_1)
        B_1 = np.linalg.solve(B, np.eye(B.shape[0]))
        
        print("Matrix inversion size BFF: ", B.shape)
        mu = phisf.T @ B_1 @ Phif.T @ y_train      
        Sigma = sigma2 * phisf.T @ B_1 @ phisf

        return mu, Sigma
