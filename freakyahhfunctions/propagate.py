import numpy as np
from numpy.typing import ArrayLike
from collections.abc import Callable


class UncertainInput:
    """Base class for producing different random distributions of data"""
    
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:  
        raise NotImplementedError # must be defined in subclasses

    def summary(self, n: int, rng: np.random.Generator) -> ... :
        return(...) # Common methods

#    summary(n, rng): takes n samples of a given distribution determined by distribution type and parametres
#    Checks that n and rng are natural numbers
    

class Constant(UncertainInput):
    """Will return an array with the same value repeated n times"""
    def __init__(self, c: float) -> None:
        self.c = c
        
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return(np.full(n, self.c))

class Normal(UncertainInput):
    """ 
    An input following a normal (Gaussian) distribution, X ~ N(mu, sigma).

    Parameters
    ----------
    mu : float
        Mean of the distribution.
    sigma : float
        Standard deviation of the distribution. Must be positive.

    Raises
    ------
    ValueError
        If sigma is not positive.
    """
    def __init__(self, mu: float, sigma: float) -> None:
        if sigma <= 0:  #Check that sigma is not negative, report error if it is
            raise ValueError(f"sigma must be positive, got {sigma}")
        self.mu= mu 
        self.sigma=sigma
       
        
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """
        Draw n random samples from N(mu, sigma).

        Parameters
        ----------
        n : int
            Number of samples to draw.
        rng : np.random.Generator
            Random number generator, e.g. np.random.default_rng(seed).

        Returns
        -------
        np.ndarray
            Array of n normally distributed values.
        """
        return(rng.normal(loc=self.mu, scale=self.sigma, size=n))
        
class Poisson(UncertainInput):
    """
    An input following a Poisson distribution, X ~ P(lam).

    The Poisson distribution describes discrete counts. Its mean and
    variance are both equal to lam, so the standard deviation is sqrt(lam).

    Parameters
    ----------
    lam : float
        Expected number of counts (the mean). Must be non-negative.

    Raises
    ------
    ValueError
        If lam is negative.
    """
        
    def __init__(self, lam: float) -> None:
        if lam < 0: #Checks that lambda is non-negative
            raise ValueError(f"lam must be non-negative, got {lam}")
        self.lam = lam
        
            
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """
        Draw n random samples from P(lam).

        Parameters
        ----------
        n : int
            Number of samples to draw.
        rng : np.random.Generator
            Random number generator, e.g. np.random.default_rng(seed).

        Returns
        -------
        np.ndarray
            Array of n non-negative integer counts.
        """
        return rng.poisson(lam=self.lam, size=n)
    
    
class Emperical(UncertainInput):
    """
    An input of randomly sampled emperical data

    Parameters
    ----------
    data : ArrayLike
        A one-dimensional list, tuple, or array containing emperical data

    Raises
    ------
    ValueError
        The dataset is not one-dimensional or is empty.
    """
        
    def __init__(self, data: ArrayLike) -> None:
            # Convert lists/tuples to a NumPy array so all input formats behave the same
        data = np.asarray(data, dtype=float)

        # Must be a single dataset (one column), not a 2D table
        if data.ndim != 1:
            raise ValueError(
                f"data must be one-dimensional, got an array with shape {data.shape}"
                )

        # Can't sample from an empty dataset
        if data.size == 0:
            raise ValueError("data must contain at least one value")

        self.data = data
        
            
        def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
            """
            Draw n random samples from the dataset. Can include multiple samples of the same datapoint

            Parameters
            ----------
            n : int
                Number of samples to draw.
            rng : np.random.Generator
                Random number generator, e.g. np.random.default_rng(seed).

            Returns
            -------
            np.ndarray
                Array of n samples of the data.
            """
            return rng.choice(self.data, size=n, replace=True)

#propagate(rng, inputs, f, n):
#    check that n is a positive integer
#    samples = empty list
#    for each input in inputs:
#        draw n values from that input   ← the only part that depends on input type
#        add them to samples
#    output = f(sample_1, sample_2, ...)   (one array per input)
#    return output

def propagate(rng: np.random.Generator, inputs: np.ndarray, f: Callable[..., np.ndarray], n: int) -> np.ndarray: ...