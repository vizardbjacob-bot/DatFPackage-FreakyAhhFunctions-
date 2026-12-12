import numpy as np
from numpy.typing import ArrayLike
from collections.abc import Callable


class UncertainInput:
    """
    Base class for uncertain input quantities.

    Every input type (Constant, Normal, Poisson, Empirical) inherits from
    this class and must implement `sample`, so `propagate` can draw values
    from any input in the same way.
    """

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """
        Draw n random samples of this input.

        Must be implemented by each subclass.
        """
        raise NotImplementedError("Subclasses must implement sample()")

class Constant(UncertainInput):
    """ 
        An input of constant value
    
        Parameters
        ----------
        c : float
            constant value
    """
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
    
    
class Empirical(UncertainInput):
    """
    Resample the observed values with replacement (bootstrap).

    Parameters
    ----------
    data : ArrayLike
        A one-dimensional list, tuple, or array containing empirical data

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
        return (rng.choice(self.data, size=n, replace=True))

class Uniform(UncertainInput):
    """ 
        An input of a uniform distribution
    
        Parameters
        ----------
        min : float
            minimum value
        max: float
            maximum value
    """
    def __init__(self, min: float, max: float) -> None:
        self.min = min
        self.max = max
        
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return(rng.uniform(low=self.min,high=self.max, size=n))


def propagate(rng: np.random.Generator, inputs: list[tuple], f: Callable[..., np.ndarray], n: int) -> np.ndarray:
    """
    Using a function and different input types, it generates the functions value for each inputs distribution

    Args:
        rng (np.random.Generator): rng seed
        inputs (list[tuple]): a list of different input types and their parameters
        f (Callable[..., np.ndarray]): The function we are propagating uncertainty for
        n (int): number of samples

    Returns:
        np.ndarray: An array of the functions value in each of the sampled points for each input
    """
    if not isinstance(n, int) or n <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    
    samples = []
    for inp in inputs:
        kind = inp[0]      # e.g. "normal"
        params = inp[1:]   # e.g. (0.0, 1.0)
        if kind == "normal":
            obj = Normal(*params)
        elif kind == "poisson":
            obj = Poisson(*params)
        elif kind == "constant":
            obj = Constant(*params)
        elif kind == "empirical":
            obj = Empirical(*params)
        elif kind == "uniform":
            obj = Uniform(*params)
        else:
            raise ValueError(f"Unknown input type: {kind!r}") #checks that the name is a known distribution
        samples.append(obj.sample(n, rng))
    output = f(*samples)
    return output