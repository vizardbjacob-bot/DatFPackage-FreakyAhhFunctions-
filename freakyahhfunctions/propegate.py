class UncertainInput:
    """Base class for producing different random distributions of data"""
    
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:  
        raise NotImplementedErrorError # must be defined in subclasses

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
    Will store the distributions parameters, and
        generate a randomly sampled distribution
        using a Numpy rng.
        
    Parameters: mean (mu: float), and standard deviation (sigma: float)
    """
    
    def __init__(self, mu: float, sigma: float) -> None:
        self.mu=mu, self.sigma=sigma
        #Check that sigma is not negative, report error if it is