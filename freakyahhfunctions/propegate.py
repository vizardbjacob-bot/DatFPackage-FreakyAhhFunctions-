class UncertainInput:
    """Base class for producing different random distributions of data"""
    
#    sample(n, rng): must be defined in subclasses
#    summary(n, rng): takes n samples of a given distribution determined by distribution type and parametres
    

class Constant(UncertainInput):
    """Will return an array with the same value repeated n times"""
    def __init__(self, c: float) -> None:
        self.c = c
        
    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return(np.full(n, self.c))