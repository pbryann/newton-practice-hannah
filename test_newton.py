import pytest
import numpy as np
import math

import newtons_method

## Important: structure of tests assumes a dictionary with an 'x'
## key as the output. 

def test_basic_function():
    assert np.isclose(newtons_method.optimize(2.95, np.cos)[0], math.pi)

def test_bad_input():
    with pytest.raises(TypeError):   
        newtons_method.optimize(np.cos, 2.95)
    with pytest.raises(TypeError):
        newtons_method.optimize(np.sin, 2.95)
    ## Ideally, our function would raise the exception with a useful message.
    with pytest.raises(TypeError, match='`x0` must be numeric'):
        newtons_method.optimize(np.cos, 2.95)


## How to check that a warning is (correctly) emitted:
## def test_warning():
##    with pytest.warns(UserWarning, match='greater'):
##        newton.optimize(...., ....)


#first value is a number and not a string 
#test for np.sin cases as well 
#functions that look like sin or cos
#function that is divided, the denominator is 0 
#what data types can x0 be? float and/or integer 
