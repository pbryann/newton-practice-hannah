import numpy as np
from scipy.misc import derivative
import pdb
import numdifftools as nd
import jax
import jax.numpy as jnp

def f(x):
    return x**2


def optimize(x0, function):
    """
    Run Newton's method to minimize a function. 
    Parameters: 
    x0 = starting value 
    f = function 
    """
    # Since the iteration number is set to 0, the if statement will never enter the else statement. Consider removing line 20, or removing the if condition (if it is not needed after all). 
    iteration_number = 0
    if iteration_number == 0:
        # For clarify, consider renaming variable x_t_1 to Xt_minus_1
        x_t_1 = x0
        x_t = x_t_1 - jnp.squeeze(nd.Gradient(function)(x_t_1))/jax.hessian(function)(x_t_1) # Store the calculation into a variable so you can save it and reuse it 
    if jnp.absolute(x_t - x_t_1) < 0.0001: 
        print(iteration_number, x_t)
    else:
        x_t_1 = x_t
        x_t = x_t_1 - jnp.squeeze(nd.Gradient(function)(x_t_1))/jax.hessian(function)(x_t_1) # See comment on line 24
        while jnp.absolute(x_t - x_t_1) > 0.0001:
            x_t_1 = x_t
            x_t = x_t_1 - jnp.squeeze(nd.Gradient(function)(x_t_1))/jax.hessian(function)(x_t_1) # See comment on line 24
            iteration_number += 1
    return (x_t, x_t_1, jnp.absolute(x_t - x_t_1), iteration_number)




x_val =jnp.array([1.0, 2.0, 3.0, 5.0])
optimize(x_val,f)

